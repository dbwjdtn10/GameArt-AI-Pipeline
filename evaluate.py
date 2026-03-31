"""
품질 평가 모듈
- FID Score: 생성 이미지 vs 레퍼런스 이미지 분포 유사도
- CLIP Score: 이미지-텍스트 정합성 평가
- JSON 리포트 출력
"""

import json
import argparse
import logging
import yaml
import torch
import numpy as np
from pathlib import Path
from datetime import datetime
from PIL import Image
from cleanfid import fid as cleanfid_fid
import open_clip

# 로거 설정
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger(__name__)

# 지원하는 이미지 확장자
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def load_config(config_path: str) -> dict:
    """YAML 설정 파일 로딩."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"설정 파일이 존재하지 않습니다: {config_path}")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_images_from_dir(image_dir: str, max_count: int = -1) -> list:
    """디렉토리에서 이미지 파일 경로 목록을 로드한다.

    Args:
        image_dir: 이미지 디렉토리 경로
        max_count: 최대 로드 수 (-1이면 전체)
    Returns:
        이미지 경로 리스트 (정렬됨)
    Raises:
        FileNotFoundError: 디렉토리 미존재
        ValueError: 이미지 파일 없음
    """
    dir_path = Path(image_dir)
    if not dir_path.exists():
        raise FileNotFoundError(f"디렉토리가 존재하지 않습니다: {image_dir}")

    # 이미지 파일만 필터링하고 정렬
    image_paths = sorted([
        str(f) for f in dir_path.iterdir()
        if f.suffix.lower() in IMAGE_EXTENSIONS
    ])

    if not image_paths:
        raise ValueError(f"이미지가 없습니다: {image_dir}")

    # 최대 개수 제한
    if max_count > 0:
        image_paths = image_paths[:max_count]

    logger.info(f"이미지 {len(image_paths)}장 로드: {image_dir}")
    return image_paths


def compute_fid_score(generated_dir: str, reference_dir: str) -> float:
    """FID Score를 계산한다.

    Args:
        generated_dir: 생성된 이미지 디렉토리
        reference_dir: 레퍼런스 이미지 디렉토리
    Returns:
        FID 점수 (낮을수록 좋음)
    """
    logger.info("FID Score 계산 중...")
    try:
        score = cleanfid_fid.compute_fid(generated_dir, reference_dir)
        logger.info(f"FID Score: {score:.4f}")
        return score
    except Exception as e:
        logger.error(f"FID Score 계산 실패: {e}")
        raise


def compute_clip_score(
    image_paths: list,
    prompts: list,
    model_name: str = "ViT-B-32",
    pretrained: str = "openai",
    batch_size: int = 16,
) -> float:
    """CLIP Score를 계산한다. 이미지-텍스트 정합성 평가.

    Args:
        image_paths: 이미지 파일 경로 리스트
        prompts: 각 이미지에 대응하는 프롬프트 리스트
        model_name: CLIP 모델 이름
        pretrained: 사전학습 가중치 이름
        batch_size: 배치 크기
    Returns:
        평균 CLIP Score (높을수록 좋음)
    """
    logger.info(f"CLIP Score 계산 중 (모델: {model_name}, 이미지 {len(image_paths)}장)...")

    # 디바이스 결정
    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
        logger.warning("GPU 미탐지 — CPU로 CLIP Score를 계산합니다.")

    # CLIP 모델 로딩
    try:
        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        tokenizer = open_clip.get_tokenizer(model_name)
    except Exception as e:
        raise RuntimeError(f"CLIP 모델 로딩 실패: {e}. 네트워크 연결을 확인하세요.")

    model = model.to(device)
    model.eval()

    all_scores = []

    # 배치 단위로 처리
    for i in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[i : i + batch_size]
        batch_prompts = prompts[i : i + batch_size]

        # 이미지 전처리
        images = []
        valid_prompts = []
        for path, prompt in zip(batch_paths, batch_prompts):
            try:
                img = Image.open(path).convert("RGB")
                img_tensor = preprocess(img)
                images.append(img_tensor)
                valid_prompts.append(prompt)
            except Exception as e:
                logger.warning(f"이미지 로딩 실패, 스킵: {path} — {e}")
                continue

        if not images:
            continue

        image_tensor = torch.stack(images).to(device)
        text_tokens = tokenizer(valid_prompts).to(device)

        # 특징 추출 및 코사인 유사도 계산
        with torch.no_grad():
            image_features = model.encode_image(image_tensor)
            text_features = model.encode_text(text_tokens)

            # L2 정규화
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

            # 코사인 유사도 (각 이미지-텍스트 쌍)
            similarities = (image_features * text_features).sum(dim=-1)
            all_scores.extend(similarities.cpu().numpy().tolist())

    if not all_scores:
        logger.warning("CLIP Score 계산 가능한 쌍이 없습니다.")
        return 0.0

    avg_score = float(np.mean(all_scores))
    logger.info(f"CLIP Score: {avg_score:.4f} (평균, {len(all_scores)}쌍)")
    return avg_score


def load_prompts(prompts_file: str) -> list:
    """프롬프트 파일에서 한 줄씩 읽어 리스트로 반환한다.

    Args:
        prompts_file: 프롬프트 텍스트 파일 경로 (한 줄 = 한 프롬프트)
    Returns:
        프롬프트 리스트
    """
    path = Path(prompts_file)
    if not path.exists():
        raise FileNotFoundError(f"프롬프트 파일이 존재하지 않습니다: {prompts_file}")

    prompts = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()  # 빈 줄 제외
    ]

    if not prompts:
        raise ValueError(f"프롬프트 파일이 비어있습니다: {prompts_file}")

    logger.info(f"프롬프트 {len(prompts)}개 로드: {prompts_file}")
    return prompts


def generate_report(
    fid_score: float,
    clip_score: float,
    output_path: str,
    extra_info: dict = None,
) -> dict:
    """평가 결과를 JSON 리포트로 저장한다.

    Args:
        fid_score: FID 점수
        clip_score: CLIP 점수
        output_path: JSON 파일 출력 경로
        extra_info: 추가 메타데이터
    Returns:
        리포트 딕셔너리
    """
    report = {
        "fid_score": round(fid_score, 4),
        "clip_score": round(clip_score, 4),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }

    # 추가 정보 병합
    if extra_info:
        report.update(extra_info)

    # 출력 디렉토리 생성 및 JSON 저장
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    with open(output, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    logger.info(f"평가 리포트 저장: {output_path}")
    return report


def evaluate(config: dict) -> dict:
    """평가 메인 함수. FID + CLIP Score를 모두 계산한다.

    Args:
        config: 전체 설정 딕셔너리
    Returns:
        {"fid_score": float, "clip_score": float, ...}
    """
    eval_cfg = config["evaluate"]

    generated_dir = eval_cfg["generated_dir"]
    reference_dir = eval_cfg["reference_dir"]
    prompts_file = eval_cfg["prompts_file"]
    batch_size = eval_cfg.get("batch_size", 16)
    output_json = eval_cfg["output_json"]

    # 1) 디렉토리 검증 (load_images_from_dir에서 에러 발생)
    gen_images = load_images_from_dir(generated_dir)
    ref_images = load_images_from_dir(reference_dir)

    # 2) FID Score 계산
    fid_score = compute_fid_score(generated_dir, reference_dir)

    # 3) CLIP Score 계산
    prompts = load_prompts(prompts_file)

    # 이미지-프롬프트 수 불일치 처리
    num_pairs = min(len(gen_images), len(prompts))
    if len(gen_images) != len(prompts):
        logger.warning(
            f"이미지({len(gen_images)})와 프롬프트({len(prompts)}) 수가 불일치합니다. "
            f"짧은 쪽에 맞춰 {num_pairs}쌍만 평가합니다."
        )

    clip_score = compute_clip_score(
        image_paths=gen_images[:num_pairs],
        prompts=prompts[:num_pairs],
        batch_size=batch_size,
    )

    # 4) 리포트 생성
    extra_info = {
        "num_generated_images": len(gen_images),
        "num_reference_images": len(ref_images),
        "num_evaluated_clip_pairs": num_pairs,
        "generated_dir": generated_dir,
        "reference_dir": reference_dir,
    }

    report = generate_report(fid_score, clip_score, output_json, extra_info)

    # 5) 콘솔 출력
    logger.info("=" * 50)
    logger.info("평가 결과 요약")
    logger.info(f"  FID Score  : {fid_score:.4f} (낮을수록 좋음)")
    logger.info(f"  CLIP Score : {clip_score:.4f} (높을수록 좋음)")
    logger.info(f"  생성 이미지  : {len(gen_images)}장")
    logger.info(f"  레퍼런스     : {len(ref_images)}장")
    logger.info(f"  CLIP 평가 쌍 : {num_pairs}쌍")
    logger.info("=" * 50)

    return report


def parse_args() -> argparse.Namespace:
    """CLI 인자 파싱. --config 필수."""
    parser = argparse.ArgumentParser(description="게임 아트 품질 평가 (FID + CLIP Score)")
    parser.add_argument(
        "--config", type=str, default="config.yaml",
        help="YAML 설정 파일 경로 (기본값: config.yaml)"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    try:
        config = load_config(args.config)
        evaluate(config)
    except FileNotFoundError as e:
        logger.error(f"파일 오류: {e}")
    except ValueError as e:
        logger.error(f"데이터 오류: {e}")
    except RuntimeError as e:
        logger.error(f"런타임 오류: {e}")
    except Exception as e:
        logger.error(f"예기치 않은 오류: {e}", exc_info=True)
