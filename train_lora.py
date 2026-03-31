"""
LoRA 파인튜닝 모듈
- YAML 설정 기반 Stable Diffusion LoRA 학습
- dry-run 모드, 체크포인트 저장, loss 로깅 지원
"""

import argparse
import yaml
import logging
import torch
import torch.nn.functional as F
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from diffusers import DDPMScheduler, AutoencoderKL, UNet2DConditionModel
from transformers import CLIPTokenizer, CLIPTextModel
from peft import LoraConfig, get_peft_model
from PIL import Image
from torchvision import transforms

# 로거 설정
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger(__name__)


class GameArtDataset(Dataset):
    """게임 아트 학습 데이터셋. 이미지+캡션 쌍을 로딩한다."""

    # 지원하는 이미지 확장자
    IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

    def __init__(
        self,
        image_dir: str,
        caption_dir: str,
        tokenizer: CLIPTokenizer,
        resolution: int = 512,
    ) -> None:
        """
        Args:
            image_dir: 이미지 파일들이 위치한 디렉토리 경로
            caption_dir: 캡션 .txt 파일들이 위치한 디렉토리 경로
            tokenizer: CLIP 텍스트 토크나이저
            resolution: 출력 이미지 해상도 (정사각형)
        """
        self.tokenizer = tokenizer
        self.resolution = resolution

        image_path = Path(image_dir)
        caption_path = Path(caption_dir)

        if not image_path.exists():
            raise FileNotFoundError(f"이미지 디렉토리가 존재하지 않습니다: {image_dir}")
        if not caption_path.exists():
            raise FileNotFoundError(f"캡션 디렉토리가 존재하지 않습니다: {caption_dir}")

        # 이미지-캡션 쌍 매칭 (확장자 제외한 파일명 기준)
        image_files = {
            f.stem: f
            for f in image_path.iterdir()
            if f.suffix.lower() in self.IMAGE_EXTENSIONS
        }
        caption_files = {
            f.stem: f for f in caption_path.iterdir() if f.suffix == ".txt"
        }

        # 공통 키만 사용하여 쌍을 구성
        common_keys = sorted(set(image_files.keys()) & set(caption_files.keys()))

        # 매칭되지 않는 파일 경고
        unmatched_images = set(image_files.keys()) - set(caption_files.keys())
        unmatched_captions = set(caption_files.keys()) - set(image_files.keys())
        if unmatched_images:
            logger.warning(f"캡션 없는 이미지 {len(unmatched_images)}개 스킵: {list(unmatched_images)[:5]}...")
        if unmatched_captions:
            logger.warning(f"이미지 없는 캡션 {len(unmatched_captions)}개 스킵: {list(unmatched_captions)[:5]}...")

        if not common_keys:
            raise ValueError("학습 데이터가 없습니다. 이미지-캡션 쌍을 확인하세요.")

        self.pairs = [(image_files[k], caption_files[k]) for k in common_keys]
        logger.info(f"학습 데이터 {len(self.pairs)}쌍 로딩 완료")

        # 이미지 전처리 파이프라인: 리사이즈 → 텐서 변환 → 정규화 [-1, 1]
        self.transform = transforms.Compose([
            transforms.Resize((resolution, resolution), interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(resolution),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),  # [0,1] → [-1,1]
        ])

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict:
        """
        Returns:
            {
                "pixel_values": Tensor [3, resolution, resolution],
                "input_ids": Tensor [max_length]
            }
        """
        image_path, caption_path = self.pairs[idx]

        # 이미지 로딩 및 전처리
        try:
            image = Image.open(image_path).convert("RGB")
            pixel_values = self.transform(image)
        except Exception as e:
            logger.warning(f"이미지 로딩 실패 ({image_path}): {e}, 검은 이미지로 대체")
            pixel_values = torch.zeros(3, self.resolution, self.resolution)

        # 캡션 로딩 및 토큰화
        try:
            caption = caption_path.read_text(encoding="utf-8").strip()
        except Exception as e:
            logger.warning(f"캡션 로딩 실패 ({caption_path}): {e}, 빈 캡션 사용")
            caption = ""

        input_ids = self.tokenizer(
            caption,
            max_length=self.tokenizer.model_max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        ).input_ids.squeeze(0)

        return {"pixel_values": pixel_values, "input_ids": input_ids}


def load_config(config_path: str) -> dict:
    """YAML 설정 파일을 로딩하고 필수 키 존재 여부를 검증한다.

    Args:
        config_path: YAML 파일 경로
    Returns:
        설정 딕셔너리
    Raises:
        FileNotFoundError: 파일 미존재
        KeyError: 필수 키 누락
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"설정 파일이 존재하지 않습니다: {config_path}")

    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # 필수 키 검증
    required_keys = ["model", "lora", "training", "dataset"]
    for key in required_keys:
        if key not in config:
            raise KeyError(f"필수 설정 키가 누락되었습니다: '{key}'")

    logger.info(f"설정 파일 로딩 완료: {config_path}")
    return config


def setup_lora_model(unet: UNet2DConditionModel, lora_config: dict) -> UNet2DConditionModel:
    """UNet에 LoRA 어댑터를 부착하고 반환한다.

    Args:
        unet: Stable Diffusion UNet 모델
        lora_config: {"rank": int, "alpha": int, "target_modules": list, "dropout": float}
    Returns:
        LoRA가 적용된 UNet 모델
    """
    config = LoraConfig(
        r=lora_config["rank"],
        lora_alpha=lora_config["alpha"],
        target_modules=lora_config["target_modules"],
        lora_dropout=lora_config.get("dropout", 0.0),
    )
    # LoRA 어댑터 부착
    unet = get_peft_model(unet, config)
    # 학습 가능 파라미터 수 출력
    trainable_params = sum(p.numel() for p in unet.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in unet.parameters())
    logger.info(
        f"LoRA 적용 완료 — 학습 파라미터: {trainable_params:,} / 전체: {total_params:,} "
        f"({100 * trainable_params / total_params:.2f}%)"
    )
    return unet


def train(config: dict, dry_run: bool = False) -> None:
    """LoRA 파인튜닝 메인 루프.

    Args:
        config: 전체 설정 딕셔너리
        dry_run: True이면 1 step만 실행 후 종료 (검증용)
    """
    train_cfg = config["training"]
    model_cfg = config["model"]
    lora_cfg = config["lora"]
    data_cfg = config["dataset"]

    # 1) 디바이스 결정
    if torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info(f"GPU 사용: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        logger.warning("GPU를 찾을 수 없습니다. CPU로 학습합니다 (매우 느릴 수 있음).")

    # 시드 고정
    seed = train_cfg.get("seed", 42)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # mixed precision 설정
    mixed_precision = train_cfg.get("mixed_precision", "no")
    dtype = torch.float32
    if mixed_precision == "fp16" and device.type == "cuda":
        dtype = torch.float16
    elif mixed_precision == "bf16" and device.type == "cuda":
        dtype = torch.bfloat16

    model_name = model_cfg["pretrained_model_name"]
    revision = model_cfg.get("revision", "main")

    # 2) 모델 로딩
    logger.info(f"모델 로딩 중: {model_name}")
    tokenizer = CLIPTokenizer.from_pretrained(model_name, subfolder="tokenizer", revision=revision)
    text_encoder = CLIPTextModel.from_pretrained(
        model_name, subfolder="text_encoder", revision=revision
    ).to(device, dtype=dtype)
    vae = AutoencoderKL.from_pretrained(
        model_name, subfolder="vae", revision=revision
    ).to(device, dtype=dtype)
    unet = UNet2DConditionModel.from_pretrained(
        model_name, subfolder="unet", revision=revision
    ).to(device)
    noise_scheduler = DDPMScheduler.from_pretrained(model_name, subfolder="scheduler", revision=revision)

    # VAE와 text_encoder는 고정 (학습하지 않음)
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)

    # 3) LoRA 적용
    unet = setup_lora_model(unet, lora_cfg)

    # 4) 데이터셋 생성
    dataset = GameArtDataset(
        image_dir=data_cfg["image_dir"],
        caption_dir=data_cfg["caption_dir"],
        tokenizer=tokenizer,
        resolution=train_cfg.get("resolution", 512),
    )
    dataloader = DataLoader(
        dataset,
        batch_size=train_cfg.get("batch_size", 1),
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    # 5) Optimizer 생성 — LoRA 파라미터만 학습
    optimizer = torch.optim.AdamW(
        [p for p in unet.parameters() if p.requires_grad],
        lr=train_cfg.get("learning_rate", 1e-4),
    )

    # 출력 디렉토리 생성
    output_dir = Path(train_cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    gradient_accumulation_steps = train_cfg.get("gradient_accumulation_steps", 1)
    epochs = train_cfg.get("epochs", 10)
    save_every = train_cfg.get("save_every_n_epochs", 2)
    vae_scaling_factor = 0.18215  # SD v1.5 VAE 스케일링 팩터

    logger.info(f"학습 시작 — epochs: {epochs}, batch_size: {train_cfg.get('batch_size', 1)}, "
                f"gradient_accumulation: {gradient_accumulation_steps}")

    # 6) 학습 루프
    global_step = 0
    try:
        for epoch in range(epochs):
            unet.train()
            epoch_loss = 0.0
            num_batches = 0

            for step, batch in enumerate(dataloader):
                pixel_values = batch["pixel_values"].to(device, dtype=dtype)
                input_ids = batch["input_ids"].to(device)

                # VAE로 이미지 → latent 인코딩
                with torch.no_grad():
                    latents = vae.encode(pixel_values).latent_dist.sample()
                    latents = latents * vae_scaling_factor

                # 랜덤 노이즈 생성
                noise = torch.randn_like(latents)

                # 랜덤 timestep 샘플링
                batch_size = latents.shape[0]
                timesteps = torch.randint(
                    0, noise_scheduler.config.num_train_timesteps,
                    (batch_size,), device=device
                ).long()

                # 노이즈 추가
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

                # 텍스트 인코딩
                with torch.no_grad():
                    encoder_hidden_states = text_encoder(input_ids)[0]
                    if dtype != torch.float32:
                        encoder_hidden_states = encoder_hidden_states.to(dtype=dtype)

                # UNet 순전파 — 노이즈 예측
                noisy_latents = noisy_latents.to(dtype=unet.dtype)
                noise_pred = unet(noisy_latents, timesteps, encoder_hidden_states).sample

                # MSE 손실 계산
                loss = F.mse_loss(noise_pred.float(), noise.float(), reduction="mean")
                loss = loss / gradient_accumulation_steps
                loss.backward()

                # Gradient accumulation
                if (step + 1) % gradient_accumulation_steps == 0:
                    optimizer.step()
                    optimizer.zero_grad()
                    global_step += 1

                epoch_loss += loss.item() * gradient_accumulation_steps
                num_batches += 1

                # 로깅
                if (step + 1) % 10 == 0 or step == 0:
                    logger.info(
                        f"Epoch [{epoch+1}/{epochs}] Step [{step+1}/{len(dataloader)}] "
                        f"Loss: {loss.item() * gradient_accumulation_steps:.6f}"
                    )

                # dry-run: 1 step만 실행 후 종료
                if dry_run:
                    logger.info("Dry-run 검증 완료 — 파이프라인이 정상 동작합니다.")
                    return

            # 에폭 평균 손실 로깅
            avg_loss = epoch_loss / max(num_batches, 1)
            logger.info(f"Epoch [{epoch+1}/{epochs}] 완료 — 평균 Loss: {avg_loss:.6f}")

            # 체크포인트 저장
            if (epoch + 1) % save_every == 0:
                ckpt_dir = output_dir / f"checkpoint-epoch-{epoch+1}"
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                unet.save_pretrained(str(ckpt_dir))
                logger.info(f"체크포인트 저장: {ckpt_dir}")

    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            logger.error(
                "GPU 메모리 부족(OOM)! 다음을 시도하세요:\n"
                "  - batch_size 줄이기\n"
                "  - gradient_accumulation_steps 늘리기\n"
                "  - resolution 줄이기"
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        raise

    # 7) 최종 LoRA 가중치 저장
    final_dir = output_dir / "lora_final"
    final_dir.mkdir(parents=True, exist_ok=True)
    unet.save_pretrained(str(final_dir))
    logger.info(f"학습 완료! 최종 LoRA 가중치 저장: {final_dir}")


def parse_args() -> argparse.Namespace:
    """CLI 인자 파싱. --config, --dry-run 플래그."""
    parser = argparse.ArgumentParser(description="Stable Diffusion LoRA 파인튜닝")
    parser.add_argument(
        "--config", type=str, default="config.yaml",
        help="YAML 설정 파일 경로 (기본값: config.yaml)"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="1 step만 실행하여 파이프라인 검증"
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    try:
        config = load_config(args.config)
        train(config, dry_run=args.dry_run)
    except FileNotFoundError as e:
        logger.error(f"파일 오류: {e}")
    except KeyError as e:
        logger.error(f"설정 오류: {e}")
    except ValueError as e:
        logger.error(f"데이터 오류: {e}")
    except Exception as e:
        logger.error(f"예기치 않은 오류: {e}", exc_info=True)
