#!/usr/bin/env python3
"""
experiment_tracker.py — LoRA 실험 추적 모듈

LoRA 학습 실험의 생성·로깅·비교·리포트를 단일 파일로 관리한다.

사용법:
    # 학습 모드: 새 실험 생성 후 데모 로깅
    python experiment_tracker.py --mode train --experiment-id my_exp_01

    # 비교 모드: 두 실험의 메트릭·이미지 비교 HTML 리포트 생성
    python experiment_tracker.py --mode compare --experiment-id exp01 exp02
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import uuid
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from torch.utils.tensorboard import SummaryWriter
from torchvision.utils import make_grid, save_image

# ──────────────────────────────────────────────
# 상수
# ──────────────────────────────────────────────
BASE_DIR = Path("experiments")

# 실험 하위 디렉토리 이름
_SUBDIRS = ("logs", "weights", "samples", "reports")


# ============================================================
# 1. ExperimentManager — 실험 생성 / 로드 / 디렉토리 관리
# ============================================================
class ExperimentManager:
    """실험의 전체 생명주기를 관리하는 핵심 클래스.

    - 고유 ID 기반 실험 디렉토리 생성
    - config JSON 스냅샷 저장·로드
    - 메트릭 누적 저장·로드
    - LoRA 가중치 경로 기록
    - 실험 목록 조회
    """

    def __init__(self, base_dir: Path = BASE_DIR) -> None:
        """초기화.

        Args:
            base_dir: 모든 실험이 저장될 루트 디렉토리.
        """
        self.base_dir = base_dir
        self.base_dir.mkdir(parents=True, exist_ok=True)

        # 현재 활성 실험 상태
        self._experiment_id: Optional[str] = None
        self._experiment_dir: Optional[Path] = None
        self._logger: Optional[TensorBoardLogger] = None

    # ---- 실험 생성 / 로드 ----

    def create_experiment(
        self,
        experiment_id: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
    ) -> str:
        """새 실험을 생성하고 디렉토리 구조를 초기화한다.

        Args:
            experiment_id: 사용자 지정 ID. None이면 타임스탬프+UUID로 자동 생성.
            config: 실험 설정 딕셔너리. 스냅샷으로 저장된다.

        Returns:
            생성된 실험 ID 문자열.
        """
        # ID가 없으면 타임스탬프 + UUID 조합으로 자동 생성
        if experiment_id is None:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            short_uuid = uuid.uuid4().hex[:8]
            experiment_id = f"{ts}_{short_uuid}"

        exp_dir = self.base_dir / experiment_id
        if exp_dir.exists():
            print(f"[경고] 기존 실험 디렉토리가 존재합니다: {exp_dir}")

        # 하위 디렉토리 일괄 생성
        for sub in _SUBDIRS:
            (exp_dir / sub).mkdir(parents=True, exist_ok=True)

        self._experiment_id = experiment_id
        self._experiment_dir = exp_dir

        # config 스냅샷 저장
        config = config or {}
        config.setdefault("experiment_id", experiment_id)
        config.setdefault("created_at", datetime.now().isoformat())
        self._save_json(exp_dir / "config.json", config)

        # 빈 메트릭 파일 초기화
        if not (exp_dir / "metrics.json").exists():
            self._save_json(exp_dir / "metrics.json", {"steps": []})

        # TensorBoard 로거 자동 초기화
        self._logger = TensorBoardLogger(exp_dir / "logs")

        print(f"[실험 생성] {experiment_id}  →  {exp_dir}")
        return experiment_id

    def load_experiment(self, experiment_id: str) -> Dict[str, Any]:
        """기존 실험의 config를 로드한다.

        Args:
            experiment_id: 로드할 실험 ID.

        Returns:
            저장된 config 딕셔너리.

        Raises:
            FileNotFoundError: 실험 디렉토리가 없을 때.
        """
        exp_dir = self.base_dir / experiment_id
        config_path = exp_dir / "config.json"
        if not config_path.exists():
            raise FileNotFoundError(f"실험을 찾을 수 없습니다: {experiment_id}")

        self._experiment_id = experiment_id
        self._experiment_dir = exp_dir
        self._logger = TensorBoardLogger(exp_dir / "logs")

        return self._load_json(config_path)

    def list_experiments(self) -> List[str]:
        """저장된 모든 실험 ID를 반환한다."""
        if not self.base_dir.exists():
            return []
        return sorted(
            d.name for d in self.base_dir.iterdir()
            if d.is_dir() and (d / "config.json").exists()
        )

    # ---- 메트릭 / 가중치 기록 ----

    def log_step(
        self,
        step: int,
        loss: float,
        lr: float,
        extra: Optional[Dict[str, float]] = None,
    ) -> None:
        """한 스텝의 스칼라 메트릭을 기록한다.

        TensorBoard 로깅과 metrics.json 누적을 동시에 수행한다.

        Args:
            step: 글로벌 스텝 번호.
            loss: 손실 값.
            lr: 현재 학습률.
            extra: 추가 스칼라 메트릭 딕셔너리 (선택).
        """
        self._ensure_active()

        # TensorBoard 스칼라 기록
        self._logger.log_scalar("loss", loss, step)
        self._logger.log_scalar("learning_rate", lr, step)
        if extra:
            for key, val in extra.items():
                self._logger.log_scalar(key, val, step)

        # metrics.json에 누적 저장
        metrics_path = self._experiment_dir / "metrics.json"
        data = self._load_json(metrics_path)
        entry: Dict[str, Any] = {"step": step, "loss": loss, "lr": lr}
        if extra:
            entry.update(extra)
        data["steps"].append(entry)
        self._save_json(metrics_path, data)

    def log_image(
        self,
        tag: str,
        image_tensor: torch.Tensor,
        step: int,
    ) -> None:
        """생성 샘플 이미지를 TensorBoard에 기록하고 파일로도 저장한다.

        Args:
            tag: 이미지 태그 (예: 'sample').
            image_tensor: (C, H, W) 또는 (N, C, H, W) 형태의 이미지 텐서.
            step: 글로벌 스텝 번호.
        """
        self._ensure_active()

        # TensorBoard에 이미지 기록
        self._logger.log_image(tag, image_tensor, step)

        # samples/ 디렉토리에 PNG 파일로 저장
        save_path = self._experiment_dir / "samples" / f"{tag}_step{step}.png"
        if image_tensor.dim() == 4:
            grid = make_grid(image_tensor, nrow=4, normalize=True)
            save_image(grid, save_path)
        else:
            save_image(image_tensor, save_path)

    def record_weights_path(self, path: str, step: Optional[int] = None) -> None:
        """LoRA 가중치 파일 경로를 config에 기록한다.

        Args:
            path: 가중치 파일의 경로 문자열.
            step: 해당 가중치의 학습 스텝 (선택).
        """
        self._ensure_active()
        config_path = self._experiment_dir / "config.json"
        config = self._load_json(config_path)

        # 가중치 이력 관리
        weights_log = config.setdefault("weights_history", [])
        weights_log.append({
            "path": path,
            "step": step,
            "recorded_at": datetime.now().isoformat(),
        })
        config["latest_weights"] = path
        self._save_json(config_path, config)

    def close(self) -> None:
        """TensorBoard 로거를 닫고 활성 실험 상태를 초기화한다."""
        if self._logger:
            self._logger.close()
        self._experiment_id = None
        self._experiment_dir = None
        self._logger = None

    # ---- 프로퍼티 ----

    @property
    def experiment_id(self) -> Optional[str]:
        return self._experiment_id

    @property
    def experiment_dir(self) -> Optional[Path]:
        return self._experiment_dir

    @property
    def logger(self) -> Optional["TensorBoardLogger"]:
        return self._logger

    # ---- 내부 유틸 ----

    def _ensure_active(self) -> None:
        """활성 실험이 있는지 확인한다."""
        if self._experiment_dir is None:
            raise RuntimeError(
                "활성 실험이 없습니다. create_experiment 또는 load_experiment를 먼저 호출하세요."
            )

    @staticmethod
    def _save_json(path: Path, data: Any) -> None:
        """JSON 파일을 UTF-8로 저장한다."""
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    @staticmethod
    def _load_json(path: Path) -> Any:
        """JSON 파일을 UTF-8로 로드한다."""
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)


# ============================================================
# 2. TensorBoardLogger — SummaryWriter 래퍼
# ============================================================
class TensorBoardLogger:
    """TensorBoard SummaryWriter를 감싸는 경량 로깅 클래스.

    스칼라(loss, lr 등)와 이미지를 간편하게 기록한다.
    """

    def __init__(self, log_dir: Path) -> None:
        """초기화.

        Args:
            log_dir: TensorBoard 이벤트 파일이 저장될 디렉토리.
        """
        self.log_dir = log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self._writer = SummaryWriter(log_dir=str(log_dir))

    def log_scalar(self, tag: str, value: float, step: int) -> None:
        """스칼라 값을 기록한다.

        Args:
            tag: 메트릭 이름 (예: 'loss', 'learning_rate').
            value: 스칼라 값.
            step: 글로벌 스텝 번호.
        """
        self._writer.add_scalar(tag, value, step)

    def log_image(self, tag: str, image_tensor: torch.Tensor, step: int) -> None:
        """이미지를 기록한다.

        Args:
            tag: 이미지 태그.
            image_tensor: (C, H, W) 또는 (N, C, H, W) 텐서.
            step: 글로벌 스텝 번호.
        """
        if image_tensor.dim() == 4:
            # 배치 이미지인 경우 그리드로 합성
            grid = make_grid(image_tensor, nrow=4, normalize=True)
            self._writer.add_image(tag, grid, step)
        else:
            self._writer.add_image(tag, image_tensor, step)

    def close(self) -> None:
        """SummaryWriter를 닫는다."""
        self._writer.close()


# ============================================================
# 3. MetricCalculator — 메트릭 계산 인터페이스 (플러그인 방식)
# ============================================================
class MetricCalculator(ABC):
    """FID, CLIP Score 등 메트릭 계산을 위한 추상 인터페이스.

    외부 라이브러리 의존을 최소화하기 위해 플러그인 방식으로 설계한다.
    사용자는 이 클래스를 상속하여 원하는 메트릭 계산 로직을 주입할 수 있다.
    """

    @abstractmethod
    def compute(
        self,
        images_a: List[Path],
        images_b: List[Path],
    ) -> Dict[str, float]:
        """두 이미지 세트 간 메트릭을 계산한다.

        Args:
            images_a: 첫 번째 실험의 생성 이미지 경로 리스트.
            images_b: 두 번째 실험의 생성 이미지 경로 리스트.

        Returns:
            메트릭 이름-값 딕셔너리 (예: {"fid": 12.3, "clip_score": 0.82}).
        """
        ...


class DummyMetricCalculator(MetricCalculator):
    """메트릭 계산 플레이스홀더.

    실제 FID/CLIP Score 계산 라이브러리가 없을 때 사용하는 더미 구현.
    -1.0을 반환하여 미계산 상태를 명시한다.
    """

    def compute(
        self,
        images_a: List[Path],
        images_b: List[Path],
    ) -> Dict[str, float]:
        """더미 메트릭을 반환한다."""
        return {
            "fid": -1.0,        # 실제 계산 미구현 표시
            "clip_score": -1.0,  # 실제 계산 미구현 표시
        }


# ============================================================
# 4. ExperimentComparator — 실험 비교 + HTML 리포트 생성
# ============================================================
class ExperimentComparator:
    """두 실험의 메트릭과 생성 이미지를 비교하여 HTML 리포트를 생성한다."""

    def __init__(
        self,
        base_dir: Path = BASE_DIR,
        metric_calculator: Optional[MetricCalculator] = None,
    ) -> None:
        """초기화.

        Args:
            base_dir: 실험 루트 디렉토리.
            metric_calculator: 메트릭 계산기. None이면 DummyMetricCalculator 사용.
        """
        self.base_dir = base_dir
        self.metric_calc = metric_calculator or DummyMetricCalculator()

    def compare(self, id_a: str, id_b: str) -> Path:
        """두 실험을 비교하고 HTML 리포트를 생성한다.

        Args:
            id_a: 첫 번째 실험 ID.
            id_b: 두 번째 실험 ID.

        Returns:
            생성된 HTML 리포트 파일 경로.
        """
        dir_a = self.base_dir / id_a
        dir_b = self.base_dir / id_b

        # 두 실험 디렉토리 존재 확인
        for d, eid in [(dir_a, id_a), (dir_b, id_b)]:
            if not (d / "config.json").exists():
                raise FileNotFoundError(f"실험을 찾을 수 없습니다: {eid}")

        # 메트릭 JSON 로드
        metrics_a = self._load_metrics(dir_a)
        metrics_b = self._load_metrics(dir_b)

        # config 로드
        config_a = self._load_json(dir_a / "config.json")
        config_b = self._load_json(dir_b / "config.json")

        # 생성 이미지 수집
        samples_a = sorted((dir_a / "samples").glob("*.png"))
        samples_b = sorted((dir_b / "samples").glob("*.png"))

        # 이미지 메트릭 계산 (플러그인)
        image_metrics = self.metric_calc.compute(samples_a, samples_b)

        # HTML 리포트 생성 — 양쪽 실험 디렉토리에 저장
        report_path = dir_a / "reports" / f"compare_{id_a}_vs_{id_b}.html"
        report_path.parent.mkdir(parents=True, exist_ok=True)

        html = self._build_html(
            id_a, id_b,
            config_a, config_b,
            metrics_a, metrics_b,
            samples_a, samples_b,
            image_metrics,
        )
        report_path.write_text(html, encoding="utf-8")

        # 비교 대상 실험 디렉토리에도 리포트 복사
        report_copy = dir_b / "reports" / f"compare_{id_a}_vs_{id_b}.html"
        report_copy.parent.mkdir(parents=True, exist_ok=True)
        report_copy.write_text(html, encoding="utf-8")

        print(f"[비교 리포트 생성] {report_path}")
        return report_path

    # ---- 내부 메서드 ----

    def _load_metrics(self, exp_dir: Path) -> Dict[str, Any]:
        """실험 디렉토리에서 metrics.json을 로드한다."""
        path = exp_dir / "metrics.json"
        if path.exists():
            return self._load_json(path)
        return {"steps": []}

    @staticmethod
    def _load_json(path: Path) -> Any:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _image_to_base64(self, img_path: Path) -> str:
        """이미지 파일을 base64 인라인 데이터 URI로 변환한다."""
        data = img_path.read_bytes()
        b64 = base64.b64encode(data).decode("utf-8")
        return f"data:image/png;base64,{b64}"

    def _build_html(
        self,
        id_a: str, id_b: str,
        config_a: dict, config_b: dict,
        metrics_a: dict, metrics_b: dict,
        samples_a: List[Path], samples_b: List[Path],
        image_metrics: Dict[str, float],
    ) -> str:
        """비교 HTML 리포트 전체를 생성한다."""

        # --- 메트릭 요약 테이블 행 ---
        def _last_metric(m: dict, key: str) -> str:
            """metrics.json에서 마지막 스텝의 특정 메트릭 값을 추출한다."""
            steps = m.get("steps", [])
            if not steps:
                return "N/A"
            last = steps[-1]
            return f"{last.get(key, 'N/A')}"

        metric_rows = ""
        for key in ("loss", "lr"):
            val_a = _last_metric(metrics_a, key)
            val_b = _last_metric(metrics_b, key)
            metric_rows += (
                f"<tr><td>{key}</td><td>{val_a}</td><td>{val_b}</td></tr>\n"
            )

        # 이미지 메트릭 (FID, CLIP Score 등)
        for key, val in image_metrics.items():
            display = f"{val:.4f}" if val >= 0 else "미계산"
            metric_rows += (
                f"<tr><td>{key}</td>"
                f"<td colspan='2' style='text-align:center'>{display}</td></tr>\n"
            )

        # --- 이미지 side-by-side 테이블 행 ---
        max_images = max(len(samples_a), len(samples_b))
        image_pairs = ""
        for i in range(max_images):
            img_a_html = ""
            img_b_html = ""
            if i < len(samples_a):
                src_a = self._image_to_base64(samples_a[i])
                img_a_html = (
                    f'<img src="{src_a}" style="max-width:100%"/>'
                    f"<br><small>{samples_a[i].name}</small>"
                )
            if i < len(samples_b):
                src_b = self._image_to_base64(samples_b[i])
                img_b_html = (
                    f'<img src="{src_b}" style="max-width:100%"/>'
                    f"<br><small>{samples_b[i].name}</small>"
                )
            image_pairs += f"""
            <tr>
                <td style="text-align:center">{img_a_html}</td>
                <td style="text-align:center">{img_b_html}</td>
            </tr>"""

        # --- Config JSON 문자열 ---
        config_a_str = json.dumps(config_a, ensure_ascii=False, indent=2)
        config_b_str = json.dumps(config_b, ensure_ascii=False, indent=2)

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # --- 최종 HTML 조립 ---
        no_image_row = (
            '<tr><td colspan="2" style="text-align:center">'
            "저장된 샘플 이미지가 없습니다.</td></tr>"
        )

        html = f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8"/>
<title>실험 비교: {id_a} vs {id_b}</title>
<style>
    body {{ font-family: 'Segoe UI', sans-serif; margin: 2rem; background: #f8f9fa; }}
    h1 {{ color: #333; border-bottom: 2px solid #007bff; padding-bottom: 0.5rem; }}
    h2 {{ color: #555; margin-top: 2rem; }}
    table {{ border-collapse: collapse; width: 100%; margin: 1rem 0; }}
    th, td {{ border: 1px solid #ddd; padding: 0.6rem 1rem; text-align: left; }}
    th {{ background: #007bff; color: #fff; }}
    tr:nth-child(even) {{ background: #f2f2f2; }}
    pre {{ background: #272822; color: #f8f8f2; padding: 1rem; border-radius: 4px;
           overflow-x: auto; font-size: 0.85rem; }}
    .meta {{ color: #888; font-size: 0.85rem; }}
</style>
</head>
<body>
<h1>LoRA 실험 비교 리포트</h1>
<p class="meta">생성 시각: {timestamp}</p>
<p><strong>{id_a}</strong> vs <strong>{id_b}</strong></p>

<h2>메트릭 비교</h2>
<table>
<tr><th>메트릭</th><th>{id_a}</th><th>{id_b}</th></tr>
{metric_rows}
</table>

<h2>생성 이미지 비교 (Side-by-Side)</h2>
<table>
<tr><th style="width:50%">{id_a}</th><th style="width:50%">{id_b}</th></tr>
{image_pairs if image_pairs else no_image_row}
</table>

<h2>Config 비교</h2>
<h3>{id_a}</h3>
<pre>{config_a_str}</pre>
<h3>{id_b}</h3>
<pre>{config_b_str}</pre>

</body>
</html>"""
        return html


# ============================================================
# 5. cli_main — CLI 진입점
# ============================================================
def cli_main() -> None:
    """argparse 기반 CLI 진입점.

    사용법:
        python experiment_tracker.py --mode train --experiment-id my_exp
        python experiment_tracker.py --mode compare --experiment-id exp01 exp02
    """
    parser = argparse.ArgumentParser(
        description="LoRA 실험 추적 모듈 — 실험 생성·로깅·비교를 관리합니다.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["train", "compare"],
        help="실행 모드: train(학습 실험 생성) 또는 compare(실험 비교)",
    )
    parser.add_argument(
        "--experiment-id",
        type=str,
        nargs="+",
        required=True,
        help="실험 ID. train 모드: 1개, compare 모드: 2개 필요",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="(train 모드) config JSON 파일 경로. 없으면 기본 config 사용",
    )

    args = parser.parse_args()

    if args.mode == "train":
        # ---- 학습 모드 ----
        exp_id = args.experiment_id[0]

        # config 로드: 사용자 지정 파일이 있으면 사용, 없으면 기본값
        if args.config and Path(args.config).exists():
            with open(args.config, "r", encoding="utf-8") as f:
                config = json.load(f)
        else:
            # 기본 LoRA config 예시
            config = {
                "model": "stable-diffusion-v1-5",
                "lora_rank": 4,
                "lora_alpha": 4,
                "learning_rate": 1e-4,
                "batch_size": 4,
                "max_steps": 1000,
                "seed": 42,
            }

        manager = ExperimentManager()
        manager.create_experiment(experiment_id=exp_id, config=config)

        # 데모: 가상의 학습 루프를 시뮬레이션하여 로깅을 보여준다
        print("[데모] 가상 학습 루프 5 스텝 시뮬레이션...")
        for step in range(1, 6):
            # 감소하는 loss와 lr decay를 시뮬레이션
            fake_loss = 1.0 / math.sqrt(step)
            fake_lr = config["learning_rate"] * (1 - step / 10)
            manager.log_step(step=step, loss=fake_loss, lr=fake_lr)

            # 매 2스텝마다 더미 이미지 기록
            if step % 2 == 0:
                dummy_img = torch.rand(3, 64, 64)
                manager.log_image("sample", dummy_img, step)

            print(f"  step {step}: loss={fake_loss:.4f}, lr={fake_lr:.6f}")

        # 가중치 경로 기록 예시
        weights_path = str(manager.experiment_dir / "weights" / "lora_final.pt")
        manager.record_weights_path(weights_path, step=5)

        manager.close()
        print(f"[완료] 실험 '{exp_id}' 학습 시뮬레이션 종료.")
        print(
            f"  TensorBoard: tensorboard --logdir "
            f"{manager.base_dir / exp_id / 'logs'}"
        )

    elif args.mode == "compare":
        # ---- 비교 모드 ----
        if len(args.experiment_id) < 2:
            parser.error(
                "compare 모드에서는 --experiment-id에 2개의 실험 ID가 필요합니다."
            )

        id_a, id_b = args.experiment_id[0], args.experiment_id[1]
        comparator = ExperimentComparator()

        try:
            report_path = comparator.compare(id_a, id_b)
            print(f"[완료] 비교 리포트: {report_path}")
            print(f"  브라우저에서 열기: file:///{report_path.resolve()}")
        except FileNotFoundError as e:
            print(f"[오류] {e}")


# ============================================================
# 진입점
# ============================================================
if __name__ == "__main__":
    cli_main()
