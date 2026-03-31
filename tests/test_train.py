"""
학습 파이프라인 테스트 모듈.
config 로딩, 데이터셋 초기화, LoRA 설정, dry-run 학습, 에러 처리를 검증한다.

총 5개 테스트:
  - config 로딩 → 필수 키 존재 확인
  - GameArtDataset 초기화 → 속성 검증
  - LoRA config → rank, alpha, target_modules 검증
  - dry-run → mock 모델로 전체 파이프라인 실행
  - invalid config → ValueError/KeyError 발생 확인
"""

import pytest
import yaml
from unittest.mock import patch, MagicMock


class TestLoadConfig:
    """config.yaml 로딩 관련 테스트 (2개)."""

    def test_load_config(self, tmp_config_file):
        """config.yaml 파일을 정상 로딩하고 필수 키가 존재하는지 검증한다.

        검증 항목:
          - 최상위 필수 키: model, dataset, training, lora
          - 하위 필수 키: model.name, dataset.image_dir, training.learning_rate
        """
        from src.train import load_config

        config = load_config(str(tmp_config_file))

        # 최상위 필수 키 존재 확인
        assert "model" in config, "config에 'model' 키가 없습니다"
        assert "dataset" in config, "config에 'dataset' 키가 없습니다"
        assert "training" in config, "config에 'training' 키가 없습니다"
        assert "lora" in config, "config에 'lora' 키가 없습니다"

        # 하위 필수 키 존재 확인
        assert "name" in config["model"]
        assert "image_dir" in config["dataset"]
        assert "learning_rate" in config["training"]

    def test_invalid_config_error(self, tmp_path, invalid_config):
        """필수 필드가 누락된 config를 넣었을 때 적절한 예외가 발생하는지 검증한다.

        model, training 키가 빠져 있으므로 ValueError 또는 KeyError가 발생해야 한다.
        """
        from src.train import load_config

        # 잘못된 config를 임시 YAML 파일로 생성
        bad_config_path = tmp_path / "bad_config.yaml"
        with open(bad_config_path, "w", encoding="utf-8") as f:
            yaml.dump(invalid_config, f)

        # 필수 키 누락 시 ValueError 또는 KeyError 발생 기대
        with pytest.raises((ValueError, KeyError)):
            load_config(str(bad_config_path))


class TestGameArtDataset:
    """GameArtDataset 클래스 초기화 테스트 (1개)."""

    @patch("os.path.exists", return_value=True)
    @patch("os.listdir", return_value=["img_001.png", "img_002.png", "img_003.png"])
    def test_game_art_dataset_init(self, mock_listdir, mock_exists, sample_config):
        """GameArtDataset 클래스가 config 기반으로 정상 초기화되는지 검증한다.

        os.path.exists와 os.listdir를 mock하여 파일시스템 의존성을 제거한다.
        이미지 디렉토리 경로, 해상도, 데이터 개수 등 핵심 속성을 확인한다.
        """
        from src.train import GameArtDataset

        dataset_config = sample_config["dataset"]
        dataset = GameArtDataset(
            image_dir=dataset_config["image_dir"],
            resolution=dataset_config["resolution"],
        )

        # 초기화된 속성 검증
        assert dataset.image_dir == dataset_config["image_dir"]
        assert dataset.resolution == dataset_config["resolution"]
        assert len(dataset) == 3, "데이터셋 크기가 이미지 파일 수(3)와 일치해야 합니다"


class TestLoRAConfig:
    """LoRA 설정 파싱 및 적용 테스트 (1개)."""

    def test_lora_config(self, sample_config):
        """LoRA 관련 설정값이 올바르게 파싱되고 적용되는지 검증한다.

        검증 항목:
          - rank: 8
          - alpha: 16
          - target_modules: q_proj, v_proj 포함 여부
          - dropout: 0.05 (부동소수점 근사 비교)
        """
        from src.train import build_lora_config

        lora_cfg = build_lora_config(sample_config["lora"])

        assert lora_cfg.rank == 8, "LoRA rank가 8이어야 합니다"
        assert lora_cfg.alpha == 16, "LoRA alpha가 16이어야 합니다"
        assert "q_proj" in lora_cfg.target_modules
        assert "v_proj" in lora_cfg.target_modules
        # 부동소수점 비교는 pytest.approx 사용
        assert lora_cfg.dropout == pytest.approx(0.05)


class TestDryRunPipeline:
    """dry-run 모드 파이프라인 테스트 (1개)."""

    @patch("src.train.load_pretrained_model")
    @patch("src.train.build_lora_config")
    @patch("src.train.GameArtDataset")
    def test_dry_run_pipeline(
        self,
        MockDataset,
        MockLoRA,
        MockLoadModel,
        sample_config,
        mock_pipeline,
    ):
        """unittest.mock으로 모델을 대체하여 전체 학습 파이프라인이
        에러 없이 dry-run 완료되는지 검증한다.

        mock 대상:
          - load_pretrained_model: 사전학습 모델 로딩
          - build_lora_config: LoRA 설정 빌더
          - GameArtDataset: 데이터셋 클래스

        실제 모델 가중치 로딩 없이 파이프라인 흐름(호출 순서)만 확인한다.
        """
        from src.train import run_training

        # mock 반환값 설정
        MockLoadModel.return_value = MagicMock()
        MockLoRA.return_value = MagicMock()

        # 데이터셋 mock: __len__과 __getitem__ 구현
        mock_dataset = MagicMock()
        mock_dataset.__len__ = MagicMock(return_value=10)
        mock_dataset.__getitem__ = MagicMock(return_value={"image": "fake_tensor"})
        MockDataset.return_value = mock_dataset

        # dry-run 실행 — 예외 없이 완료되어야 함
        result = run_training(sample_config, dry_run=True)

        # 핵심 함수가 한 번씩 호출되었는지 확인
        MockLoadModel.assert_called_once()
        MockDataset.assert_called_once()
        assert result is not None, "dry-run 결과가 None이면 안 됩니다"
