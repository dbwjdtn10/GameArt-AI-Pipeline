"""
학습 파이프라인 테스트 모듈.
train_lora.py의 load_config, GameArtDataset, setup_lora_model을 검증한다.
"""

import pytest
import yaml
from unittest.mock import patch, MagicMock
from pathlib import Path


class TestLoadConfig:
    """config.yaml 로딩 관련 테스트."""

    def test_load_valid_config(self, tmp_config_file):
        """정상 config.yaml을 로딩하고 필수 키가 존재하는지 검증."""
        from train_lora import load_config

        config = load_config(str(tmp_config_file))

        assert "model" in config
        assert "lora" in config
        assert "training" in config
        assert "dataset" in config
        assert config["model"]["pretrained_model_name"] == "runwayml/stable-diffusion-v1-5"

    def test_missing_required_keys(self, tmp_path, invalid_config):
        """필수 키 누락 시 KeyError가 발생하는지 검증."""
        from train_lora import load_config

        bad_config_path = tmp_path / "bad_config.yaml"
        with open(bad_config_path, "w", encoding="utf-8") as f:
            yaml.dump(invalid_config, f)

        with pytest.raises(KeyError):
            load_config(str(bad_config_path))

    def test_file_not_found(self):
        """존재하지 않는 config 파일에 대해 FileNotFoundError 발생."""
        from train_lora import load_config

        with pytest.raises(FileNotFoundError):
            load_config("nonexistent_config.yaml")


class TestGameArtDataset:
    """GameArtDataset 초기화 테스트."""

    def test_dataset_init_with_matching_pairs(self, tmp_path):
        """이미지-캡션 쌍이 정상적으로 매칭되는지 검증."""
        from train_lora import GameArtDataset

        # 임시 이미지/캡션 디렉토리 생성
        img_dir = tmp_path / "images"
        cap_dir = tmp_path / "captions"
        img_dir.mkdir()
        cap_dir.mkdir()

        # 3개의 이미지-캡션 쌍 생성
        from PIL import Image
        for i in range(3):
            img = Image.new("RGB", (64, 64), color=(i * 80, 0, 0))
            img.save(img_dir / f"img_{i:03d}.png")
            (cap_dir / f"img_{i:03d}.txt").write_text(f"test caption {i}", encoding="utf-8")

        # 매칭 안 되는 캡션 1개 추가
        (cap_dir / "orphan.txt").write_text("orphan caption", encoding="utf-8")

        tokenizer = MagicMock()
        tokenizer.model_max_length = 77
        tokenizer.return_value = MagicMock(input_ids=MagicMock(squeeze=MagicMock(return_value=[0] * 77)))

        dataset = GameArtDataset(
            image_dir=str(img_dir),
            caption_dir=str(cap_dir),
            tokenizer=tokenizer,
            resolution=64,
        )

        assert len(dataset) == 3, "매칭되는 3쌍만 로딩되어야 합니다"

    def test_dataset_empty_raises(self, tmp_path):
        """이미지-캡션 쌍이 없으면 ValueError 발생."""
        from train_lora import GameArtDataset

        img_dir = tmp_path / "empty_images"
        cap_dir = tmp_path / "empty_captions"
        img_dir.mkdir()
        cap_dir.mkdir()

        tokenizer = MagicMock()
        with pytest.raises(ValueError, match="학습 데이터가 없습니다"):
            GameArtDataset(str(img_dir), str(cap_dir), tokenizer)

    def test_dataset_dir_not_found(self, tmp_path):
        """이미지 디렉토리가 없으면 FileNotFoundError 발생."""
        from train_lora import GameArtDataset

        tokenizer = MagicMock()
        with pytest.raises(FileNotFoundError):
            GameArtDataset(str(tmp_path / "no_dir"), str(tmp_path), tokenizer)


class TestSetupLoraModel:
    """LoRA 설정 적용 테스트."""

    @patch("train_lora.get_peft_model")
    def test_lora_config_applied(self, mock_get_peft, sample_config):
        """LoRA config가 올바르게 적용되는지 검증."""
        from train_lora import setup_lora_model

        mock_unet = MagicMock()
        mock_unet.parameters.return_value = [MagicMock(numel=MagicMock(return_value=100), requires_grad=True)]
        mock_get_peft.return_value = mock_unet

        result = setup_lora_model(mock_unet, sample_config["lora"])

        mock_get_peft.assert_called_once()
        assert result is not None
