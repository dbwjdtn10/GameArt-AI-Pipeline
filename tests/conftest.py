"""
공통 테스트 fixture 모듈.
실제 프로젝트 구조(train_lora.py, api_server.py)에 맞춰 정의.
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml

# 프로젝트 루트를 sys.path에 추가 (tests/ 디렉토리에서 실행 시)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------------------------
# 1) Config Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_config():
    """train_lora.py의 load_config가 기대하는 유효한 config dict."""
    return {
        "model": {
            "pretrained_model_name": "runwayml/stable-diffusion-v1-5",
            "revision": "main",
        },
        "lora": {
            "rank": 4,
            "alpha": 4,
            "target_modules": ["to_q", "to_v", "to_k", "to_out.0"],
            "dropout": 0.0,
        },
        "training": {
            "output_dir": "./outputs",
            "learning_rate": 1e-4,
            "epochs": 10,
            "batch_size": 1,
            "gradient_accumulation_steps": 4,
            "resolution": 512,
            "mixed_precision": "no",
            "seed": 42,
            "save_every_n_epochs": 2,
        },
        "dataset": {
            "image_dir": "./data/images",
            "caption_dir": "./data/captions",
        },
    }


@pytest.fixture
def invalid_config():
    """필수 키(model, lora)가 누락된 잘못된 config dict."""
    return {
        "dataset": {
            "image_dir": "./data/images",
            "caption_dir": "./data/captions",
        },
    }


@pytest.fixture
def tmp_config_file(tmp_path, sample_config):
    """tmp_path에 실제 config.yaml 파일을 생성하고 경로를 반환."""
    config_path = tmp_path / "config.yaml"
    with open(config_path, "w", encoding="utf-8") as f:
        yaml.dump(sample_config, f, default_flow_style=False)
    return config_path


# ---------------------------------------------------------------------------
# 2) FastAPI TestClient Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def test_client():
    """api_server.py의 FastAPI 앱에 대한 TestClient.
    모델 파이프라인은 로딩하지 않으므로 /health만 정상 동작.
    """
    from fastapi.testclient import TestClient
    from api_server import app
    return TestClient(app)
