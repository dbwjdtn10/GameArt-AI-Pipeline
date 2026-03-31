"""
공통 테스트 fixture 모듈.
모든 테스트에서 공유하는 설정, mock 객체, 클라이언트를 정의한다.
"""

import pytest
import yaml
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient


# ---------------------------------------------------------------------------
# 1) Config Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_config():
    """유효한 config.yaml 내용을 dict로 반환하는 fixture."""
    return {
        "model": {
            "name": "stable-diffusion-v1-5",
            "pretrained_path": "/models/sd-v1-5",
        },
        "dataset": {
            "name": "game_art",
            "image_dir": "/data/game_art/images",
            "resolution": 512,
            "batch_size": 4,
        },
        "training": {
            "epochs": 10,
            "learning_rate": 1e-4,
            "seed": 42,
            "output_dir": "/output/checkpoints",
        },
        "lora": {
            "rank": 8,
            "alpha": 16,
            "target_modules": ["q_proj", "v_proj", "k_proj", "out_proj"],
            "dropout": 0.05,
        },
    }


@pytest.fixture
def invalid_config():
    """필수 키가 누락된 잘못된 config dict를 반환하는 fixture.

    'model' 키와 'training' 키가 의도적으로 빠져 있다.
    """
    return {
        "dataset": {
            "name": "game_art",
        },
    }


@pytest.fixture
def tmp_config_file(tmp_path, sample_config):
    """tmp_path에 실제 config.yaml 파일을 생성하고 경로를 반환하는 fixture.

    sample_config fixture에 의존하여 정상 config를 YAML로 직렬화한다.
    """
    config_path = tmp_path / "config.yaml"
    with open(config_path, "w", encoding="utf-8") as f:
        yaml.dump(sample_config, f, default_flow_style=False)
    return config_path


# ---------------------------------------------------------------------------
# 2) Mock Pipeline Fixture
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_pipeline():
    """모델 파이프라인을 MagicMock 객체로 대체하는 fixture.

    학습(train_step, save_checkpoint)과 추론(generate) 양쪽 인터페이스를 모두 mock한다.
    """
    pipeline = MagicMock()
    # 학습용 mock 메서드
    pipeline.load_model.return_value = True
    pipeline.train_step.return_value = {"loss": 0.5}
    pipeline.save_checkpoint.return_value = True
    # 추론용 mock 메서드
    pipeline.generate.return_value = b"fake_image_bytes"
    pipeline.is_loaded = True
    return pipeline


# ---------------------------------------------------------------------------
# 3) FastAPI TestClient Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def test_client():
    """FastAPI TestClient 인스턴스를 반환하는 fixture.

    파이프라인 의존성을 mock으로 주입하여
    실제 모델 로딩 없이 API를 테스트할 수 있게 한다.
    """
    from src.api.app import app, get_pipeline

    # 정상 로딩된 파이프라인 mock
    mock_pipe = MagicMock()
    mock_pipe.is_loaded = True
    mock_pipe.generate.return_value = b"fake_image_bytes"

    # FastAPI 의존성 오버라이드로 mock 주입
    app.dependency_overrides[get_pipeline] = lambda: mock_pipe

    client = TestClient(app)
    yield client

    # 테스트 후 의존성 오버라이드 정리
    app.dependency_overrides.clear()


@pytest.fixture
def test_client_no_pipeline():
    """파이프라인이 로딩되지 않은 상태의 TestClient를 반환하는 fixture.

    파이프라인 미로딩 시 503 응답을 테스트하기 위해 사용한다.
    get_pipeline이 None을 반환하도록 오버라이드한다.
    """
    from src.api.app import app, get_pipeline

    # 파이프라인 미로딩 상태: None 반환
    app.dependency_overrides[get_pipeline] = lambda: None

    client = TestClient(app)
    yield client

    app.dependency_overrides.clear()
