"""
API 엔드포인트 테스트 모듈.
api_server.py의 /health, /txt2img, /img2img, /models 엔드포인트를 검증한다.
"""

import pytest


class TestHealthEndpoint:
    """GET /health 테스트."""

    def test_health_returns_ok(self, test_client):
        """헬스체크가 200 + status=ok를 반환하는지 검증."""
        response = test_client.get("/health")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert "device" in data
        assert "lora_loaded" in data


class TestModelsEndpoint:
    """GET /models 테스트."""

    def test_models_returns_info(self, test_client):
        """모델 정보 조회가 200을 반환하는지 검증."""
        response = test_client.get("/models")

        assert response.status_code == 200
        data = response.json()
        assert "base_model" in data
        assert "loaded_loras" in data
        assert "loaded_pipelines" in data


class TestTxt2ImgEndpoint:
    """POST /txt2img 테스트."""

    def test_txt2img_missing_prompt(self, test_client):
        """필수 필드(prompt) 누락 시 422를 반환하는지 검증."""
        response = test_client.post("/txt2img", json={})

        assert response.status_code == 422
        data = response.json()
        assert "detail" in data

    def test_txt2img_invalid_steps(self, test_client):
        """steps가 범위 밖(200)일 때 422를 반환하는지 검증."""
        response = test_client.post("/txt2img", json={
            "prompt": "test",
            "steps": 200,  # max 150
        })

        assert response.status_code == 422


class TestImg2ImgEndpoint:
    """POST /img2img 테스트."""

    def test_img2img_missing_fields(self, test_client):
        """필수 필드 누락 시 422를 반환하는지 검증."""
        response = test_client.post("/img2img", json={
            "prompt": "test",
            # image 필드 누락
        })

        assert response.status_code == 422

    def test_img2img_invalid_strength(self, test_client):
        """strength가 범위 밖(1.5)일 때 422를 반환하는지 검증."""
        response = test_client.post("/img2img", json={
            "prompt": "test",
            "image": "invalid_base64",
            "strength": 1.5,  # max 1.0
        })

        assert response.status_code == 422
