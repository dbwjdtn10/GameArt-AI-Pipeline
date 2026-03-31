"""
API 엔드포인트 테스트 모듈.
FastAPI TestClient를 사용하여 각 엔드포인트의 요청/응답을 검증한다.

총 4개 테스트:
  - GET /health → 200 + {"status": "ok"}
  - POST /txt2img 필수필드 누락 → 422
  - POST /img2img 정상 요청 → 200, 잘못된 스키마 → 422
  - 파이프라인 미로딩 추론 요청 → 503
"""

import pytest
from unittest.mock import patch, MagicMock


class TestHealthEndpoint:
    """헬스체크 엔드포인트 테스트 (1개)."""

    def test_health_endpoint(self, test_client):
        """GET /health 요청 시 200 응답과 {"status": "ok"} body를 반환하는지 검증한다."""
        response = test_client.get("/health")

        assert response.status_code == 200, (
            f"기대: 200, 실제: {response.status_code}"
        )
        data = response.json()
        assert data["status"] == "ok", "헬스체크 응답의 status가 'ok'이어야 합니다"


class TestTxt2ImgEndpoint:
    """텍스트→이미지 변환 엔드포인트 테스트 (1개)."""

    def test_txt2img_missing_fields(self, test_client):
        """POST /txt2img에 필수 필드(prompt)가 누락되었을 때
        422 Unprocessable Entity를 반환하는지 검증한다.

        빈 JSON body를 전송하여 FastAPI의 Pydantic 유효성 검사를 트리거한다.
        """
        # 빈 body 전송 — prompt 필드 누락
        response = test_client.post("/txt2img", json={})

        assert response.status_code == 422, (
            f"필수 필드 누락 시 422를 반환해야 합니다. 실제: {response.status_code}"
        )

        # FastAPI 기본 검증 응답에는 detail 필드가 포함됨
        data = response.json()
        assert "detail" in data, "422 응답에 'detail' 필드가 있어야 합니다"


class TestImg2ImgEndpoint:
    """이미지→이미지 변환 엔드포인트 테스트 (2개)."""

    def test_img2img_valid_request(self, test_client):
        """POST /img2img에 올바른 스키마를 전송했을 때 200 정상 처리되는지 검증한다.

        1x1 투명 PNG를 base64 인코딩하여 image_base64 필드에 전달한다.
        """
        valid_payload = {
            "prompt": "pixel art sword, game asset",
            "image_base64": (
                "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAA"
                "DUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
            ),
            "strength": 0.75,
            "num_inference_steps": 30,
        }
        response = test_client.post("/img2img", json=valid_payload)

        assert response.status_code == 200, (
            f"정상 요청인데 200이 아닙니다. 실제: {response.status_code}"
        )

    def test_img2img_invalid_schema(self, test_client):
        """POST /img2img에 잘못된 스키마를 전송했을 때 422를 반환하는지 검증한다.

        prompt 누락 + strength에 문자열을 전달하여 두 가지 유효성 위반을 유발한다.
        """
        invalid_payload = {
            "strength": "잘못된_값",  # float이어야 하는데 문자열 전달
        }
        response = test_client.post("/img2img", json=invalid_payload)

        assert response.status_code == 422, (
            f"잘못된 스키마 시 422를 반환해야 합니다. 실제: {response.status_code}"
        )


class TestPipelineNotLoaded:
    """파이프라인 미로딩 상태 테스트 (1개)."""

    def test_pipeline_not_loaded_503(self, test_client_no_pipeline):
        """파이프라인이 로딩되지 않은 상태에서 추론 요청 시
        503 Service Unavailable을 반환하는지 검증한다.

        conftest의 test_client_no_pipeline fixture가
        get_pipeline → None을 반환하도록 오버라이드한다.
        """
        payload = {
            "prompt": "pixel art character, game sprite",
            "num_inference_steps": 20,
        }
        response = test_client_no_pipeline.post("/txt2img", json=payload)

        assert response.status_code == 503, (
            f"파이프라인 미로딩 시 503을 반환해야 합니다. 실제: {response.status_code}"
        )

        data = response.json()
        assert "detail" in data or "error" in data, (
            "503 응답에 에러 메시지가 포함되어야 합니다"
        )
