# ============================================
# GameArt-AI-Pipeline 프로덕션 Dockerfile
# ============================================

# NVIDIA CUDA 베이스 이미지 (Ubuntu 22.04 + CUDA 12.2 + cuDNN)
# runtime 이미지 사용: 개발 도구 미포함으로 이미지 경량화
FROM nvidia/cuda:12.2.2-cudnn8-runtime-ubuntu22.04

# 메타데이터 라벨
LABEL maintainer="GameArt-AI Team"
LABEL description="GameArt-AI-Pipeline 프로덕션 API 서버"

# [피드백 반영] DEBIAN_FRONTEND를 ARG로 변경
# - ENV로 설정하면 런타임까지 남으므로, 빌드 전용 ARG가 적절
ARG DEBIAN_FRONTEND=noninteractive

# 환경변수 설정
# - PYTHONUNBUFFERED: 로그 버퍼링 비활성화 (컨테이너 로그 즉시 출력)
# - PYTHONDONTWRITEBYTECODE: .pyc 파일 생성 방지
# - MODEL_CACHE_DIR: AI 모델 캐시 저장 경로
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MODEL_CACHE_DIR=/app/model_cache

# [피드백 반영 - 심각도 높음] deadsnakes PPA 추가하여 Python 3.11 설치
# Ubuntu 22.04 기본 저장소에는 Python 3.10만 존재하므로
# deadsnakes PPA를 추가해야 Python 3.11 패키지를 설치할 수 있음
# - software-properties-common: add-apt-repository 명령어 제공
# - python3.11-distutils: pip 설치에 필요한 distutils 모듈
# - libgl1-mesa-glx: OpenCV 등 이미지 라이브러리 런타임 의존성
# - libglib2.0-0: GLib 공유 라이브러리
# - curl: 헬스체크용
# - 설치 후 apt 캐시 삭제로 이미지 크기 최소화
RUN apt-get update && apt-get install -y --no-install-recommends \
    software-properties-common \
    && add-apt-repository ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    python3.11-venv \
    python3.11-distutils \
    libgl1-mesa-glx \
    libglib2.0-0 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Python 기본 버전을 3.11로 설정
RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1 \
    && update-alternatives --install /usr/bin/python python /usr/bin/python3.11 1

# pip 설치 (python3.11용 pip 확보)
RUN curl -sS https://bootstrap.pypa.io/get-pip.py | python3.11

# 작업 디렉토리 설정
WORKDIR /app

# Python 의존성 설치 (레이어 캐싱 최적화: requirements.txt만 먼저 복사)
# 소스코드가 변경되어도 의존성 레이어는 캐시 유지됨
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# [피드백 반영 - 보안] 비root 사용자 생성
# 프로덕션 환경에서 root 실행은 보안 위험이 있으므로 전용 사용자로 실행
RUN useradd -m -u 1000 -s /bin/bash appuser

# 애플리케이션 소스코드 전체 복사
COPY . .

# 모델 캐시 디렉토리 생성 및 소유권 설정 (볼륨 마운트 포인트)
RUN mkdir -p ${MODEL_CACHE_DIR} \
    && chown -R appuser:appuser /app

# [피드백 반영 - 심각도 중간] VOLUME JSON 형식에서 환경변수 미확장 문제 수정
# JSON 배열 형식은 셸 확장을 수행하지 않으므로 경로를 직접 지정
VOLUME ["/app/model_cache"]

# API 서버 포트 노출
EXPOSE 8000

# 헬스체크: 30초 간격으로 API 서버 상태 확인
# - start-period: 최초 기동 시 모델 로딩 대기 시간 (60초)
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# [피드백 반영 - 보안] 비root 사용자로 전환
USER appuser

# uvicorn으로 API 서버 실행
# - workers 2: 프로덕션 기본 워커 수 (GPU VRAM 경합 방지를 위해 최소화)
# - host 0.0.0.0: 컨테이너 외부에서 접근 허용
CMD ["uvicorn", "api_server:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
