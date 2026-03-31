# GameArt-AI-Pipeline

Stable Diffusion + LoRA 기반 **게임 아트 에셋 자동 생성 파이프라인**입니다.
LoRA 파인튜닝 학습부터 API 서빙, 배치 대량 생성, 품질 평가, 실험 추적까지 이미지 생성 AI의 **End-to-End 프로덕션 파이프라인**을 제공합니다.

## 아키텍처

```
[데이터 준비]                    [프롬프트 템플릿]
 images/ + captions/             templates/*.yaml
        │                              │
        ▼                              ▼
┌──────────────┐           ┌────────────────────┐
│ train_lora.py│           │ batch_generate.py   │
│  LoRA 학습   │           │  배치 대량 생성      │
│  (diffusers  │           │  (asyncio 병렬,     │
│   + peft)    │           │   변수 치환,        │
└──────┬───────┘           │   재시도 로직)      │
       │ LoRA 가중치        └─────────┬──────────┘
       ▼                             │ API 호출
┌──────────────┐                     │
│ api_server.py│◄────────────────────┘
│  FastAPI     │
│  txt2img     │──── 생성 이미지 ────┐
│  img2img     │                    │
│  inpaint     │                    ▼
│  ControlNet  │           ┌──────────────────┐
│  LoRA 핫스왑  │           │  evaluate.py      │
└──────────────┘           │  FID Score        │
                           │  CLIP Score       │
┌──────────────────┐       │  JSON 리포트      │
│experiment_tracker│       └──────────────────┘
│  TensorBoard     │
│  실험 버전 관리    │
│  A/B 비교 리포트   │
└──────────────────┘
```

## 핵심 기능

### 1. LoRA 파인튜닝 (`train_lora.py`)

게임 아트 스타일에 특화된 Stable Diffusion LoRA 어댑터를 학습합니다.

- **diffusers + peft** 기반 UNet LoRA 학습 (rank, alpha, target_modules 커스터마이징)
- YAML 설정 기반 하이퍼파라미터 관리
- 이미지-캡션 쌍 자동 매칭 + 불일치 경고
- Gradient Accumulation, Mixed Precision (fp16/bf16)
- 주기적 체크포인트 저장 + OOM 자동 감지/복구
- `--dry-run` 모드로 GPU 없이 파이프라인 검증

```bash
# 학습 실행
python train_lora.py --config config.yaml

# 파이프라인 검증 (1 step만 실행)
python train_lora.py --config config.yaml --dry-run
```

### 2. 추론 API 서버 (`api_server.py`)

FastAPI 기반 이미지 생성 추론 서버로, 4가지 생성 모드를 지원합니다.

| 엔드포인트 | 기능 | 설명 |
|-----------|------|------|
| `POST /txt2img` | 텍스트→이미지 | 프롬프트 기반 이미지 생성 |
| `POST /img2img` | 이미지→이미지 | 입력 이미지를 프롬프트 기반으로 변환 |
| `POST /inpaint` | 인페인팅 | 마스크 영역만 선택적 재생성 |
| `POST /controlnet` | 조건부 생성 | Canny/Depth 조건으로 구도 제어 |
| `POST /lora/load` | LoRA 핫스왑 | 런타임 LoRA 가중치 교체 |
| `GET /models` | 모델 목록 | 로딩된 모델/LoRA 정보 조회 |
| `GET /health` | 헬스체크 | 서버 상태, GPU 정보, LoRA 상태 |

- Pydantic v2 스키마 검증 (resolution, steps, cfg_scale 범위 제한)
- Base64 / Streaming 응답 지원
- GPU OOM 자동 감지 → 캐시 정리 → 503 응답

```bash
python api_server.py --config config.yaml

# txt2img 요청 예시
curl -X POST http://localhost:8000/txt2img \
  -H "Content-Type: application/json" \
  -d '{"prompt": "pixel art game character, warrior, epic fantasy"}'
```

### 3. 배치 대량 생성 (`batch_generate.py`)

프롬프트 템플릿 시스템과 비동기 병렬 처리로 게임 에셋을 대량 생성합니다.

- **YAML 템플릿**: 카테고리별(캐릭터/배경/아이템) 프롬프트 + 변수 치환 (`{style}`, `{weapon_type}` 등)
- **asyncio + aiohttp**: 비동기 병렬 API 호출로 처리량 극대화
- 실패 자동 재시도 (configurable retry count)
- 이미지 + 메타데이터 JSON 쌍 저장, 디렉토리 자동 구조화

```bash
# 캐릭터 템플릿으로 10장 배치 생성
python batch_generate.py --template templates/character.yaml --count 10

# 변수 오버라이드
python batch_generate.py --template templates/item.yaml --count 20 \
  --var style="pixel art" --var rarity="legendary"
```

### 4. 품질 평가 (`evaluate.py`)

생성된 이미지의 품질을 정량적으로 측정합니다.

- **FID Score** (clean-fid): 생성 이미지 vs 레퍼런스 이미지 분포 유사도 (낮을수록 좋음)
- **CLIP Score** (open_clip ViT-B-32): 이미지-텍스트 정합성 (높을수록 좋음)
- 배치 단위 처리 + 손상 이미지 자동 스킵
- JSON 리포트 자동 생성 (점수, 이미지 수, 타임스탬프)

```bash
python evaluate.py --config config.yaml
```

출력 예시:
```json
{
  "fid_score": 42.15,
  "clip_score": 0.287,
  "num_generated_images": 100,
  "num_reference_images": 500,
  "timestamp": "2026-03-31T14:30:00"
}
```

### 5. 실험 추적 (`experiment_tracker.py`)

LoRA 학습 실험을 체계적으로 관리하고 비교합니다.

- **TensorBoard 로깅**: loss curve, learning rate, 생성 샘플 이미지 기록
- **실험 버전 관리**: 고유 ID 부여, config 스냅샷 저장, LoRA 가중치 경로 기록
- **A/B 비교 리포트**: 두 실험 간 FID/CLIP Score 비교 테이블 + 생성 이미지 side-by-side HTML 리포트

```bash
# 실험 추적과 함께 학습
python experiment_tracker.py --mode train --config config.yaml

# 두 실험 비교 리포트 생성
python experiment_tracker.py --mode compare \
  --experiment-id exp_001 exp_002
```

### 6. Docker 프로덕션 배포

GPU 지원 프로덕션 환경 배포를 위한 컨테이너 설정입니다.

- NVIDIA CUDA 12.2 베이스 이미지 + Python 3.11
- 비root 사용자 실행 (보안)
- 모델 캐시 볼륨 마운트 (재시작 시 재다운로드 방지)
- 헬스체크 + 로그 로테이션 + 자동 재시작

```bash
# 빌드 및 실행
docker compose up -d

# GPU 상태 확인
docker compose exec api nvidia-smi
```

## 프로젝트 구조

```
GameArt-AI-Pipeline/
├── train_lora.py           # LoRA 파인튜닝 학습 스크립트
├── api_server.py           # FastAPI 추론 서버 (txt2img/img2img/inpaint/ControlNet)
├── evaluate.py             # FID + CLIP Score 품질 평가
├── batch_generate.py       # 프롬프트 템플릿 + 배치 대량 생성
├── experiment_tracker.py   # TensorBoard 실험 추적 + A/B 비교
├── config.yaml             # 전체 설정 (모델/LoRA/학습/서버/평가/배치/실험)
├── requirements.txt        # Python 의존성
├── Dockerfile              # CUDA GPU 프로덕션 이미지
├── docker-compose.yml      # 컨테이너 오케스트레이션
├── .dockerignore           # 빌드 컨텍스트 제외
├── templates/              # 프롬프트 템플릿
│   ├── character.yaml      #   캐릭터 에셋 (직업/무기/색상/분위기 변수)
│   ├── background.yaml     #   배경 에셋 (장면/시간대/날씨 변수)
│   └── item.yaml           #   아이템 아이콘 (종류/희귀도/속성 변수)
├── tests/                  # pytest 테스트
│   ├── conftest.py         #   공통 fixture (mock 모델/파이프라인)
│   ├── test_train.py       #   학습 모듈 테스트 (config 검증, 데이터셋, dry-run)
│   └── test_api.py         #   API 서버 테스트 (엔드포인트, 스키마, 에러 응답)
└── data/                   # 학습/평가 데이터 (gitignore)
    ├── images/             #   학습 이미지
    └── captions/           #   캡션 텍스트 (.txt)
```

## 기술 스택

| 구분 | 기술 | 용도 |
|------|------|------|
| **모델** | Stable Diffusion v1.5/SDXL, LoRA (peft) | 이미지 생성 + 경량 파인튜닝 |
| **학습** | diffusers, transformers, PyTorch | 학습 루프, 모델 로딩 |
| **서빙** | FastAPI, uvicorn, Pydantic v2 | REST API 추론 서버 |
| **조건부 생성** | ControlNet (canny, depth) | 구도/포즈 제어 이미지 생성 |
| **평가** | clean-fid, open_clip (ViT-B-32) | FID Score, CLIP Score |
| **배치** | asyncio, aiohttp | 비동기 병렬 대량 생성 |
| **실험관리** | TensorBoard, HTML 리포트 | 학습 로깅, A/B 비교 |
| **배포** | Docker, NVIDIA CUDA 12.2 | GPU 컨테이너 프로덕션 배포 |
| **테스트** | pytest, unittest.mock | 단위 테스트, mock 기반 검증 |

## 설치 및 실행

### 로컬 환경

```bash
# 1. 의존성 설치
pip install -r requirements.txt

# 2. 데이터 준비 (이미지 + 캡션 쌍)
mkdir -p data/images data/captions
# data/images/001.png, data/captions/001.txt ...

# 3. LoRA 학습
python train_lora.py --config config.yaml --dry-run  # 파이프라인 검증
python train_lora.py --config config.yaml             # 본 학습

# 4. API 서버 실행
python api_server.py --config config.yaml

# 5. 배치 생성
python batch_generate.py --template templates/character.yaml --count 50

# 6. 품질 평가
python evaluate.py --config config.yaml

# 7. 테스트
pytest tests/ -v
```

### Docker 환경

```bash
docker compose up -d
curl http://localhost:8000/health
```

## 설계 포인트

### End-to-End 파이프라인 설계
학습 → 서빙 → 배치 생성 → 평가 → 실험 비교까지 이미지 생성 AI 프로덕트의 전체 생애주기를 단일 프로젝트로 커버합니다. 각 모듈은 `config.yaml`을 공유하되 독립 실행 가능하여, 실무에서 필요한 모듈만 선택적으로 활용할 수 있습니다.

### 프로덕션 수준의 품질 관리
- FID Score로 생성 이미지의 분포 품질을, CLIP Score로 프롬프트 정합성을 정량 평가
- 실험 추적으로 LoRA 버전 간 A/B 비교 → 모델 개선 의사결정 지원
- pytest 테스트 + Docker 배포로 CI/CD 파이프라인 통합 가능

### 게임 도메인 특화
- 캐릭터/배경/아이템 카테고리별 프롬프트 템플릿으로 게임 에셋 양산 시나리오에 최적화
- ControlNet으로 캐릭터 포즈, 배경 구도 등 게임 아트 디렉터의 의도를 반영한 조건부 생성
- LoRA 핫스왑으로 스타일(pixel art, anime, realistic 등) 실시간 전환

### 확장성
- LoRA 핫스왑 API로 런타임 모델 교체 (A/B 테스트, 스타일 전환)
- asyncio 배치 생성으로 대규모 에셋 파이프라인 처리
- Docker + GPU 할당으로 수평 확장 가능한 서빙 구조
