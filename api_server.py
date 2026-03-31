"""
api_server.py
FastAPI 기반 Stable Diffusion 추론 서버
- txt2img, img2img, inpaint, ControlNet(canny/depth), LoRA 핫스왑 지원
- 단일 파일 구성, Pydantic v2 스키마, 한국어 주석
"""

import base64
import io
import logging
import threading
from contextlib import asynccontextmanager
from enum import Enum
from typing import Optional

import torch
from PIL import Image
from diffusers import (
    StableDiffusionPipeline,
    StableDiffusionImg2ImgPipeline,
    StableDiffusionInpaintPipeline,
    StableDiffusionControlNetPipeline,
    ControlNetModel,
)
from controlnet_aux import CannyDetector, MidasDetector
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator
import uvicorn

# ──────────────────────────────────────────────
# 로깅 설정
# ──────────────────────────────────────────────
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("api_server_v2")

# ──────────────────────────────────────────────
# 상수
# ──────────────────────────────────────────────
DEFAULT_MODEL_ID = "runwayml/stable-diffusion-v1-5"
CONTROLNET_MODELS: dict[str, str] = {
    "canny": "lllyasviel/sd-controlnet-canny",
    "depth": "lllyasviel/sd-controlnet-depth",
}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

# base64 이미지 최대 크기 제한 (약 20MB — 4096x4096 PNG 기준 충분)
MAX_BASE64_LENGTH = 20 * 1024 * 1024


# ──────────────────────────────────────────────
# 전역 모델 관리 클래스
# ──────────────────────────────────────────────
class ModelManager:
    """파이프라인, LoRA, ControlNet 전처리기를 전역으로 관리한다."""

    def __init__(self) -> None:
        self.model_id: str = DEFAULT_MODEL_ID
        # 각 파이프라인은 최초 요청 시 lazy 로딩
        self.pipe_txt2img: Optional[StableDiffusionPipeline] = None
        self.pipe_img2img: Optional[StableDiffusionImg2ImgPipeline] = None
        self.pipe_inpaint: Optional[StableDiffusionInpaintPipeline] = None
        self.pipe_controlnet: dict[str, StableDiffusionControlNetPipeline] = {}
        # 현재 로딩된 LoRA 목록 (경로 문자열)
        self.loaded_loras: list[str] = []
        # ControlNet 전처리기 캐시 (반복 초기화 방지)
        self._preprocessors: dict[str, object] = {}
        # [피드백 #3] 경쟁 조건 방지를 위한 락
        self._lock = threading.Lock()

    # ---- LoRA 자동 적용 헬퍼 ----

    def _apply_loaded_loras(self, pipe) -> None:
        """이미 로드된 LoRA를 새로 초기화된 파이프라인에 적용한다.
        [피드백 #2] lazy init 후에도 기존 LoRA가 누락되지 않도록 보장.
        """
        for lora_path in self.loaded_loras:
            pipe.load_lora_weights(lora_path)
            logger.info("기존 LoRA 자동 적용: %s", lora_path)

    # ---- 파이프라인 초기화 헬퍼 ----

    def get_txt2img(self) -> StableDiffusionPipeline:
        """txt2img 파이프라인을 반환한다. 미로딩 시 자동 초기화."""
        if self.pipe_txt2img is None:
            with self._lock:
                if self.pipe_txt2img is None:
                    logger.info("txt2img 파이프라인 로딩 중: %s", self.model_id)
                    self.pipe_txt2img = StableDiffusionPipeline.from_pretrained(
                        self.model_id, torch_dtype=DTYPE
                    ).to(DEVICE)
                    self._apply_loaded_loras(self.pipe_txt2img)
        return self.pipe_txt2img

    def get_img2img(self) -> StableDiffusionImg2ImgPipeline:
        """img2img 파이프라인을 반환한다. 미로딩 시 자동 초기화.
        [피드백 #3] Double-checked locking으로 동시 요청 시 중복 로딩 방지.
        """
        if self.pipe_img2img is None:
            with self._lock:
                if self.pipe_img2img is None:
                    logger.info("img2img 파이프라인 로딩 중: %s", self.model_id)
                    self.pipe_img2img = StableDiffusionImg2ImgPipeline.from_pretrained(
                        self.model_id, torch_dtype=DTYPE
                    ).to(DEVICE)
                    # [피드백 #2] 초기화 직후 기존 LoRA 자동 적용
                    self._apply_loaded_loras(self.pipe_img2img)
        return self.pipe_img2img

    def get_inpaint(self) -> StableDiffusionInpaintPipeline:
        """inpaint 파이프라인을 반환한다. 미로딩 시 자동 초기화."""
        if self.pipe_inpaint is None:
            with self._lock:
                if self.pipe_inpaint is None:
                    logger.info("inpaint 파이프라인 로딩 중: %s", self.model_id)
                    self.pipe_inpaint = StableDiffusionInpaintPipeline.from_pretrained(
                        self.model_id, torch_dtype=DTYPE
                    ).to(DEVICE)
                    self._apply_loaded_loras(self.pipe_inpaint)
        return self.pipe_inpaint

    def get_controlnet(self, control_type: str) -> StableDiffusionControlNetPipeline:
        """ControlNet 파이프라인을 반환한다. control_type별로 캐싱."""
        if control_type not in CONTROLNET_MODELS:
            raise ValueError(f"지원하지 않는 ControlNet 타입: {control_type}")
        if control_type not in self.pipe_controlnet:
            with self._lock:
                if control_type not in self.pipe_controlnet:
                    logger.info("ControlNet(%s) 파이프라인 로딩 중", control_type)
                    controlnet = ControlNetModel.from_pretrained(
                        CONTROLNET_MODELS[control_type], torch_dtype=DTYPE
                    ).to(DEVICE)
                    pipe = StableDiffusionControlNetPipeline.from_pretrained(
                        self.model_id,
                        controlnet=controlnet,
                        torch_dtype=DTYPE,
                    ).to(DEVICE)
                    self._apply_loaded_loras(pipe)
                    self.pipe_controlnet[control_type] = pipe
        return self.pipe_controlnet[control_type]

    def get_preprocessor(self, control_type: str):
        """ControlNet 전처리기를 반환한다. 최초 호출 시 생성 후 캐싱."""
        if control_type not in self._preprocessors:
            with self._lock:
                if control_type not in self._preprocessors:
                    if control_type == "canny":
                        self._preprocessors[control_type] = CannyDetector()
                    elif control_type == "depth":
                        self._preprocessors[control_type] = MidasDetector.from_pretrained(
                            "lllyasviel/Annotators"
                        )
                    else:
                        raise ValueError(f"지원하지 않는 전처리 타입: {control_type}")
                    logger.info("전처리기 초기화 완료: %s", control_type)
        return self._preprocessors[control_type]

    def all_pipelines(self):
        """현재 로딩된 모든 파이프라인을 순회한다."""
        if self.pipe_txt2img is not None:
            yield self.pipe_txt2img
        if self.pipe_img2img is not None:
            yield self.pipe_img2img
        if self.pipe_inpaint is not None:
            yield self.pipe_inpaint
        yield from self.pipe_controlnet.values()

    def loaded_pipeline_names(self) -> list[str]:
        """초기화된 파이프라인 이름 목록을 반환한다."""
        names: list[str] = []
        if self.pipe_txt2img is not None:
            names.append("txt2img")
        if self.pipe_img2img is not None:
            names.append("img2img")
        if self.pipe_inpaint is not None:
            names.append("inpaint")
        for ct in self.pipe_controlnet:
            names.append(f"controlnet_{ct}")
        return names

    # ---- LoRA 관리 ----

    def load_lora(self, lora_path: str, weight_name: Optional[str] = None) -> None:
        """모든 활성 파이프라인에 LoRA를 로드한다."""
        kwargs: dict = {"weight_name": weight_name} if weight_name else {}
        for pipe in self.all_pipelines():
            pipe.load_lora_weights(lora_path, **kwargs)
        if lora_path not in self.loaded_loras:
            self.loaded_loras.append(lora_path)
        logger.info("LoRA 로드 완료: %s", lora_path)

    def unload_all_loras(self) -> None:
        """모든 활성 파이프라인에서 LoRA를 언로드한다."""
        for pipe in self.all_pipelines():
            pipe.unload_lora_weights()
        self.loaded_loras.clear()
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
        logger.info("모든 LoRA 언로드 완료")


# 전역 매니저 인스턴스
manager = ModelManager()


# ──────────────────────────────────────────────
# 유틸리티: base64 ↔ PIL 이미지 변환
# ──────────────────────────────────────────────
def decode_base64_image(data: str, mode: str = "RGB") -> Image.Image:
    """base64 문자열을 PIL Image로 디코딩한다.

    Args:
        data: base64 인코딩된 이미지 문자열
        mode: 변환할 이미지 모드 ("RGB", "L" 등)
    """
    # [개선 제안] 페이로드 크기 제한으로 OOM 방지
    if len(data) > MAX_BASE64_LENGTH:
        raise HTTPException(
            status_code=413,
            detail=f"이미지 크기 초과: 최대 {MAX_BASE64_LENGTH // (1024 * 1024)}MB 허용",
        )
    try:
        image_bytes = base64.b64decode(data)
        return Image.open(io.BytesIO(image_bytes)).convert(mode)
    except Exception as exc:
        raise HTTPException(
            status_code=400, detail=f"이미지 디코딩 실패: {exc}"
        ) from exc


def encode_image_to_base64(image: Image.Image, fmt: str = "PNG") -> str:
    """PIL Image를 base64 문자열로 인코딩한다."""
    buf = io.BytesIO()
    image.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def make_seed(seed: Optional[int]) -> int:
    """시드가 None이면 랜덤 시드를 생성한다."""
    if seed is not None:
        return seed
    return torch.randint(0, 2**32, (1,)).item()


def make_generator(seed: int) -> torch.Generator:
    """주어진 시드로 torch Generator를 생성한다."""
    return torch.Generator(device=DEVICE).manual_seed(seed)


# ──────────────────────────────────────────────
# Pydantic v2 스키마 정의
# ──────────────────────────────────────────────

# -- 공통 파라미터 --
class CommonParams(BaseModel):
    """여러 엔드포인트에서 공유하는 생성 파라미터."""
    model_config = ConfigDict(strict=True)

    prompt: str = Field(..., description="생성 프롬프트")
    negative_prompt: str = Field(default="", description="네거티브 프롬프트")
    # [개선 제안] 8의 배수 제약 추가 — SD는 8의 배수가 아닌 해상도에서 오류 발생 가능
    width: int = Field(default=512, ge=64, le=2048, multiple_of=8, description="출력 너비 (8의 배수)")
    height: int = Field(default=512, ge=64, le=2048, multiple_of=8, description="출력 높이 (8의 배수)")
    steps: int = Field(default=30, ge=1, le=150, description="샘플링 스텝 수")
    cfg_scale: float = Field(default=7.5, ge=1.0, le=30.0, description="CFG 스케일")
    seed: Optional[int] = Field(default=None, description="랜덤 시드 (None이면 무작위)")


# -- GET /models 응답 --
class ModelsResponse(BaseModel):
    """현재 로딩 상태 응답."""
    model_config = ConfigDict(strict=True)

    base_model: str = Field(description="베이스 모델 ID")
    loaded_loras: list[str] = Field(description="활성 LoRA 목록")
    loaded_pipelines: list[str] = Field(description="초기화된 파이프라인 종류")


# -- POST /lora/load --
class LoraLoadRequest(BaseModel):
    """LoRA 로드 요청."""
    model_config = ConfigDict(strict=True)

    lora_path: str = Field(..., description="LoRA 가중치 경로 또는 HuggingFace ID")
    weight_name: Optional[str] = Field(
        default=None, description="특정 가중치 파일명 (safetensors/bin)"
    )
    unload_existing: bool = Field(
        default=True, description="기존 LoRA를 먼저 언로드할지 여부"
    )


class LoraLoadResponse(BaseModel):
    """LoRA 로드 결과 응답."""
    model_config = ConfigDict(strict=True)

    status: str
    loaded_loras: list[str]


# -- POST /img2img --
class Img2ImgRequest(CommonParams):
    """img2img 요청 스키마."""
    image: str = Field(..., max_length=MAX_BASE64_LENGTH, description="입력 이미지 (base64)")
    strength: float = Field(default=0.75, ge=0.0, le=1.0, description="변환 강도")


# -- 이미지 생성 공통 응답 --
class ImageResponse(BaseModel):
    """이미지 생성 공통 응답."""
    model_config = ConfigDict(strict=True)

    image: str = Field(description="생성 이미지 (base64)")
    seed: int = Field(description="사용된 시드")


# -- POST /inpaint --
class InpaintRequest(CommonParams):
    """인페인트 요청 스키마."""
    image: str = Field(..., max_length=MAX_BASE64_LENGTH, description="원본 이미지 (base64)")
    mask_image: str = Field(
        ..., max_length=MAX_BASE64_LENGTH, description="마스크 이미지 (base64, 흰색=재생성 영역)"
    )
    strength: float = Field(default=0.75, ge=0.0, le=1.0, description="변환 강도")


# -- POST /controlnet --
class ControlType(str, Enum):
    """지원하는 ControlNet 전처리 모드."""
    CANNY = "canny"
    DEPTH = "depth"


class ControlNetRequest(CommonParams):
    """ControlNet 요청 스키마."""
    image: str = Field(..., max_length=MAX_BASE64_LENGTH, description="컨트롤 이미지 (base64)")
    control_type: ControlType = Field(
        ..., description="ControlNet 모드 (canny 또는 depth)"
    )
    controlnet_conditioning_scale: float = Field(
        default=1.0, ge=0.0, le=2.0, description="ControlNet 조건 강도"
    )


# ──────────────────────────────────────────────
# FastAPI 앱 생성 및 라이프사이클
# ──────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """앱 시작/종료 시 실행되는 라이프사이클 훅."""
    logger.info("서버 시작 — 모델 ID: %s, 디바이스: %s", manager.model_id, DEVICE)
    yield
    # 종료 시 GPU 메모리 정리
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    logger.info("서버 종료 — GPU 캐시 정리 완료")


app = FastAPI(
    title="Stable Diffusion API Server v2",
    description="img2img, inpaint, ControlNet, LoRA 핫스왑을 지원하는 추론 서버",
    version="2.0.0",
    lifespan=lifespan,
)


# ──────────────────────────────────────────────
# 엔드포인트 구현
# [피드백 #1] 추론 엔드포인트는 동기 def로 선언하여
# FastAPI가 자동으로 threadpool에서 실행하도록 함.
# async def + 동기 블로킹 호출은 이벤트 루프를 차단하므로 제거.
# ──────────────────────────────────────────────

class HealthResponse(BaseModel):
    """헬스체크 응답."""
    model_config = ConfigDict(strict=True)
    status: str
    device: str
    lora_loaded: bool


class Txt2ImgRequest(CommonParams):
    """txt2img 요청 스키마 — 프롬프트만으로 이미지를 생성한다."""
    pass


@app.get("/health", response_model=HealthResponse, summary="헬스체크")
async def health_check():
    """서버 상태, 디바이스, LoRA 로딩 여부를 반환한다."""
    return HealthResponse(
        status="ok",
        device=DEVICE,
        lora_loaded=len(manager.loaded_loras) > 0,
    )


@app.post("/txt2img", response_model=ImageResponse, summary="텍스트-to-이미지 생성")
def txt2img(req: Txt2ImgRequest):
    """프롬프트 기반 이미지 생성."""
    pipe = manager.get_txt2img()
    seed = make_seed(req.seed)
    generator = make_generator(seed)

    result = pipe(
        prompt=req.prompt,
        negative_prompt=req.negative_prompt,
        width=req.width,
        height=req.height,
        num_inference_steps=req.steps,
        guidance_scale=req.cfg_scale,
        generator=generator,
    )
    output_image: Image.Image = result.images[0]
    return ImageResponse(image=encode_image_to_base64(output_image), seed=seed)


@app.get("/models", response_model=ModelsResponse, summary="로딩된 모델 조회")
async def get_models():
    """현재 로딩된 베이스 모델, LoRA, 파이프라인 목록을 반환한다.
    (비블로킹 조회이므로 async 유지)
    """
    return ModelsResponse(
        base_model=manager.model_id,
        loaded_loras=list(manager.loaded_loras),
        loaded_pipelines=manager.loaded_pipeline_names(),
    )


@app.post("/lora/load", response_model=LoraLoadResponse, summary="LoRA 핫스왑")
def lora_load(req: LoraLoadRequest):
    """런타임에 LoRA 가중치를 교체한다.
    순서: 기존 LoRA 언로드 → 새 LoRA 로드 → GPU 캐시 정리
    """
    try:
        if req.unload_existing and manager.loaded_loras:
            manager.unload_all_loras()
        manager.load_lora(req.lora_path, req.weight_name)
        return LoraLoadResponse(status="ok", loaded_loras=list(manager.loaded_loras))
    except Exception as exc:
        logger.error("LoRA 로드 실패: %s", exc)
        raise HTTPException(status_code=500, detail=f"LoRA 로드 실패: {exc}") from exc


@app.post("/img2img", response_model=ImageResponse, summary="이미지-to-이미지 생성")
def img2img(req: Img2ImgRequest):
    """입력 이미지와 프롬프트를 기반으로 변환 이미지를 생성한다.
    [피드백 #1] 동기 def — FastAPI가 threadpool에서 실행하여 이벤트 루프 차단 방지.
    """
    input_image = decode_base64_image(req.image).resize((req.width, req.height))
    pipe = manager.get_img2img()

    seed = make_seed(req.seed)
    generator = make_generator(seed)

    result = pipe(
        prompt=req.prompt,
        negative_prompt=req.negative_prompt,
        image=input_image,
        strength=req.strength,
        num_inference_steps=req.steps,
        guidance_scale=req.cfg_scale,
        generator=generator,
    )
    output_image: Image.Image = result.images[0]
    return ImageResponse(image=encode_image_to_base64(output_image), seed=seed)


@app.post("/inpaint", response_model=ImageResponse, summary="인페인팅 생성")
def inpaint(req: InpaintRequest):
    """원본 이미지의 마스크 영역만 재생성한다."""
    input_image = decode_base64_image(req.image).resize((req.width, req.height))
    # 마스크는 그레이스케일("L") 모드로 변환하여 정확한 영역 지정 보장
    mask = decode_base64_image(req.mask_image, mode="L").resize((req.width, req.height))
    pipe = manager.get_inpaint()

    seed = make_seed(req.seed)
    generator = make_generator(seed)

    result = pipe(
        prompt=req.prompt,
        negative_prompt=req.negative_prompt,
        image=input_image,
        mask_image=mask,
        height=req.height,
        width=req.width,
        strength=req.strength,
        num_inference_steps=req.steps,
        guidance_scale=req.cfg_scale,
        generator=generator,
    )
    output_image: Image.Image = result.images[0]
    return ImageResponse(image=encode_image_to_base64(output_image), seed=seed)


@app.post("/controlnet", response_model=ImageResponse, summary="ControlNet 조건부 생성")
def controlnet(req: ControlNetRequest):
    """ControlNet 조건 이미지를 기반으로 이미지를 생성한다."""
    control_image = decode_base64_image(req.image).resize((req.width, req.height))

    # 캐싱된 전처리기를 사용하여 조건 이미지 생성
    processor = manager.get_preprocessor(req.control_type.value)
    processed = processor(control_image)

    pipe = manager.get_controlnet(req.control_type.value)

    seed = make_seed(req.seed)
    generator = make_generator(seed)

    result = pipe(
        prompt=req.prompt,
        negative_prompt=req.negative_prompt,
        image=processed,
        height=req.height,
        width=req.width,
        num_inference_steps=req.steps,
        guidance_scale=req.cfg_scale,
        controlnet_conditioning_scale=req.controlnet_conditioning_scale,
        generator=generator,
    )
    output_image: Image.Image = result.images[0]
    return ImageResponse(image=encode_image_to_base64(output_image), seed=seed)


# ──────────────────────────────────────────────
# 엔트리포인트
# ──────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run(
        "api_server:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info",
    )
