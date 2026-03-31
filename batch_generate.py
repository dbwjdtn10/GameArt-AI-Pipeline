"""
게임 아트 에셋 배치 생성 CLI 도구
- YAML/JSON 템플릿 기반 프롬프트 변수 치환
- 비동기 병렬 API 호출 (asyncio + aiohttp)
- 이미지 + 메타데이터 저장
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import logging
import os
import random
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Coroutine

try:
    import aiohttp
except ImportError:
    print("오류: aiohttp가 필요합니다. 'pip install aiohttp'로 설치하세요.")
    sys.exit(1)

try:
    import yaml
except ImportError:
    print("오류: pyyaml이 필요합니다. 'pip install pyyaml'로 설치하세요.")
    sys.exit(1)

try:
    from tqdm import tqdm
    from tqdm.asyncio import tqdm as atqdm
except ImportError:
    print("오류: tqdm이 필요합니다. 'pip install tqdm'로 설치하세요.")
    sys.exit(1)

# ── 로깅 설정 ──────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ── 커스텀 예외 ────────────────────────────────────────────

class AuthenticationError(Exception):
    """API 인증 실패 (401/403) — 재시도 불가, 즉시 중단"""
    pass


class RetryableError(Exception):
    """재시도 가능한 API 오류 (429, 500 등)"""
    pass


# ── 데이터 클래스 ──────────────────────────────────────────

@dataclass
class GenerationConfig:
    """API 및 실행 설정을 담는 데이터 클래스"""
    api_endpoint: str
    api_key: str
    model_name: str
    default_params: dict = field(default_factory=lambda: {
        "width": 1024,
        "height": 1024,
        "steps": 30,
        "cfg_scale": 7.0,
    })
    concurrency: int = 5        # 동시 요청 수
    max_retries: int = 3        # 최대 재시도 횟수
    timeout: int = 30           # 요청 타임아웃(초)


@dataclass
class PromptTemplate:
    """파싱된 템플릿 데이터"""
    name: str
    category: str                   # character | background | item | ui
    prompt_template: str            # 원본 프롬프트 (변수 포함)
    negative_prompt: str = ""
    description: str = ""
    variables: dict = field(default_factory=dict)
    params_override: dict = field(default_factory=dict)


@dataclass
class GenerationTask:
    """개별 생성 작업 단위"""
    index: int                      # 작업 번호 (1, 2, 3, ...)
    template: PromptTemplate
    resolved_prompt: str            # 변수 치환 완료된 프롬프트
    resolved_variables: dict        # 실제 사용된 변수 값
    params: dict                    # 최종 API 파라미터


@dataclass
class GenerationResult:
    """생성 결과"""
    task: GenerationTask
    success: bool
    image_path: str | None = None
    metadata_path: str | None = None
    error: str | None = None
    seed: int | None = None
    elapsed_seconds: float = 0.0


# ── 설정 로더 ──────────────────────────────────────────────

class ConfigLoader:
    """config.yaml에서 model 섹션을 로드"""

    @staticmethod
    def load(config_path: str = "config.yaml") -> GenerationConfig:
        """
        config.yaml의 model 섹션을 읽어 GenerationConfig 반환.
        파일 부재 시 기본값 폴백 + 경고 로그.
        api_key가 없으면 환경변수 IMAGE_API_KEY도 확인.
        """
        path = Path(config_path)
        if not path.exists():
            logger.warning("설정 파일 '%s'을(를) 찾을 수 없습니다. 기본값을 사용합니다.", config_path)
            return ConfigLoader._get_defaults()

        try:
            with open(path, "r", encoding="utf-8") as f:
                raw = yaml.safe_load(f) or {}
        except yaml.YAMLError as e:
            logger.error("config.yaml 파싱 실패: %s", e)
            return ConfigLoader._get_defaults()

        model_section = raw.get("model", {})

        api_key = model_section.get("api_key", "")
        # 환경변수 폴백
        if not api_key:
            api_key = os.environ.get("IMAGE_API_KEY", "")

        if not api_key:
            logger.error(
                "API 키가 설정되지 않았습니다. "
                "config.yaml의 model.api_key 또는 환경변수 IMAGE_API_KEY를 설정하세요."
            )
            sys.exit(1)

        default_params = model_section.get("default_params", {
            "width": 1024, "height": 1024, "steps": 30, "cfg_scale": 7.0,
        })

        return GenerationConfig(
            api_endpoint=model_section.get("api_endpoint", "https://api.example.com/v1/images/generations"),
            api_key=api_key,
            model_name=model_section.get("model_name", "stable-diffusion-xl"),
            default_params=default_params,
        )

    @staticmethod
    def _get_defaults() -> GenerationConfig:
        """config.yaml 없을 때 사용할 기본 설정 (api_key는 환경변수에서 시도)"""
        api_key = os.environ.get("IMAGE_API_KEY", "")
        if not api_key:
            logger.error(
                "API 키가 설정되지 않았습니다. "
                "config.yaml을 생성하거나 환경변수 IMAGE_API_KEY를 설정하세요."
            )
            sys.exit(1)

        return GenerationConfig(
            api_endpoint="https://api.example.com/v1/images/generations",
            api_key=api_key,
            model_name="stable-diffusion-xl",
        )


# ── 템플릿 관리자 ─────────────────────────────────────────

class TemplateManager:
    """YAML/JSON 템플릿 로드 및 변수 치환 담당"""

    # 필수 필드 목록
    REQUIRED_FIELDS = {"name", "category", "prompt_template"}

    def load(self, template_path: str) -> PromptTemplate:
        """
        파일 확장자에 따라 YAML 또는 JSON으로 파싱.
        필수 필드 누락 시 ValueError 발생.
        """
        path = Path(template_path)
        if not path.exists():
            raise FileNotFoundError(f"템플릿 파일을 찾을 수 없습니다: {template_path}")

        with open(path, "r", encoding="utf-8") as f:
            ext = path.suffix.lower()
            try:
                if ext in (".yaml", ".yml"):
                    raw = yaml.safe_load(f) or {}
                elif ext == ".json":
                    raw = json.load(f)
                else:
                    raise ValueError(f"지원하지 않는 템플릿 형식입니다: {ext} (yaml/json만 지원)")
            except yaml.YAMLError as e:
                raise ValueError(f"YAML 파싱 실패 ({template_path}): {e}") from e
            except json.JSONDecodeError as e:
                raise ValueError(f"JSON 파싱 실패 ({template_path}): {e}") from e

        # 필수 필드 검증
        missing = self.REQUIRED_FIELDS - set(raw.keys())
        if missing:
            raise ValueError(
                f"템플릿 '{template_path}'에 필수 필드가 누락되었습니다: {', '.join(sorted(missing))}"
            )

        return PromptTemplate(
            name=raw["name"],
            category=raw["category"],
            prompt_template=raw["prompt_template"].strip(),
            negative_prompt=raw.get("negative_prompt", ""),
            description=raw.get("description", ""),
            variables=raw.get("variables", {}),
            params_override=raw.get("params_override", {}),
        )

    def resolve_prompt(
        self,
        template: PromptTemplate,
        user_variables: dict,
    ) -> tuple[str, dict]:
        """
        변수 치환 수행.
        1) user_variables에 있는 값 우선 적용
        2) 없으면 template.variables의 default 사용
        3) 둘 다 없으면 경고 로그 + 원본 {var} 유지
        반환: (치환된 프롬프트 문자열, 실제 사용된 변수 dict)
        """
        used_variables: dict[str, str] = {}
        prompt_vars = self._extract_variables(template.prompt_template)

        def replacer(match: re.Match) -> str:
            var_name = match.group(1)
            # 1) 사용자 지정 변수 우선
            if var_name in user_variables:
                used_variables[var_name] = str(user_variables[var_name])
                return used_variables[var_name]
            # 2) 템플릿 기본값
            var_def = template.variables.get(var_name, {})
            default_val = var_def.get("default") if isinstance(var_def, dict) else None
            if default_val is not None:
                used_variables[var_name] = str(default_val)
                return used_variables[var_name]
            # 3) 치환 불가 — 원본 유지 + 경고
            logger.warning("변수 '{%s}'에 값이 지정되지 않았습니다. 원본을 유지합니다.", var_name)
            return match.group(0)

        resolved = re.sub(r"\{(\w+)\}", replacer, template.prompt_template)
        return resolved, used_variables

    def validate_template(self, template: PromptTemplate) -> list[str]:
        """
        템플릿 유효성 검증.
        - 필수 필드 존재 여부
        - 프롬프트 내 변수와 variables 정의 일치 여부
        반환: 경고 메시지 리스트 (빈 리스트면 정상)
        """
        warnings: list[str] = []
        prompt_vars = self._extract_variables(template.prompt_template)
        defined_vars = set(template.variables.keys())

        # 프롬프트에 있지만 variables에 정의 안 된 변수
        undefined = prompt_vars - defined_vars
        for v in sorted(undefined):
            warnings.append(f"프롬프트에 '{{{v}}}'가 있지만 variables에 정의되지 않았습니다.")

        # variables에 정의되었지만 프롬프트에서 사용 안 하는 변수
        unused = defined_vars - prompt_vars
        for v in sorted(unused):
            warnings.append(f"변수 '{v}'가 정의되었지만 프롬프트에서 사용되지 않습니다.")

        # 기본값 누락 확인
        for v in sorted(prompt_vars & defined_vars):
            var_def = template.variables.get(v, {})
            if isinstance(var_def, dict) and "default" not in var_def:
                warnings.append(f"변수 '{v}'에 기본값(default)이 설정되지 않았습니다.")

        return warnings

    def _extract_variables(self, prompt_template: str) -> set[str]:
        """정규식으로 {variable_name} 패턴 추출"""
        return set(re.findall(r"\{(\w+)\}", prompt_template))


# ── 결과 저장기 ───────────────────────────────────────────

class ResultSaver:
    """이미지 파일 + 메타데이터 JSON 저장 담당"""

    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)

    def save(
        self,
        task: GenerationTask,
        image_data: bytes,
        api_response: dict,
    ) -> tuple[str, str]:
        """
        1) output_dir/{category}/ 디렉토리 생성
        2) {category}_{index:03d}.png 로 이미지 저장
        3) {category}_{index:03d}.json 으로 메타데이터 저장
        반환: (이미지 경로, 메타데이터 경로)
        """
        category = task.template.category
        category_dir = self.output_dir / category
        category_dir.mkdir(parents=True, exist_ok=True)

        base_name = f"{category}_{task.index:03d}"
        image_path = category_dir / f"{base_name}.png"
        meta_path = category_dir / f"{base_name}.json"

        # 이미지 저장
        with open(image_path, "wb") as f:
            f.write(image_data)

        # 메타데이터 저장
        metadata = self._build_metadata(task, api_response)
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)

        return str(image_path), str(meta_path)

    def _build_metadata(self, task: GenerationTask, api_response: dict) -> dict:
        """메타데이터 dict 구성"""
        return {
            "prompt": task.resolved_prompt,
            "negative_prompt": task.template.negative_prompt,
            "template_name": task.template.name,
            "category": task.template.category,
            "variables": task.resolved_variables,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "model": api_response.get("model", ""),
            "seed": api_response.get("seed"),
            "params": task.params,
            "index": task.index,
        }


# ── 배치 생성 엔진 ────────────────────────────────────────

class BatchGenerator:
    """비동기 배치 이미지 생성 엔진"""

    def __init__(self, config: GenerationConfig, output_dir: str, dry_run: bool = False):
        self.config = config
        self.saver = ResultSaver(output_dir)
        self.dry_run = dry_run
        self.semaphore: asyncio.Semaphore = asyncio.Semaphore(config.concurrency)
        self.results: list[GenerationResult] = []
        # 인증 실패 시 전체 중단 플래그
        self._auth_failed = False

    async def run(self, tasks: list[GenerationTask]) -> list[GenerationResult]:
        """
        전체 배치 실행 진입점.
        tqdm 진행률 표시 + asyncio.gather 병렬 실행.
        """
        if self.dry_run:
            return self._dry_run_tasks(tasks)

        self.results = []
        timeout = aiohttp.ClientTimeout(total=self.config.timeout)

        async with aiohttp.ClientSession(timeout=timeout) as session:
            progress = tqdm(total=len(tasks), desc="이미지 생성", unit="장")
            coroutines = [
                self._generate_single(session, task, progress)
                for task in tasks
            ]
            self.results = await asyncio.gather(*coroutines)
            progress.close()

        return self.results

    def _dry_run_tasks(self, tasks: list[GenerationTask]) -> list[GenerationResult]:
        """dry-run: API 호출 없이 프롬프트만 출력"""
        results = []
        print("\n" + "=" * 60)
        print("🔍 DRY-RUN 모드 — 실제 API 호출 없이 프롬프트를 미리봅니다")
        print("=" * 60)
        for task in tasks:
            print(f"\n--- #{task.index:03d} [{task.template.category}] ---")
            print(f"  프롬프트 : {task.resolved_prompt}")
            if task.template.negative_prompt:
                print(f"  네거티브 : {task.template.negative_prompt}")
            print(f"  변수     : {task.resolved_variables}")
            print(f"  파라미터 : {task.params}")
            results.append(GenerationResult(
                task=task,
                success=True,
                elapsed_seconds=0.0,
            ))
        print("\n" + "=" * 60)
        return results

    async def _generate_single(
        self,
        session: aiohttp.ClientSession,
        task: GenerationTask,
        progress_bar: tqdm,
    ) -> GenerationResult:
        """단일 이미지 생성 (semaphore 내부에서 실행). 지수 백오프 재시도 포함."""
        # 인증 실패 감지 시 즉시 스킵
        if self._auth_failed:
            return GenerationResult(
                task=task, success=False,
                error="인증 실패로 인해 배치가 중단되었습니다.",
            )

        start = time.monotonic()
        async with self.semaphore:
            try:
                image_data, api_response = await self._retry_with_backoff(
                    lambda: self._call_api(session, task),
                    max_retries=self.config.max_retries,
                )
                # 즉시 저장 — 메모리 절약
                image_path, meta_path = self.saver.save(task, image_data, api_response)
                elapsed = time.monotonic() - start
                progress_bar.update(1)
                return GenerationResult(
                    task=task,
                    success=True,
                    image_path=image_path,
                    metadata_path=meta_path,
                    seed=api_response.get("seed"),
                    elapsed_seconds=round(elapsed, 2),
                )
            except AuthenticationError as e:
                # 인증 실패 → 전체 중단 플래그 설정
                self._auth_failed = True
                elapsed = time.monotonic() - start
                progress_bar.update(1)
                logger.error("인증 실패 — 전체 배치를 중단합니다: %s", e)
                return GenerationResult(
                    task=task, success=False,
                    error=str(e), elapsed_seconds=round(elapsed, 2),
                )
            except Exception as e:
                elapsed = time.monotonic() - start
                progress_bar.update(1)
                logger.error("작업 #%03d 실패: %s", task.index, e)
                return GenerationResult(
                    task=task, success=False,
                    error=str(e), elapsed_seconds=round(elapsed, 2),
                )

    async def _call_api(
        self,
        session: aiohttp.ClientSession,
        task: GenerationTask,
    ) -> tuple[bytes, dict]:
        """
        실제 API 호출.
        POST 요청 → 이미지 바이트 + 응답 메타데이터 반환.
        """
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }

        payload = {
            "model": self.config.model_name,
            "prompt": task.resolved_prompt,
            "negative_prompt": task.template.negative_prompt,
            **task.params,
        }

        async with session.post(
            self.config.api_endpoint,
            headers=headers,
            json=payload,
        ) as resp:
            status = resp.status

            # 인증 실패 — 재시도 불가
            if status in (401, 403):
                body = await resp.text()
                raise AuthenticationError(
                    f"HTTP {status}: API 키를 확인하세요. 응답: {body[:200]}"
                )

            # 재시도 가능한 서버 오류
            if status == 429:
                raise RetryableError(f"HTTP 429: 요청 속도 제한 초과 (Rate Limit)")
            if status >= 500:
                raise RetryableError(f"HTTP {status}: 서버 오류")

            # 기타 오류
            if status != 200:
                body = await resp.text()
                raise RuntimeError(f"HTTP {status}: {body[:300]}")

            # 성공 응답 파싱
            content_type = resp.headers.get("Content-Type", "")

            if "application/json" in content_type:
                # JSON 응답 (base64 이미지 포함 가정)
                data = await resp.json()
                image_b64 = (
                    data.get("image")
                    or data.get("data", [{}])[0].get("b64_json", "")
                )
                image_data = base64.b64decode(image_b64) if image_b64 else b""
                api_meta = {
                    "model": data.get("model", self.config.model_name),
                    "seed": data.get("seed"),
                }
            elif "image/" in content_type:
                # 직접 이미지 바이너리 응답
                image_data = await resp.read()
                api_meta = {"model": self.config.model_name, "seed": None}
            else:
                image_data = await resp.read()
                api_meta = {"model": self.config.model_name, "seed": None}

            if not image_data:
                raise RuntimeError("API 응답에서 이미지 데이터를 추출할 수 없습니다.")

            return image_data, api_meta

    async def _retry_with_backoff(
        self,
        coro_factory: Callable[[], Coroutine],
        max_retries: int,
    ) -> Any:
        """
        지수 백오프 재시도 래퍼.
        대기 시간: 2^attempt * (1 + random jitter) 초.
        max_retries 초과 시 마지막 예외 raise.
        """
        last_exception: Exception | None = None
        for attempt in range(max_retries + 1):
            try:
                return await coro_factory()
            except AuthenticationError:
                # 인증 실패는 재시도하지 않음
                raise
            except (RetryableError, aiohttp.ClientError, asyncio.TimeoutError) as e:
                last_exception = e
                if attempt < max_retries:
                    wait = (2 ** attempt) * (1 + random.random() * 0.5)
                    logger.warning(
                        "재시도 %d/%d (%.1f초 대기): %s",
                        attempt + 1, max_retries, wait, e,
                    )
                    await asyncio.sleep(wait)
                else:
                    break

        raise last_exception  # type: ignore[misc]


# ── 리포트 생성기 ─────────────────────────────────────────

class ReportPrinter:
    """배치 완료 후 요약 리포트 출력"""

    @staticmethod
    def print_summary(results: list[GenerationResult], total_elapsed: float) -> None:
        """성공/실패/소요시간 요약 출력"""
        total = len(results)
        successes = [r for r in results if r.success]
        failures = [r for r in results if not r.success]

        # 소요 시간 포맷
        minutes = int(total_elapsed) // 60
        seconds = int(total_elapsed) % 60
        if minutes > 0:
            time_str = f"{minutes}분 {seconds}초"
        else:
            time_str = f"{seconds}초"

        # 카테고리별 성공 집계
        category_counts: dict[str, int] = {}
        for r in successes:
            cat = r.task.template.category
            category_counts[cat] = category_counts.get(cat, 0) + 1
        category_str = " ".join(f"{cat}({cnt})" for cat, cnt in sorted(category_counts.items()))

        print()
        print("=" * 50)
        print("  배치 생성 완료 요약")
        print("-" * 50)
        print(f"  총 요청: {total} | 성공: {len(successes)} | 실패: {len(failures)}")
        print(f"  소요 시간: {time_str}")
        if category_str:
            print(f"  카테고리별: {category_str}")
        if failures:
            print("  실패 목록:")
            for r in failures:
                print(f"    - #{r.task.index:03d}: {r.error}")
        print("=" * 50)
        print()


# ── CLI 파서 ──────────────────────────────────────────────

def build_cli_parser() -> argparse.ArgumentParser:
    """argparse 파서 구성"""
    parser = argparse.ArgumentParser(
        description="게임 아트 에셋 배치 생성 CLI 도구",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "사용 예시:\n"
            '  python batch_generate.py --template templates/character.yaml --count 10\n'
            '  python batch_generate.py --template templates/item.json --count 5 '
            '--variables \'{"style":"anime","color":"red"}\'\n'
            '  python batch_generate.py --template templates/character.yaml --count 3 --dry-run\n'
        ),
    )

    # 필수 인자
    parser.add_argument(
        "--template", required=True,
        help="템플릿 파일 경로 (.yaml 또는 .json)",
    )
    parser.add_argument(
        "--count", type=int, required=True,
        help="생성할 이미지 수",
    )

    # 선택 인자
    parser.add_argument(
        "--output-dir", default="./output",
        help="출력 디렉토리 (기본: ./output)",
    )
    parser.add_argument(
        "--variables", default=None,
        help='변수 오버라이드. JSON 문자열 또는 key=value 쌍 '
             '(예: \'{"style":"anime"}\' 또는 style=anime,color=red)',
    )
    parser.add_argument(
        "--config", default="config.yaml",
        help="config.yaml 경로 (기본: ./config.yaml)",
    )
    parser.add_argument(
        "--concurrency", type=int, default=None,
        help="동시 요청 수 (기본: 5)",
    )
    parser.add_argument(
        "--retry", type=int, default=None,
        help="최대 재시도 횟수 (기본: 3)",
    )
    parser.add_argument(
        "--seed", type=int, default=None,
        help="시드값 (재현용)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="실제 API 호출 없이 프롬프트만 미리보기",
    )

    return parser


def parse_variables(raw: str | None) -> dict:
    """
    --variables 인자를 dict로 변환.
    JSON 문자열이면 json.loads, 아니면 key=value 파싱.
    """
    if not raw:
        return {}

    raw = raw.strip()

    # JSON 시도
    if raw.startswith("{"):
        try:
            return json.loads(raw)
        except json.JSONDecodeError as e:
            logger.error("변수 JSON 파싱 실패: %s", e)
            sys.exit(1)

    # key=value 파싱 (콤마 또는 공백 구분)
    result: dict[str, str] = {}
    # 콤마로 먼저 분리, 그 다음 공백으로 분리
    tokens = re.split(r"[,\s]+", raw)
    for token in tokens:
        token = token.strip()
        if not token:
            continue
        if "=" not in token:
            logger.error("변수 형식 오류: '%s' (key=value 형식이어야 합니다)", token)
            sys.exit(1)
        key, _, value = token.partition("=")
        result[key.strip()] = value.strip()

    return result


# ── 메인 오케스트레이터 ───────────────────────────────────

async def async_main(args: argparse.Namespace) -> None:
    """전체 파이프라인 오케스트레이션"""

    # 1. 설정 로드
    config = ConfigLoader.load(args.config)

    # CLI에서 동시성/재시도 오버라이드
    if args.concurrency is not None:
        config.concurrency = args.concurrency
    if args.retry is not None:
        config.max_retries = args.retry

    # 2. 템플릿 로드
    tm = TemplateManager()
    try:
        template = tm.load(args.template)
    except (FileNotFoundError, ValueError) as e:
        logger.error("%s", e)
        sys.exit(1)

    logger.info("템플릿 로드 완료: '%s' (카테고리: %s)", template.name, template.category)

    # 3. 템플릿 유효성 검증
    warnings = tm.validate_template(template)
    for w in warnings:
        logger.warning("템플릿 검증: %s", w)

    # 4. 변수 파싱
    user_variables = parse_variables(args.variables)

    # 5. GenerationTask 리스트 생성
    tasks: list[GenerationTask] = []
    for i in range(1, args.count + 1):
        resolved_prompt, resolved_vars = tm.resolve_prompt(template, user_variables)

        # 최종 파라미터: 기본값 ← 템플릿 오버라이드 ← seed
        params = {**config.default_params, **template.params_override}
        if args.seed is not None:
            params["seed"] = args.seed + i - 1  # 시드를 인덱스마다 다르게

        tasks.append(GenerationTask(
            index=i,
            template=template,
            resolved_prompt=resolved_prompt,
            resolved_variables=resolved_vars,
            params=params,
        ))

    logger.info("총 %d개의 생성 작업을 준비했습니다. (동시성: %d)", len(tasks), config.concurrency)

    # 6. 배치 실행
    generator = BatchGenerator(config, args.output_dir, dry_run=args.dry_run)
    start_time = time.monotonic()

    try:
        results = await generator.run(tasks)
    except KeyboardInterrupt:
        logger.warning("사용자에 의해 중단되었습니다. 현재까지의 결과를 요약합니다.")
        results = generator.results

    total_elapsed = time.monotonic() - start_time

    # 7. 요약 리포트
    ReportPrinter.print_summary(results, total_elapsed)


def main() -> None:
    """CLI 진입점"""
    parser = build_cli_parser()
    args = parser.parse_args()

    # count 유효성 검사
    if args.count <= 0:
        logger.error("--count는 1 이상이어야 합니다.")
        sys.exit(1)

    try:
        asyncio.run(async_main(args))
    except KeyboardInterrupt:
        print("\n중단되었습니다.")
        sys.exit(130)


if __name__ == "__main__":
    main()
