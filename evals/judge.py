"""本地 DeepEval 自定义裁判模型封装（复用 .env OpenAI 兼容端点，无需 Confident AI 云账号）。"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Type

os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
os.environ.setdefault("CONFIDENT_TRACE_FLUSH", "0")

from deepeval.models import DeepEvalBaseLLM
from dotenv import find_dotenv, load_dotenv
from openai import AsyncOpenAI, OpenAI
from pydantic import BaseModel

load_dotenv(find_dotenv())

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)


def extract_json_payload(raw_text: str) -> str:
    """从模型输出中稳健提取 JSON 对象/数组文本（兼容 markdown 代码块包裹）。"""
    text = (raw_text or "").strip()
    fence_match = _JSON_FENCE_RE.search(text)
    if fence_match:
        text = fence_match.group(1).strip()
    if text.startswith("{") or text.startswith("["):
        return text
    first_obj = text.find("{")
    last_obj = text.rfind("}")
    if first_obj != -1 and last_obj > first_obj:
        return text[first_obj : last_obj + 1]
    return text


def resolve_judge_config() -> tuple[str, str, str]:
    """解析独立裁判模型配置：优先 EVAL_JUDGE_*，缺省复用主模型配置。"""
    model_name = (
        os.getenv("EVAL_JUDGE_MODEL")
        or os.getenv("LLM_MODEL")
        or os.getenv("LLM_QWEN_MAX")
        or "qwen-plus"
    ).strip()
    api_key = (
        os.getenv("EVAL_JUDGE_API_KEY") or os.getenv("OPENAI_API_KEY") or ""
    ).strip()
    base_url = (
        os.getenv("EVAL_JUDGE_BASE_URL") or os.getenv("OPENAI_BASE_URL") or ""
    ).strip()
    return model_name, api_key, base_url


class OpenAICompatDeepEvalLLM(DeepEvalBaseLLM):
    """基于 OpenAI 兼容 Chat Completions 的本地 DeepEval 裁判模型。"""

    def __init__(
        self,
        model_name: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.0,
    ) -> None:
        default_model, default_key, default_base = resolve_judge_config()
        self._model_name = (model_name or default_model).strip()
        self._api_key = (api_key if api_key is not None else default_key).strip()
        self._base_url = (base_url if base_url is not None else default_base).strip()
        self._temperature = temperature
        self._sync_client: OpenAI | None = None
        self._async_client: AsyncOpenAI | None = None

    def load_model(self) -> OpenAI:
        if self._sync_client is None:
            self._sync_client = OpenAI(
                api_key=self._api_key or "dummy",
                base_url=self._base_url or None,
                timeout=90.0,
            )
        return self._sync_client

    def _get_async_client(self) -> AsyncOpenAI:
        if self._async_client is None:
            self._async_client = AsyncOpenAI(
                api_key=self._api_key or "dummy",
                base_url=self._base_url or None,
                timeout=90.0,
            )
        return self._async_client

    def get_model_name(self) -> str:
        return self._model_name

    @staticmethod
    def _build_messages(prompt: str, schema: Type[BaseModel] | None) -> list[dict[str, str]]:
        if schema is None:
            return [{"role": "user", "content": prompt}]
        schema_json = json.dumps(schema.model_json_schema(), ensure_ascii=False)
        return [
            {
                "role": "system",
                "content": (
                    "You are a strict JSON evaluation judge. "
                    "Respond with a single valid JSON object matching this JSON Schema, "
                    "with no markdown fences and no extra commentary:\n"
                    f"{schema_json}"
                ),
            },
            {"role": "user", "content": prompt},
        ]

    @staticmethod
    def _parse_schema(raw: str, schema: Type[BaseModel]) -> BaseModel:
        cleaned = extract_json_payload(raw)
        data = json.loads(cleaned)
        return schema.model_validate(data)

    def generate(
        self, prompt: str, schema: Type[BaseModel] | None = None
    ) -> Any:
        client = self.load_model()
        messages = self._build_messages(prompt, schema)
        kwargs: dict[str, Any] = {
            "model": self._model_name,
            "messages": messages,
            "temperature": self._temperature,
        }
        if schema is not None:
            kwargs["response_format"] = {"type": "json_object"}
        resp = client.chat.completions.create(**kwargs)
        content = (resp.choices[0].message.content or "").strip()
        if schema is None:
            return content
        try:
            return self._parse_schema(content, schema)
        except Exception:
            # 轻度容错重试一次：请模型仅修复 JSON 格式
            fix_resp = client.chat.completions.create(
                model=self._model_name,
                temperature=0.0,
                response_format={"type": "json_object"},
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Fix the following output into a strictly valid JSON object "
                            f"matching schema: {json.dumps(schema.model_json_schema(), ensure_ascii=False)}"
                        ),
                    },
                    {"role": "user", "content": content},
                ],
            )
            fixed_content = (fix_resp.choices[0].message.content or "").strip()
            return self._parse_schema(fixed_content, schema)

    async def a_generate(
        self, prompt: str, schema: Type[BaseModel] | None = None
    ) -> Any:
        client = self._get_async_client()
        messages = self._build_messages(prompt, schema)
        kwargs: dict[str, Any] = {
            "model": self._model_name,
            "messages": messages,
            "temperature": self._temperature,
        }
        if schema is not None:
            kwargs["response_format"] = {"type": "json_object"}
        resp = await client.chat.completions.create(**kwargs)
        content = (resp.choices[0].message.content or "").strip()
        if schema is None:
            return content
        try:
            return self._parse_schema(content, schema)
        except Exception:
            fix_resp = await client.chat.completions.create(
                model=self._model_name,
                temperature=0.0,
                response_format={"type": "json_object"},
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Fix the following output into a strictly valid JSON object "
                            f"matching schema: {json.dumps(schema.model_json_schema(), ensure_ascii=False)}"
                        ),
                    },
                    {"role": "user", "content": content},
                ],
            )
            fixed_content = (fix_resp.choices[0].message.content or "").strip()
            return self._parse_schema(fixed_content, schema)
