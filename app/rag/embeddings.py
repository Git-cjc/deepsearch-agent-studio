"""OpenAI 兼容 Embedding 客户端。"""

from __future__ import annotations

import numpy as np
from openai import OpenAI


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """对向量矩阵按行做 L2 归一化，便于直接用点积计算余弦相似度。"""
    if matrix.size == 0:
        return matrix.astype(np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return (matrix / norms).astype(np.float32)


class EmbeddingClient:
    """封装独立第三方 OpenAI 兼容 Embedding API 调用。"""

    def __init__(self, base_url: str, api_key: str, model: str) -> None:
        self.base_url = base_url.strip()
        self.api_key = api_key.strip()
        self.model = model.strip()
        self._client: OpenAI | None = None

    @property
    def is_configured(self) -> bool:
        return bool(self.base_url and self.api_key and self.model)

    def _get_client(self) -> OpenAI:
        if self._client is None:
            self._client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=30.0,
            )
        return self._client

    def embed_texts(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """分批把文本列表转为 L2 归一化 float32 向量矩阵。"""
        if not self.is_configured:
            raise RuntimeError("未配置 EMBEDDING_BASE_URL 或 EMBEDDING_API_KEY")
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)

        client = self._get_client()
        vectors: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = [t[:4000] if t else " " for t in texts[start : start + batch_size]]
            response = client.embeddings.create(model=self.model, input=batch)
            ordered = sorted(response.data, key=lambda item: item.index)
            vectors.extend(item.embedding for item in ordered)

        return _l2_normalize(np.asarray(vectors, dtype=np.float32))
