from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional, Sequence
import numpy as np
from google import genai
from google.genai import types


@dataclass
class GenAIEmbeddingConfig:
    """google-genai SDK 임베딩 모델 및 배치 호출 설정"""

    model_name: str = "text-embedding-004"
    output_dimensionality: int = 768
    batch_size: int = 64
    max_retries: int = 3
    retry_delay: float = 1.5
    normalize: bool = True  # L2 정규화 여부 (내적 기반 코사인 유사도 최적화)

    def __post_init__(self) -> None:
        if not (1 <= self.output_dimensionality <= 768):
            raise ValueError("text-embedding-004의 output_dimensionality는 1~768 사이여야 합니다.")
        if self.batch_size <= 0:
            raise ValueError("batch_size는 1 이상이어야 합니다.")


class GenAIEmbedder:
    """
    google-genai SDK를 사용해 텍스트 리스트를
    2D NumPy 임베딩 행렬 (N, D)로 변환하는 클래스
    """

    def __init__(
        self,
        config: Optional[GenAIEmbeddingConfig] = None,
        api_key: Optional[str] = None,
    ) -> None:
        self.config = config or GenAIEmbeddingConfig()
        # api_key가 None이면 환경변수 GEMINI_API_KEY를 자동 사용
        self.client = genai.Client(api_key=api_key) if api_key else genai.Client()

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        """
        문서 청크 리스트를 (N, D) shape의 float32 NumPy 행렬로 변환
        """
        return self._embed_texts(texts, task_type="RETRIEVAL_DOCUMENT")

    def embed_query(self, query: str) -> np.ndarray:
        """
        단일 사용자 검색 질의를 (D,) shape의 float32 NumPy 벡터로 변환
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("검색 질의(query)는 비어 있지 않은 문자열이어야 합니다.")
        matrix = self._embed_texts([query.strip()], task_type="RETRIEVAL_QUERY")
        return matrix[0]

    def _embed_texts(self, texts: Sequence[str], task_type: str) -> np.ndarray:
        if not texts:
            return np.empty((0, self.config.output_dimensionality), dtype=np.float32)

        cleaned_texts = [t.strip() if isinstance(t, str) else "" for t in texts]
        all_vectors: List[List[float]] = []

        # batch_size 단위로 슬라이싱하여 API 호출
        for start in range(0, len(cleaned_texts), self.config.batch_size):
            batch = cleaned_texts[start : start + self.config.batch_size]
            batch_vectors = self._call_api_with_retry(batch, task_type=task_type)
            all_vectors.extend(batch_vectors)

        embedding_matrix = np.array(all_vectors, dtype=np.float32)

        if self.config.normalize:
            embedding_matrix = self._l2_normalize(embedding_matrix)

        return embedding_matrix

    def _call_api_with_retry(
        self, batch: List[str], task_type: str
    ) -> List[List[float]]:
        """일시적 API/네트워크 오류 대비 지수 백오프 재시도"""
        embed_config = types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=self.config.output_dimensionality,
        )

        last_error: Optional[Exception] = None
        for attempt in range(1, self.config.max_retries + 1):
            try:
                response = self.client.models.embed_content(
                    model=self.config.model_name,
                    contents=batch,
                    config=embed_config,
                )
                return [emb.values for emb in response.embeddings]
            except Exception as exc:
                last_error = exc
                if attempt < self.config.max_retries:
                    sleep_time = self.config.retry_delay * (2 ** (attempt - 1))
                    time.sleep(sleep_time)

        raise RuntimeError(
            f"GenAI 임베딩 API 호출이 {self.config.max_retries}회 실패했습니다."
        ) from last_error

    @staticmethod
    def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
        """각 행 벡터의 L2 Norm(유클리드 길이)을 1로 정규화"""
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        # 영벡터 나눗셈(ZeroDivision) 방지
        safe_norms = np.where(norms == 0, 1.0, norms)
        return matrix / safe_norms
