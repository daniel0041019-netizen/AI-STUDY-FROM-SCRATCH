from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer


@dataclass
class HFEmbeddingConfig:
    """로컬 HuggingFace 임베딩 모델 및 배치 추론 설정"""

    model_name: str = "intfloat/multilingual-e5-small"
    max_length: int = 512
    batch_size: int = 32
    normalize: bool = True
    device: Optional[str] = None
    doc_prefix: str = "passage: "
    query_prefix: str = "query: "

    def __post_init__(self) -> None:
        if self.max_length <= 0:
            raise ValueError("max_length는 1 이상이어야 합니다.")
        if self.batch_size <= 0:
            raise ValueError("batch_size는 1 이상이어야 합니다.")
        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"


class HFEmbedder:
    """
    HuggingFace Transformer 모델을 사용해 텍스트 시퀀스를
    2D NumPy 임베딩 행렬 (N, D)로 변환하는 클래스
    """

    def __init__(self, config: Optional[HFEmbeddingConfig] = None) -> None:
        self.config = config or HFEmbeddingConfig()
        self.tokenizer = AutoTokenizer.from_pretrained(self.config.model_name)
        self.model = AutoModel.from_pretrained(self.config.model_name).to(self.config.device)
        self.model.eval()

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        """문서 청크 시퀀스를 (N, D) float32 NumPy 행렬로 변환"""
        prefixed = [
            f"{self.config.doc_prefix}{t.strip()}" if isinstance(t, str) and t.strip() else ""
            for t in texts
        ]
        return self._encode_batches(prefixed)

    def embed_query(self, query: str) -> np.ndarray:
        """단일 검색 질의를 (D,) float32 NumPy 벡터로 변환"""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("검색 질의(query)는 비어 있지 않은 문자열이어야 합니다.")
        formatted_query = f"{self.config.query_prefix}{query.strip()}"
        matrix = self._encode_batches([formatted_query])
        return matrix[0]

    def _encode_batches(self, texts: List[str]) -> np.ndarray:
        hidden_size = getattr(self.model.config, "hidden_size", 0)
        if not texts:
            return np.empty((0, hidden_size), dtype=np.float32)

        all_batches: List[np.ndarray] = []

        for start in range(0, len(texts), self.config.batch_size):
            batch_texts = texts[start : start + self.config.batch_size]
            encoded = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=self.config.max_length,
                return_tensors="pt",
            ).to(self.config.device)

            with torch.no_grad():
                outputs = self.model(**encoded)
                pooled = self._mean_pool(outputs.last_hidden_state, encoded["attention_mask"])
                if self.config.normalize:
                    pooled = F.normalize(pooled, p=2, dim=1)

            all_batches.append(pooled.cpu().numpy().astype(np.float32))

        return np.vstack(all_batches)

    @staticmethod
    def _mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """attention_mask를 반영해 패딩 토큰을 제외한 평균 풀링 수행"""
        mask_expanded = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        sum_embeddings = torch.sum(last_hidden_state * mask_expanded, dim=1)
        sum_mask = torch.clamp(mask_expanded.sum(dim=1), min=1e-9)
        return sum_embeddings / sum_mask
