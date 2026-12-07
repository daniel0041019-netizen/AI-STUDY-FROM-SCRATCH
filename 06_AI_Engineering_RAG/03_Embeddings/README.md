# Embeddings Pipeline Summary (`GenAI` & `HuggingFace`)

> **Core Philosophy:** 청크 데이터프레임(`df["chunk_text"]`)을 고차원 연속 벡터 공간으로 사상하고, 클라우드 API(`genai_embeddings.py`의 MRL 차원 제어·배치/지수 백오프·`task_type` 정렬)와 로컬 오픈소스 모델(`hf_embeddings.py`의 `last_hidden_state` Mean Pooling·`attention_mask`·L2 정규화)을 **동일한 `(N, D)` `float32` NumPy 인터페이스**로 통합·비교하는  임베딩 파이프라인 정리

---

## 1. 임베딩의 수학적·기하학적 본질

### 전통적 표현 방식의 한계
- **차원 폭발 (Curse of Dimensionality)**: 어휘 사전 크기가 커질수록 희소 벡터(Sparse Vector) 차원이 급증해 저장 및 연산 비효율을 유발함
- **의미 단절 (Orthogonality)**: 원-핫 인코딩이나 단순 빈도 기반 표현은 동의어 간 내적(Inner Product)이 `0`이 되어 기하학적으로 직교(무관)한 관계로 취급함

### 밀집 벡터(Dense Embedding)와 의미 공간(Semantic Space)
- **연속 벡터 사상**: 가변 길이 텍스트를 고정 차원 $D$의 실수 벡터로 변환하는 비선형 인코더 함수 $f_\theta(x) \in \mathbb{R}^D$를 활용함
- **분산 표현 (Distributed Representation)**: 문맥, 품사, 주제, 논리적 관계 같은 잠재 특징(Latent Features)이 $D$개 실수 축 전체에 분산 압축됨
- **기하학적 근접성**: 의미적으로 유사한 문맥의 텍스트가 벡터 공간에서 가까운 위치(작은 각도 $\theta$, 높은 코사인 유사도)에 모이도록 학습됨

---

## 2. 768차원 공간과 Matryoshka 차원 축소(MRL)

### 768차원 공간의 의미와 표현 용량
- **독립 좌표축 확장**: 3차원 좌표 `(x, y, z)`를 확장한 768개의 직교 좌표축 공간이며, 각 청크는 이 공간의 한 점 또는 벡터로 표현됨
- **표현 용량 (Representational Capacity)**: 차원 $D$가 클수록 미세한 뉘앙스, 전문 용어, 복합 조건을 겹치지 않게 구분할 수 있는 기하학적 여유가 커짐

### MRL 기반 출력 차원 축소(`output_dimensionality`)
- **중첩 표현 학습 (Matryoshka Representation Learning)**: 여러 접두사 차원 $m \in \mathcal{M}$(예: 64, 128, 256, 512, 768)에 대한 손실을 함께 학습해 앞쪽 차원에 핵심 의미 정보를 우선 압축하고, 뒤쪽 차원을 잘라도 성능 하락을 완만하게 유지함
- **차원 축소의 핵심 이점**:
  - **메모리 절감**: `float32`(4 bytes) 기준 100만 청크 저장 시 768D 약 `3.07 GB`에서 256D 약 `1.02 GB`로 약 66.7% 감소
  - **검색 속도 향상**: 행렬 내적 연산 복잡도 $O(N \cdot D)$에서 차원을 1/3로 줄이면 유사도 계산 속도가 약 3배 빨라짐
  - **전송 지연 감소**: API 응답 크기와 벡터 저장소 네트워크 I/O 부하가 줄어듦

### 차원 설정 비교 (`float32`, 100만 청크 기준)

| 비교 항목 | 768차원 (`full`) | 256차원 (`MRL 축소`) | 실무 트레이드오프 |
| :--- | :--- | :--- | :--- |
| **메모리 사용량** | 약 `3.07 GB` | 약 `1.02 GB` | 스토리지·RAM 비용 약 66.7% 절감 |
| **연산 복잡도** | $O(N \cdot 768)$ | $O(N \cdot 256)$ | 코사인 유사도 내적 속도 약 3배 향상 |
| **표현 세밀도** | 높음 (최대 표현 용량) | 중간~높음 (핵심 의미 유지) | 미세 뉘앙스 보존과 검색 속도·비용의 균형 |

---

## 3. `google-genai` SDK, 배치 처리 & 장애 방어

### 최신 SDK 환경 및 `task_type` 설계
- **통합 SDK 및 인증**: 구형 `google-generativeai` 대신 `google-genai`(`genai.Client()`)를 사용하고, `GEMINI_API_KEY` 환경 변수로 인증 키를 관리함
- **비대칭 검색 `task_type` 정렬**: 짧은 질문과 긴 문서 청크의 비대칭 구조에 맞춰 벡터 공간 정렬 방향을 구분함
  - `RETRIEVAL_DOCUMENT`: 인덱스나 행렬에 저장할 문서 청크 임베딩용
  - `RETRIEVAL_QUERY`: 사용자 검색 질의(Query) 임베딩용

### 배치 임베딩과 Rate Limit 방어
- **리스트 단위 배치 호출**: 청크를 1건씩 반복 호출하면 네트워크 왕복 지연(RTT)과 RPM(분당 요청 수) 제한에 걸리기 쉬우므로 문자열 리스트(`contents=[...]`) 단위로 일괄 요청함
- **배치 분할 및 지수 백오프**: 전체 청크를 `batch_size` 단위로 잘라 순회하고, 일시적 오류 시 재시도 대기 시간을 지수적으로 늘려 API 장애에 방어함

---

## 4. `genai_embeddings.py` 모듈 구현 & 검증 파이프라인

### 핵심 클래스 및 메서드 구성
- **`GenAIEmbeddingConfig`**: `model_name`, `output_dimensionality`(1~768), `batch_size`, `max_retries`, `retry_delay`, `normalize` 옵션을 보관하고 유효성을 검증하는 데이터 클래스
- **`GenAIEmbedder.embed_documents()`**: 문서 청크 시퀀스를 `RETRIEVAL_DOCUMENT` 및 배치 처리로 임베딩해 `(N, D)` 형상의 `float32` NumPy 행렬로 반환
- **`GenAIEmbedder.embed_query()`**: 단일 검색 질의를 `RETRIEVAL_QUERY` 모드로 임베딩해 `(D,)` 형상의 `float32` 벡터로 반환
- **`GenAIEmbedder._l2_normalize()`**: 각 행 벡터의 L2 Norm을 `1.0`으로 맞춰 차원 축소 후에도 내적(`@`) 연산이 곧 코사인 유사도가 되도록 보장

---

## 5. HuggingFace 생태계 & 로컬 임베딩 (`hf_embeddings.py`)

### HuggingFace Hub와 `transformers` 아키텍처
- **HuggingFace Hub & Model Card**: 오픈소스 사전학습 모델 가중치, 토크나이저 설정(`tokenizer.json` / vocab), 모델 카드(권장 풀링 방식, 접두사 규칙, 최대 시퀀스 길이, 출력 차원)를 중앙 관리하는 저장소
- **`AutoTokenizer` & `AutoModel`**: 입력 모델 이름(`model_name`, 예: `intfloat/multilingual-e5-small`)에 맞춰 토크나이저와 인코더 백본을 동적으로 로드하며, 순수 인코더 기반 표현 추출 시 생성용 언어모델 헤드(`lm_head`) 없이 토큰 은닉 표현을 얻음
- **`encoded` 텐서 구조**: `padding=True`, `truncation=True`, `max_length=512`, `return_tensors="pt"`로 생성된 `BatchEncoding` 객체이며, `input_ids`(토큰 ID, `(B, L)`)와 `attention_mask`(유효 토큰 `1`, 패딩 `0`, `(B, L)`)를 `.to(device)`로 모델과 같은 장치에 배치함

### Transformer 인코더 출력과 Mean Pooling
- **`last_hidden_state` `(B, L, H)`**: 배치 크기 `B`, 패딩·트렁케이션이 적용된 시퀀스 길이 `L`, 히든 차원 `H`로 구성된 마지막 레이어의 토큰별 은닉 상태 텐서
- **`attention_mask` 마스킹 및 평균 풀링**: 배치 내 길이 차이로 생긴 `[PAD]` 토큰이 평균 계산을 왜곡하지 않도록 `attention_mask`를 `(B, L, 1)`에서 `(B, L, H)`로 확장·실수화해 곱한 뒤, 패딩을 제외한 실제 토큰 개수로 나누어 문장당 고정 크기 `(H,)` 벡터를 만듦
  $$\mathbf{v}_{\text{mean}} = \frac{\sum_{t=1}^{L} \mathbf{h}_t \cdot m_t}{\max\bigl(\sum_{t=1}^{L} m_t,\ \epsilon\bigr)}$$
- **추론 모드, 접두사 규칙 & L2 정규화**: `model.eval()`로 Dropout을 끄고 `torch.no_grad()`로 연산 그래프 생성을 생략하며, E5 계열처럼 `"passage: "` / `"query: "` 접두사 규칙이 있는 모델은 입력 형식에 맞춰 전처리한 뒤 `F.normalize(..., p=2, dim=1)`로 단위 노름을 맞추고 `.cpu().numpy().astype(np.float32)`로 변환함

### 핵심 클래스 및 메서드 구성 (`hf_embeddings.py`)
- **`HFEmbeddingConfig`**: `model_name`, `max_length`, `batch_size`, `normalize`, `device`(`cuda`/`cpu` 자동 판별 및 검증), `doc_prefix`, `query_prefix`를 관리하는 데이터 클래스
- **`HFEmbedder.embed_documents()` & `embed_query()`**: `GenAIEmbedder`와 동일한 공개 인터페이스로 `(N, D)` 행렬과 `(D,)` 벡터(`float32` NumPy)를 반환해 후속 NumPy 벡터 검색기와 호환성을 유지함
- **`HFEmbedder._mean_pool()`**: `attention_mask` 기반 마스킹 합산과 `torch.clamp(..., min=1e-9)` 영나눗셈 방지를 적용한 평균 풀링 메서드

---

## 6. 클라우드(`GenAI`) vs 로컬(`HuggingFace`) 비교 관점

| 비교 축 | `GenAIEmbedder` (`genai_embeddings.py`) | `HFEmbedder` (`hf_embeddings.py`) |
| :--- | :--- | :--- |
| **실행 및 연산** | Google GenAI API 엔드포인트 호출(RTT·RPM 고려) | 로컬/Colab/Codespaces 런타임(`cpu`/`cuda`) 추론 |
| **데이터 보안·의존성** | 외부 API 전송 발생, 모델 가중치 관리 불필요 | 외부 전송 없이 로컬 추론 가능, 모델 캐시·메모리 관리 필요 |
| **차원·태스크 제어** | `output_dimensionality`(MRL) 및 `task_type` 지원 | 모델 고정 히든 차원 `H`, `max_length`·`batch_size`·접두사 직접 제어 |
| **출력 인터페이스** | `(N, D)` / `(D,)` `float32` NumPy + L2 정규화 | `(N, D)` / `(D,)` `float32` NumPy + L2 정규화 |
