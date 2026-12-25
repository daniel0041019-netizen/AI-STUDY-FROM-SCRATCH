# 07_Vector_DB_Pipelines

고차원 벡터 검색의 수학적·자료구조적 기반(Exact KNN, HNSW, 거리 지표, 양자화)부터 실무 Vector DB 클라이언트 연동, 필터링, 하이브리드 검색, 캡스톤 벤치마크까지 다루는 모듈형 파이프라인 저장소입니다.

## 아키텍처 개요

```text
[Raw Embeddings]
       │
       ├──▶ 01. HNSW & ANN Fundamentals  ──▶ 순수 NumPy 프로토타이핑 · SQ/BQ · MiniHNSW
       ├──▶ 02. Vector DB Client Basics   ──▶ ChromaDB 컬렉션 · 메트릭 · CRUD
       ├──▶ 03. Filtering & Hybrid Search ──▶ Pre/Post Filter · Dense + Sparse
       ├──▶ 04. Quantization & Tiering    ──▶ Oversampling · Rescoring · RAM/Disk
       └──▶ 05. Capstone Benchmark        ──▶ Recall@K · p95 Latency · RAG 평가 리포트
