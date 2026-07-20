"""finops — Efficient FinOps Intelligence Agent (Project A+).

Top-level package. Submodules:
    - ingestion:        SEC, transcripts, news, ops docs
    - retrieval:        BM25 + dense + hybrid + reranker
    - extraction:       structured signal extraction
    - agent:            tool-using agent
    - llm_optimization: A+ — LoRA, DPO, quantization, distillation
    - evaluation:       extraction F1, retrieval, citation, alpha backtest
    - api:              FastAPI service
"""

__version__ = "0.1.0"
