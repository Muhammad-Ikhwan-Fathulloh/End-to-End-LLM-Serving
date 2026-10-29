# Dokumentasi Backend P1–P7

Mulai dari [00-setup.md](00-setup.md), lalu pilih modul yang ingin dipelajari.

| Modul | Topik | Port API | Docker | Panduan |
|-------|-------|----------|--------|---------|
| P1 | LLM dasar + normalisasi saka-nlp | 8001 | Tidak | [P1-basic-llm.md](P1-basic-llm.md) |
| P2 | Saka-NLP, gaya jawaban formal | 8002 | Tidak | [P2-saka-nlp-optimization.md](P2-saka-nlp-optimization.md) |
| P3 | Semantic cache dengan pgvector | 8003 | Ya | [P3-semantic-cache-pgvector.md](P3-semantic-cache-pgvector.md) |
| P4 | Feedback loop (like/dislike) | 8004 | Ya | [P4-feedback-loop-pgvector.md](P4-feedback-loop-pgvector.md) |
| P5 | RAG dengan DuckDB | 8005 | Tidak | [P5-rag-duckdb.md](P5-rag-duckdb.md) |
| P6 | RAG dengan pgvector (persisten) | 8006 | Ya | [P6-rag-pgvector.md](P6-rag-pgvector.md) |
| P7 | Redis cache + metrik + pgvector | 8007 | Ya | [P7-redis-metrics-pgvector.md](P7-redis-metrics-pgvector.md) |

## Urutan Belajar yang Disarankan

1. **P1** — alur dasar: FastAPI → llama-server → jawaban.
2. **P2** — perbedaan normalisasi dan prompt sistem.
3. **P5** — konsep RAG dan vektor di memori (DuckDB).
4. **P6** — RAG yang sama, tetapi vektor disimpan di pgvector.
5. **P3** — cache berbasis kemiripan makna.
6. **P4** — menyimpan interaksi dan feedback.
7. **P7** — menggabungkan cache Redis, semantic cache, dan metrik.

## Konsep yang Dipakai Berulang

- **llama-server**: setiap modul menjalankan server inferensi sendiri di `LLAMA_PORT`.
- **Embedding `all-MiniLM-L6-v2`**: mengubah teks jadi vektor 384 dimensi.
- **Cosine distance (`<=>`)** di pgvector: makin kecil makin mirip. Similarity = 1 − distance.
