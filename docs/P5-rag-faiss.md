# P5: RAG with FAISS

Sumber: [backend/p5_rag_faiss.py](../backend/p5_rag_faiss.py)
Prasyarat umum: [00-setup.md](00-setup.md). P5 **tidak** membutuhkan Docker, tetapi membutuhkan `faiss-cpu`.

---

## 1. Tujuan

**RAG** (Retrieval-Augmented Generation) berarti: sebelum LLM menjawab, sistem **mencari dokumen relevan** dulu dan menyertakannya sebagai konteks. P5 melakukan itu dengan **FAISS** (library pencarian vektor dari Meta), berjalan sepenuhnya di memori.

```
startup:  DOCUMENTS ──embed──► FAISS index (IndexFlatL2)

/chat:    message ──embed──► FAISS search (k=1) ──► dokumen terdekat
                                                       │
                                  prompt "Context: ... Question: ..." ──► llama-server ──► jawaban
```

---

## 2. Langkah Menjalankan

**Langkah 1 – Pastikan faiss-cpu terpasang**
```bash
venv\Scripts\activate
pip show faiss-cpu
```
Kalau belum: `pip install faiss-cpu` (lihat [00-setup.md](00-setup.md) bagian 2).

**Langkah 2 – Jalankan**
```bash
cd backend
uvicorn p5_rag_faiss:app --port 8005
```
Log: `[P5] FAISS index siap (4 dokumen).` lalu `[P5] llama-server siap.`

**Langkah 3 – Tanyakan sesuatu yang ada di dokumen**
```bash
curl -X POST http://127.0.0.1:8005/chat -H "Content-Type: application/json" \
  -d "{\"message\":\"What is the capital of Indonesia?\",\"max_tokens\":64}"
```
Respons:
```json
{"response": "...jawaban...", "context": "The capital of Indonesia is Jakarta."}
```
Field `context` menunjukkan dokumen yang dipilih retriever. Di contoh ini seharusnya dokumen tentang Jakarta.

**Langkah 4 – Tanyakan sesuatu yang tidak ada di dokumen**
```bash
curl -X POST http://127.0.0.1:8005/chat -H "Content-Type: application/json" \
  -d "{\"message\":\"Berapa harga bensin hari ini?\",\"max_tokens\":64}"
```
Perhatikan: retriever **tetap** mengembalikan salah satu dari 4 dokumen, karena selalu memilih yang paling dekat. Ini sifat penting yang harus dipahami (lihat bagian 6).

**Langkah 5 – Ganti dokumen.** Edit list `DOCUMENTS` di `p5_rag_faiss.py`, restart server, lalu ulangi langkah 3.

---

## 3. Endpoint

### `POST /chat`
| Field | Tipe | Default | Batas |
|-------|------|---------|-------|
| `message` | string | – (wajib) | – |
| `temperature` | float | `0.7` | 0.0 – 2.0 |
| `max_tokens` | int | `256` | 1 – 2048 |

Respons: `{"response": string, "context": string}`

### `GET /health`
Sama dengan P1.

---

## 4. Cara Kerja Kode

**a. Dokumen contoh** (di-hardcode):
```python
DOCUMENTS = [
    "The capital of Indonesia is Jakarta.",
    "Saka-NLP is for Indonesian text optimization.",
    "FAISS is a library for efficient similarity search.",
    "Qwen2.5 is a large language model by Alibaba.",
]
```

**b. Membangun index saat startup** (di dalam `lifespan`):
```python
doc_embeddings = embed_model.encode(DOCUMENTS)
faiss_index = faiss.IndexFlatL2(doc_embeddings.shape[1])
faiss_index.add(np.array(doc_embeddings).astype("float32"))
```
- `IndexFlatL2` menyimpan semua vektor apa adanya dan mencari dengan **jarak L2 (Euclidean)** secara brute force. Hasilnya **exact**, tidak approximate.
- FAISS membutuhkan `float32`, makanya ada `.astype("float32")`.

**c. Pencarian di `/chat`:**
```python
query_embedding = embed_model.encode([request.message])
D, I = faiss_index.search(np.array(query_embedding).astype("float32"), k=1)
context = DOCUMENTS[I[0][0]]
```
- `k=1` artinya ambil satu dokumen terdekat.
- `D` berisi jarak (tidak dipakai di kode ini), `I` berisi indeks dokumen.

**d. Prompt RAG**
```python
"messages": [{"role": "user", "content": f"Context: {context}\n\nQuestion: {request.message}"}]
```
Konteks disisipkan langsung ke pesan user. Tidak ada system prompt.

---

## 5. P5 vs P6: Apa Bedanya?

| Aspek | P5 (FAISS) | P6 (pgvector) |
|-------|-----------|---------------|
| Tempat penyimpanan vektor | Memori proses (hilang saat restart) | PostgreSQL (persisten) |
| Dokumen | Hardcode di kode | Ditambah lewat `POST /add-text` |
| Metrik jarak | L2 (Euclidean) | Cosine (`<=>`) |
| Butuh Docker | Tidak | Ya |
| Skala | Cocok untuk ribuan dokumen di memori | Lebih cocok untuk data besar dan persisten |

Lihat [P6-rag-pgvector.md](P6-rag-pgvector.md) untuk versi yang persisten.

---

## 6. Batasan yang Perlu Diketahui

- Hanya **satu** dokumen yang dikirim ke LLM (`k=1`). Pertanyaan yang butuh dua fakta dari dua dokumen tidak terjawab lengkap.
- Tidak ada ambang relevansi. Pertanyaan di luar topik tetap mendapat konteks, dan LLM bisa berhalusinasi.
- Dokumen hilang setiap server berhenti, karena index hanya ada di memori.

---

## 7. Troubleshooting

| Gejala | Penyebab | Solusi |
|--------|----------|--------|
| `ModuleNotFoundError: faiss` | faiss-cpu belum dipasang | `pip install faiss-cpu` |
| Server gagal start di lifespan | Error saat `faiss.IndexFlatL2` | Pastikan versi `numpy` kompatibel dengan `faiss-cpu` |
| `context` selalu dokumen yang sama | Dokumen lain terlalu berbeda / list terlalu pendek | Tambah dokumen relevan ke `DOCUMENTS` |
| `/chat` 503 | llama-server belum siap | Baca `backend/llama_server_p5.log` |
