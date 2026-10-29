# P6: RAG with pgvector

Sumber: [backend/p6_rag_pgvector.py](../backend/p6_rag_pgvector.py)
Prasyarat umum: [00-setup.md](00-setup.md). P6 **membutuhkan** Docker (PostgreSQL + pgvector).

---

## 1. Tujuan

P6 adalah versi **persisten** dari P5. Dokumen disimpan di PostgreSQL, bukan di memori, sehingga tidak hilang saat server restart. Dokumen ditambahkan lewat API, lalu setiap pertanyaan dicocokkan ke dokumen terdekat dengan operator `<=>` pgvector.

```
POST /add-text ──► embed(teks) ──► INSERT INTO documents (content, embedding)

POST /chat ──► embed(pertanyaan)
                 └─► SELECT content FROM documents ORDER BY embedding <=> q LIMIT 1
                        └─► prompt "Context: ... Question: ..." ──► llama-server ──► jawaban
```

---

## 2. Langkah Menjalankan

**Langkah 1 – Nyalakan PostgreSQL**
```bash
docker compose up -d
docker compose ps        # pgvector_db harus healthy
```

**Langkah 2 – Setup umum selesai** ([00-setup.md](00-setup.md)).

**Langkah 3 – Jalankan**
```bash
cd backend
venv\Scripts\activate
uvicorn p6_rag_pgvector:app --port 8006
```
Log: `[P6] Database siap — tabel 'documents' sudah tersedia.` lalu `[P6] llama-server siap.`

**Langkah 4 – Tambahkan dokumen**
```bash
curl -X POST http://127.0.0.1:8006/add-text -H "Content-Type: application/json" \
  -d "{\"texts\":[\"Bunga mawar merah tumbuh subur di halaman depan rumah.\",\"Kucing oren suka tidur siang di atas genteng tetangga.\"]}"
```
Respons: `{"status":"success","inserted":2}`

**Langkah 5 – Tanyakan sesuatu yang ada di dokumen**
```bash
curl -X POST http://127.0.0.1:8006/chat -H "Content-Type: application/json" \
  -d "{\"message\":\"Di mana kucing oren biasa tidur?\",\"max_tokens\":96}"
```
Perhatikan field `context` di respons. Seharusnya berisi kalimat tentang kucing oren.

**Langkah 6 – Restart server lalu ulangi langkah 5.** Dokumen tetap ada, karena tersimpan di PostgreSQL. Ini perbedaan utama dengan P5.

**Langkah 7 – Lihat tabel di pgweb** (<http://localhost:8081>):
```sql
SELECT id, LEFT(content, 60) AS content FROM documents ORDER BY id;
```

---

## 3. Endpoint

### `POST /add-text`
| Field | Tipe | Keterangan |
|-------|------|------------|
| `texts` | list of string | Wajib. Teks kosong atau hanya spasi dilewati |

Respons: `{"status": "success", "inserted": int}`. Jika DB gagal, respons 500 dan transaksi di-rollback.

### `POST /chat`
| Field | Tipe | Default | Batas |
|-------|------|---------|-------|
| `message` | string | – (wajib) | – |
| `temperature` | float | `0.7` | 0.0 – 2.0 |
| `max_tokens` | int | `256` | 1 – 2048 |

Respons: `{"response": string, "context": string}`

Jika tabel `documents` kosong, `context` bernilai `""` dan LLM menjawab tanpa konteks.

### `GET /health`
Sama dengan P1.

---

## 4. Cara Kerja Kode

**a. Tabel dokumen**
```sql
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS documents (
  id SERIAL PRIMARY KEY,
  content TEXT,
  embedding vector(384)
);
```
`init_db()` mendaftarkan tipe `vector` **setelah** extension dibuat, karena `register_vector` gagal kalau extension belum ada.

**b. Menambah dokumen (`/add-text`)**
Setiap teks di-embed lalu di-`INSERT` dalam satu transaksi:
```python
for text in request.texts:
    if not text.strip():
        continue
    embedding = embed_model.encode(text)
    cur.execute("INSERT INTO documents (content, embedding) VALUES (%s, %s)", (text, embedding))
conn.commit()
```

**c. Retrieval (`/chat`)**
```sql
SELECT content FROM documents ORDER BY embedding <=> %s LIMIT 1;
```
- `<=>` adalah cosine distance. Yang terkecil adalah yang paling relevan.
- Tidak ada ambang. Dokumen terdekat selalu dipakai walaupun sebenarnya tidak relevan.

**d. Prompt RAG**
```python
"messages": [{"role": "user", "content": f"Context: {context}\n\nQuestion: {request.message}"}]
```

**e. Ringkasan alur** sama dengan P5, tetapi retrieval dilakukan oleh PostgreSQL, bukan DuckDB di memori.

---

## 5. Cara Menguji Retrieval Tanpa LLM

Ada skrip uji di `backend/test_p6_without_llm.py` dan `backend/test_p6.py`.

> **Peringatan:** `test_p6.py` menjalankan `DELETE FROM documents` di awal. Semua dokumen Anda akan terhapus. Jalankan hanya di database uji atau setelah backup.

Cek manual isi tabel:
```bash
docker exec pgvector_db psql -U user -d mydatabase -c "SELECT id, LEFT(content,50) FROM documents;"
```

---

## 6. Troubleshooting

| Gejala | Penyebab | Solusi |
|--------|----------|--------|
| `/add-text` 500 "Database connection failed" | Postgres mati | `docker compose up -d` |
| `context` kosong | Tabel `documents` kosong | Panggil `/add-text` dulu |
| Jawaban tidak sesuai dokumen | Retrieval top-1 memilih dokumen yang kurang relevan | Tambah dokumen yang lebih spesifik |
| `type "vector" does not exist` | Extension belum dibuat | Pastikan image `pgvector/pgvector:pg16-trixie` dipakai |
| `/chat` 503 | llama-server belum siap | Baca `backend/llama_server_p6.log` |

---

## 7. Langkah Lanjut

- Ambil lebih dari satu dokumen (`LIMIT 3`) dan gabungkan sebagai konteks.
- Tambahkan ambang similarity agar pertanyaan di luar topik tidak memakai konteks.
- Tambahkan index HNSW untuk data besar (lihat [P7-redis-metrics-pgvector.md](P7-redis-metrics-pgvector.md#54-pgvector-similarity-antar-vektor)).
