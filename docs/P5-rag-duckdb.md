# P5: RAG with DuckDB

Sumber: [backend/p5_rag_duckdb.py](../backend/p5_rag_duckdb.py)
Prasyarat umum: [00-setup.md](00-setup.md). P5 **tidak** membutuhkan Docker. Library `duckdb` sudah ada di `requirements.txt`.

---

## 1. Tujuan

**RAG** (Retrieval-Augmented Generation) berarti: sebelum LLM menjawab, sistem **mencari dokumen relevan** dulu dan menyertakannya sebagai konteks. P5 menyimpan dokumen dan embedding-nya di **DuckDB**, database analitik tertanam (in-process) yang tidak butuh server terpisah, lalu mencari dokumen terdekat dengan fungsi `array_cosine_similarity`.

```
startup:  DOCUMENTS ──embed──► tabel DuckDB documents (id, content, embedding FLOAT[384])

/chat:    message ──embed──► array_cosine_similarity, ORDER BY DESC, LIMIT 1
                                                       │
                                  prompt "Context: ... Question: ..." ──► llama-server ──► jawaban
```

---

## 2. Langkah Menjalankan

**Langkah 1 – Setup umum selesai** ([00-setup.md](00-setup.md)): venv aktif, `pip install -r requirements.txt` sudah dijalankan.

**Langkah 2 – Jalankan**
```bash
cd backend
venv\Scripts\activate
uvicorn p5_rag_duckdb:app --port 8005
```
Log yang diharapkan:
```
[P5] DuckDB siap (4 dokumen, sumber: :memory:).
[P5] llama-server siap.
```

**Langkah 3 – Tanyakan sesuatu yang ada di dokumen**
```bash
curl -X POST http://127.0.0.1:8005/chat -H "Content-Type: application/json" \
  -d "{\"message\":\"What is the capital of Indonesia?\",\"max_tokens\":64}"
```
Respons (bentuk):
```json
{"response": "...jawaban...", "context": "The capital of Indonesia is Jakarta.", "similarity": 0.8...}
```
- `context` adalah dokumen yang dipilih retriever. Untuk pertanyaan ini seharusnya dokumen tentang Jakarta.
- `similarity` adalah cosine similarity antara pertanyaan dan dokumen tersebut (1.0 = arah vektor sama).

**Langkah 4 – Tanyakan sesuatu yang tidak ada di dokumen**
```bash
curl -X POST http://127.0.0.1:8005/chat -H "Content-Type: application/json" \
  -d "{\"message\":\"Berapa harga bensin hari ini?\",\"max_tokens\":64}"
```
Retriever **tetap** mengembalikan salah satu dari 4 dokumen, karena selalu memilih yang paling mirip. Perhatikan nilai `similarity`-nya: biasanya lebih rendah. Lihat bagian 6.

**Langkah 5 – Simpan dokumen secara permanen (opsional).** Set `DUCKDB_PATH` ke file database, misalnya:
```powershell
$env:DUCKDB_PATH="data\p5.duckdb"
uvicorn p5_rag_duckdb:app --port 8005
```
Dokumen akan tetap ada setelah server berhenti.

**Langkah 6 – Ganti dokumen.** Edit list `DOCUMENTS` di `p5_rag_duckdb.py`. Dokumen baru dimasukkan hanya kalau tabel `documents` masih kosong. Jika memakai file DuckDB, hapus file lama dulu, lalu restart server.

---

## 3. Endpoint

### `POST /chat`
| Field | Tipe | Default | Batas |
|-------|------|---------|-------|
| `message` | string | – (wajib) | – |
| `temperature` | float | `0.7` | 0.0 – 2.0 |
| `max_tokens` | int | `256` | 1 – 2048 |

Respons: `{"response": string, "context": string, "similarity": float | null}`. `similarity` bernilai `null` hanya jika tabel kosong.

### `GET /health`
Sama dengan P1.

---

## 4. Cara Kerja Kode

**a. Konfigurasi**
- `DUCKDB_PATH` (default `:memory:`): lokasi database. `:memory:` hilang saat server berhenti.
- `EMBED_DIM = 384`: dimensi embedding `all-MiniLM-L6-v2`. Harus cocok dengan tipe kolom.

**b. Tabel dokumen** (dibuat di `init_duckdb()`):
```sql
CREATE TABLE IF NOT EXISTS documents (
  id INTEGER PRIMARY KEY,
  content TEXT,
  embedding FLOAT[384]
);
```
Kolom `embedding` bertipe array float tetap berukuran 384, sehingga DuckDB bisa menghitung kemiripan langsung di SQL.

**c. Isi awal.** Saat startup, kalau `COUNT(*) = 0`, semua `DOCUMENTS` di-embed dan dimasukkan dengan `executemany`. Kalau tabel sudah berisi (misalnya dari file lama), langkah ini dilewati.

**d. Pencarian di `/chat`**
```sql
SELECT content,
       array_cosine_similarity(embedding, CAST(? AS FLOAT[384])) AS similarity
FROM documents
ORDER BY similarity DESC
LIMIT 1;
```
- `array_cosine_similarity` mengembalikan nilai makin besar makin mirip (1.0 = identik arahnya).
- `ORDER BY similarity DESC` mengurutkan dari yang paling mirip. `LIMIT 1` mengambil satu dokumen.
- Vektor pertanyaan dikirim sebagai parameter `?` (list float), bukan string SQL, sehingga aman dari SQL injection.

**e. Prompt RAG**
```python
"messages": [{"role": "user", "content": f"Context: {context}\n\nQuestion: {request.message}"}]
```
Konteks disisipkan langsung ke pesan user. Tidak ada system prompt.

**f. Penutupan.** `lifespan` menutup koneksi DuckDB saat server berhenti.

---

## 5. Perbandingan P5 (DuckDB) dan P6 (pgvector)

| Aspek | P5 (DuckDB) | P6 (pgvector) |
|-------|-------------|---------------|
| Tempat penyimpanan | File DuckDB, atau memori (`:memory:`) | PostgreSQL (server terpisah) |
| Butuh Docker | Tidak | Ya |
| Metrik kemiripan | Cosine (`array_cosine_similarity`) | Cosine (`<=>`) |
| Pencarian | Brute force (scan semua baris) | Brute force, bisa dipercepat index HNSW |
| Cocok untuk | Prototipe, data lokal, analitik ringan | Data besar, banyak client, persisten |
| Tambah dokumen lewat API | Belum (edit `DOCUMENTS`) | Ya (`POST /add-text`) |

Lihat [P6-rag-pgvector.md](P6-rag-pgvector.md) untuk versi berbasis PostgreSQL.

---

## 6. Batasan yang Perlu Diketahui

- Hanya **satu** dokumen yang dikirim ke LLM (`LIMIT 1`). Pertanyaan yang butuh dua fakta dari dua dokumen tidak terjawab lengkap.
- Tidak ada ambang relevansi. Pertanyaan di luar topik tetap mendapat konteks, dan LLM bisa berhalusinasi. Nilai `similarity` bisa dipakai sebagai dasar ambang.
- Dokumen di `:memory:` hilang setiap server berhenti.

---

## 7. Troubleshooting

| Gejala | Penyebab | Solusi |
|--------|----------|--------|
| `ModuleNotFoundError: duckdb` | Dependensi belum terpasang | `pip install -r requirements.txt` |
| `Cannot open file ... p5.duckdb` atau `file is locked` | Dua proses memakai file DuckDB yang sama | Hentikan server lain yang memakai file itu |
| Dokumen lama tetap muncul setelah edit `DOCUMENTS` | Tabel sudah berisi (isi awal hanya jika kosong) | Pakai `:memory:` atau hapus file DuckDB lalu restart |
| `similarity` `null` | Tabel `documents` kosong | Periksa log startup dan isi `DOCUMENTS` |
| `/chat` 503 | llama-server belum siap | Baca `backend/llama_server_p5.log` |
