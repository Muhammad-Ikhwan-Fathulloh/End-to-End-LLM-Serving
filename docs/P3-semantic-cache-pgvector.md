# P3: Semantic Cache with pgvector

Sumber: [backend/p3_cache_pgvector.py](../backend/p3_cache_pgvector.py)
Prasyarat umum: [00-setup.md](00-setup.md). P3 **membutuhkan** Docker (PostgreSQL + pgvector).

---

## 1. Tujuan

Jawaban LLM itu mahal (waktu dan komputasi). P3 menyimpan setiap pasangan pertanyaan–jawaban di PostgreSQL bersama **embedding** pertanyaan. Pertanyaan berikutnya yang **maknanya mirip** (bukan harus sama persis) akan dijawab dari cache, tanpa memanggil LLM.

```
pertanyaan ─► embedding (384 dimensi)
               │
               ├─ pgvector: cari tetangga terdekat di semantic_cache
               │      similarity > 0.8 ? ──► jawab dari cache (cached: true)
               │
               └─ tidak mirip ──► llama-server ──► simpan ke cache ──► jawab (cached: false)
```

---

## 2. Konsep Singkat

- **Embedding**: model `all-MiniLM-L6-v2` mengubah teks menjadi vektor 384 angka.
- **Cosine distance** (`<=>` di pgvector): 0 = identik, 2 = berlawanan.
- **Similarity** = `1 - distance`. Nilai 1.0 berarti identik.
- Threshold di kode: `> 0.8`.

Penjelasan mendalam tentang pgvector, HNSW, dan pemilihan threshold ada di [P7-redis-metrics-pgvector.md](P7-redis-metrics-pgvector.md#54-pgvector-similarity-antar-vektor).

---

## 3. Langkah Menjalankan

**Langkah 1 – Nyalakan PostgreSQL**
```bash
docker compose up -d
docker compose ps        # tunggu pgvector_db (healthy)
```

**Langkah 2 – Setup umum selesai** ([00-setup.md](00-setup.md)), termasuk `DB_CONFIG` di `.env`.

**Langkah 3 – Jalankan**
```bash
cd backend
venv\Scripts\activate
uvicorn p3_cache_pgvector:app --port 8003
```
Log yang diharapkan:
```
[P3] Database siap — tabel 'semantic_cache' sudah tersedia.
[P3] llama-server siap.
```

**Langkah 4 – Kirim pertanyaan pertama (cache kosong)**
```bash
curl -X POST http://127.0.0.1:8003/chat -H "Content-Type: application/json" \
  -d "{\"message\":\"Apa ibu kota Indonesia?\",\"max_tokens\":64}"
```
Perhatikan: pada kondisi tabel **masih kosong**, lihat bagian 7 (known issue).

**Langkah 5 – Kirim pertanyaan yang mirip**
```bash
curl -X POST http://127.0.0.1:8003/chat -H "Content-Type: application/json" \
  -d "{\"message\":\"Apa ibukota Indonesia?\",\"max_tokens\":64}"
```
Respons yang diharapkan jika similarity > 0.8:
```json
{"similarity": 0.90..., "response": "...", "cached": true}
```

**Langkah 6 – Lihat isi cache di pgweb**: buka <http://localhost:8081>, pilih database `mydatabase`, lalu jalankan
```sql
SELECT id, prompt, response FROM semantic_cache ORDER BY id;
```

---

## 4. Endpoint

### `POST /chat`

| Field | Tipe | Default | Batas |
|-------|------|---------|-------|
| `message` | string | – (wajib) | – |
| `temperature` | float | `0.7` | 0.0 – 2.0 |
| `max_tokens` | int | `256` | 1 – 2048 |

Respons:
- Hit cache: `{"similarity": float, "response": string, "cached": true}`
- Miss: `{"response": string, "cached": false}`

### `GET /health`
Sama dengan P1.

---

## 5. Cara Kerja Kode

**a. Tabel cache** (dibuat otomatis oleh `init_db()`):
```sql
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS semantic_cache (
  id SERIAL PRIMARY KEY,
  prompt TEXT,
  response TEXT,
  embedding vector(384)
);
```
`init_db()` mencoba koneksi sampai 5 kali dengan jeda 2 detik, sehingga app tidak langsung gagal kalau Postgres baru saja menyala.

**b. Pencarian tetangga terdekat**
```sql
SELECT response, 1 - (embedding <=> %s) AS cosine_similarity
FROM semantic_cache
ORDER BY embedding <=> %s
LIMIT 1;
```
Tanpa index, pgvector membandingkan query dengan **semua** baris (brute force). Cocok untuk cache kecil. Untuk data besar, lihat index HNSW di P7.

**c. Keputusan hit atau miss**
```python
if row[1] > 0.8:
    return {"similarity": row[1], "response": row[0], "cached": True}
```

**d. Simpan jawaban baru** setelah llama-server membalas:
```python
cur.execute("INSERT INTO semantic_cache (prompt, response, embedding) VALUES (%s, %s, %s)", ...)
```

**e. Koneksi database dibuka per request** lewat `get_db_connection()`. Jika Postgres mati, `conn` bernilai `None` dan cache dilewati, tetapi jawaban LLM tetap dikembalikan.

---

## 6. Batasan yang Perlu Diketahui

- Threshold `0.8` **di-hardcode**. Berbeda dengan P7, belum bisa diubah lewat `.env`.
- Tidak ada index vektor, jadi pencarian makin lambat seiring data bertambah.
- Hanya satu jawaban (`LIMIT 1`) yang dicek, tanpa penilaian ulang.

---

## 7. Known Issue: Request Pertama pada Cache Kosong

Dari membaca kode (belum diuji langsung): saat `semantic_cache` masih kosong, `cur.fetchone()` mengembalikan `None`. Kode lalu menjalankan `row[1] > 0.8`, sehingga terjadi `TypeError` dan request gagal dengan error 500.

Perbaikan yang disarankan (belum diterapkan):
```python
if row is not None and row[1] > 0.8:
```
Setelah perbaikan itu, P7 sudah menerapkan pola yang sama (`if row is not None and row[1] >= SEMANTIC_THRESHOLD`).

---

## 8. Troubleshooting

| Gejala | Penyebab | Solusi |
|--------|----------|--------|
| `DB connection error` di log | Postgres belum jalan | `docker compose up -d` |
| `Database tidak tersedia setelah semua percobaan, cache dinonaktifkan` | `DB_CONFIG` salah | Cek `.env` |
| 500 pada request pertama (cache kosong) | Known issue di bagian 7 | Terapkan perbaikan `row is not None` di bagian 7 |
| `cached` selalu `false` | Pertanyaan tidak cukup mirip (< 0.8) | Coba pertanyaan yang lebih dekat, atau cek similarity dengan contoh di P7 doc |
| `/chat` 503 | llama-server belum siap | Baca `backend/llama_server_p3.log` |
