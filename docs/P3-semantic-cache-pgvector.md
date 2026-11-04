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

| Field         | Tipe   | Default   | Batas     |
| ------------- | ------ | --------- | --------- |
| `message`     | string | – (wajib) | –         |
| `temperature` | float  | `0.7`     | 0.0 – 2.0 |
| `max_tokens`  | int    | `256`     | 1 – 2048  |

Respons:
- Hit cache: `{"similarity": float, "response": string, "cached": true}`
- Miss: `{"response": string, "cached": false}`

### `GET /health`
Sama dengan P1.

---

## 5. Alur Kode — Baris demi Baris

### 5.1 Startup (sama dengan P1)

Lihat [P1-basic-llm.md §4.1](P1-basic-llm.md#41-startup-apa-yang-terjadi-saat-uvicorn-dijalankan) untuk detail startup. Tambahan di P3: `init_db()` dipanggil **sebelum** `start_llama_server()`:

```python
@asynccontextmanager
async def lifespan(app: FastAPI):
    state["client"] = httpx.AsyncClient(timeout=120.0)
    init_db()            # ← [BARU di P3] buat tabel semantic_cache di PostgreSQL
    await start_llama_server()
    yield
    stop_llama_server()
    await state["client"].aclose()
```

---

### 5.2 `init_db()` — membuat tabel di PostgreSQL

```python
def init_db(max_retries=5, retry_delay=2.0):
    for attempt in range(1, max_retries + 1):
        conn = get_db_connection(register=False)   # koneksi TANPA register_vector dulu
        if conn:
            # Langkah A: aktifkan extension
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            conn.commit()

            # Langkah B: baru register tipe vector ke psycopg2
            register_vector(conn)
            # PENTING: register_vector HARUS setelah extension ada,
            # kalau sebaliknya: "type vector does not exist"

            # Langkah C: buat tabel (idempotent)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS semantic_cache (
                    id SERIAL PRIMARY KEY,
                    prompt TEXT,       -- pertanyaan asli
                    response TEXT,     -- jawaban LLM
                    embedding vector(384)  -- vektor 384 dimensi dari all-MiniLM-L6-v2
                )
            """)
            conn.commit()
            return True
        # Jika koneksi gagal, tunggu dan coba lagi
        time.sleep(retry_delay)
```

Retry sampai 5x dengan jeda 2 detik berguna saat PostgreSQL masih starting up (terutama setelah `docker compose up`).

---

### 5.3 Alur `/chat` — Cache Decision Tree

```
request.message masuk
        │
        ▼
[1] embed_model.encode(request.message)
    → query_vector: array float32[384]
        │
        ▼
[2] SELECT response, 1 - (embedding <=> query_vector) AS cosine_similarity
    FROM semantic_cache
    ORDER BY embedding <=> query_vector   ← cosine DISTANCE terkecil
    LIMIT 1
        │
        ├─ row = None (tabel kosong)
        │   └─ langsung ke [4]
        │
        ├─ row[1] >= 0.8 (CACHE HIT)
        │   └─ return {similarity: row[1], response: row[0], cached: True}
        │       (llama-server TIDAK dipanggil, hemat waktu & resource)
        │
        └─ row[1] < 0.8 (CACHE MISS)
                │
                ▼
        [4] POST /v1/chat/completions ke llama-server
                │
                ▼
        [5] INSERT INTO semantic_cache (prompt, response, embedding)
            ← simpan pasangan Q-A baru ke cache
                │
                ▼
        [6] return {response: ..., cached: False}
```

---

### 5.4 Mengapa `cosine_similarity = 1 - distance`?

```
Operator <=> di pgvector menghasilkan DISTANCE (0 = identik, 2 = berlawanan)
Sedangkan kita perlu SIMILARITY (1 = identik, 0 = tidak mirip)

Rumus: similarity = 1 - distance

"Apa ibu kota Indonesia?" vs "Apa ibukota Indonesia?"
  distance ≍ 0.097  →  similarity ≍ 0.903  → cache HIT (>= 0.8)

"Apa ibu kota Indonesia?" vs "Siapa presiden pertama Indonesia?"
  distance ≍ 0.329  →  similarity ≍ 0.671  → cache MISS (< 0.8)
```

---

### 5.5 Detail kode pencarian cache

```python
# [2] Query ke PostgreSQL
with conn.cursor() as cur:
    cur.execute(
        "SELECT response, 1 - (embedding <=> %s) AS cosine_similarity "
        "FROM semantic_cache "
        "ORDER BY embedding <=> %s "  # urut dari distance terkecil (paling mirip)
        "LIMIT 1",                   # ambil satu saja
        (query_vector, query_vector), # dua parameter = dua kali muncul di query
    )
    row = cur.fetchone()  # None jika tabel kosong

# [3] Decision: hit atau miss?
if row is not None and row[1] > 0.8:      # row[0]=response, row[1]=similarity
    return {"similarity": row[1], "response": row[0], "cached": True}

# [4] Miss: panggil LLM
resp = await client.post(LLAMA_BASE_URL + "/v1/chat/completions", json=payload)
response_text = resp.json()["choices"][0]["message"]["content"]

# [5] Simpan ke cache untuk request berikutnya
with conn.cursor() as cur:
    cur.execute(
        "INSERT INTO semantic_cache (prompt, response, embedding) VALUES (%s, %s, %s)",
        (request.message, response_text, query_vector)
    )
conn.commit()

return {"response": response_text, "cached": False}
```

---

### 5.6 Known Issue: tabel kosong menyebabkan crash

```python
# KODE SAAT INI (berpotensi error):
if row[1] > 0.8:   # ← TypeError jika row = None!
```

Perbaikan yang sudah diterapkan di P7:
```python
if row is not None and row[1] >= SEMANTIC_THRESHOLD:
```

Untuk sementara, pastikan ada minimal satu data di `semantic_cache` sebelum dipakai, atau terapkan perbaikan di atas.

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

| Gejala                                                                 | Penyebab                             | Solusi                                                                        |
| ---------------------------------------------------------------------- | ------------------------------------ | ----------------------------------------------------------------------------- |
| `DB connection error` di log                                           | Postgres belum jalan                 | `docker compose up -d`                                                        |
| `Database tidak tersedia setelah semua percobaan, cache dinonaktifkan` | `DB_CONFIG` salah                    | Cek `.env`                                                                    |
| 500 pada request pertama (cache kosong)                                | Known issue di bagian 7              | Terapkan perbaikan `row is not None` di bagian 7                              |
| `cached` selalu `false`                                                | Pertanyaan tidak cukup mirip (< 0.8) | Coba pertanyaan yang lebih dekat, atau cek similarity dengan contoh di P7 doc |
| `/chat` 503                                                            | llama-server belum siap              | Baca `backend/llama_server_p3.log`                                            |
