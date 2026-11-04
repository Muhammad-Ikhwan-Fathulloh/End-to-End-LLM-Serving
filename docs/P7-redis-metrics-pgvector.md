# P7: Redis Cache, Metrik Online/Offline, dan pgvector Similarity

Panduan ini menjelaskan modul `backend/p7_redis_metrics.py` langkah demi langkah: dari instalasi Docker, konfigurasi, menjalankan server, sampai memahami bagaimana pgvector mencari jawaban yang mirip.

---

## 1. Gambaran Umum

P7 menggabungkan tiga lapis:

| Lapis             | Teknologi                       | Fungsi                                                        |
| ----------------- | ------------------------------- | ------------------------------------------------------------- |
| Cache exact-match | **Redis**                       | Pertanyaan yang sama persis langsung dijawab dari memori (ms) |
| Cache semantik    | **pgvector** (PostgreSQL)       | Pertanyaan yang *maknanya* mirip dijawab dari jawaban lama    |
| Log permanen      | **PostgreSQL** (`request_logs`) | Dasar metrik offline dan feedback                             |

Alur setiap request ke `/chat`:

```
pertanyaan
   │
   ├─► Redis (kunci = SHA-256 prompt+parameter)  ── ada? ──► jawab   source = "redis"
   │
   ├─► embedding → pgvector (cosine similarity)  ── >= 0.85? ─► jawab  source = "semantic"
   │
   └─► llama-server (LLM) ──► simpan ke pgvector + Redis ──► jawab     source = "llm"
```

Setiap request juga dicatat ke `request_logs` dan dihitung ke metrik online (Redis).

---

## 2. Instalasi Docker

### 2.1 Pasang Docker Desktop (Windows)
1. Unduh dari <https://www.docker.com/products/docker-desktop/>.
2. Jalankan installer, pilih backend **WSL 2** bila diminta.
3. Restart Windows bila diminta, lalu buka Docker Desktop dan tunggu statusnya **Running**.

### 2.2 Cek instalasi
```bash
docker --version
docker compose version
docker info
```
Jika `docker info` menampilkan `Server Version`, Docker sudah berjalan.

### 2.3 Jalankan layanan dari `docker-compose.yml`
Dari folder root proyek (`End-to-End LLM Serving/`):
```bash
docker compose up -d
docker compose ps
```
Setelah perubahan P7, `docker-compose.yml` berisi tiga layanan:

| Container     | Image                           | Port host | Fungsi                        |
| ------------- | ------------------------------- | --------- | ----------------------------- |
| `pgvector_db` | `pgvector/pgvector:pg16-trixie` | 5432      | PostgreSQL + extension vector |
| `pgweb_ui`    | `sosedoff/pgweb`                | 8081      | UI web untuk melihat tabel    |
| `redis_cache` | `redis:7-alpine`                | 6379      | Cache & counter metrik        |

Redis dijalankan dengan batas memori 256 MB dan kebijakan `allkeys-lru` (kalau penuh, kunci paling lama yang dibuang), serta AOF (`--appendonly yes`) supaya data tidak hilang saat container restart.

### 2.4 Verifikasi
```bash
docker exec redis_cache redis-cli ping
```
Harus menjawab `PONG`.

```bash
docker exec pgvector_db psql -U user -d mydatabase -c "SELECT extversion FROM pg_extension WHERE extname='vector';"
```
Harus menampilkan versi extension `vector` (contoh: `0.8.3`).

Buka <http://localhost:8081> untuk melihat database lewat pgweb.

### 2.5 Mematikan layanan
```bash
docker compose down        # hentikan container, data tetap ada
docker compose down -v     # hentikan DAN hapus volume (data hilang)
```

---

## 3. Konfigurasi

### 3.1 File `backend/.env`
```bash
cd backend
cp .env.example .env
```
Bagian yang relevan untuk P7:

```ini
DB_CONFIG=dbname=mydatabase user=user password=password host=localhost port=5432
REDIS_URL=redis://localhost:6379/0
CACHE_TTL=3600
SEMANTIC_THRESHOLD=0.85
LLAMA_PORT=8087
```

| Variabel             | Arti                                                            |
| -------------------- | --------------------------------------------------------------- |
| `REDIS_URL`          | Alamat Redis. `/0` = nomor database Redis ke-0                  |
| `CACHE_TTL`          | Lama jawaban disimpan di Redis, dalam detik (3600 = 1 jam)      |
| `SEMANTIC_THRESHOLD` | Ambang cosine similarity untuk menganggap dua pertanyaan "sama" |
| `LLAMA_PORT`         | Port llama-server. Konvensi: P1=8081, … P6=8086, **P7=8087**    |

> `.env` sudah ada di `.gitignore`, jadi aman dari commit.

> Catatan: `load_dotenv` hanya mengisi variabel yang **belum** ada di environment. Kalau `LLAMA_PORT` di `.env` masih `8080`, server akan memakai 8080. Ubah nilainya ke `8087` agar sesuai konvensi.

### 3.2 Install dependensi Python
```bash
cd backend
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```
`requirements.txt` sekarang memuat `redis` (client Python untuk Redis).

### 3.3 Model GGUF
Pastikan file model ada di folder `models/`, misalnya `qwen2.5-0.5b-instruct-q4_k_m.gguf`, lalu sesuaikan `LLM_MODEL_GGUF` di `.env` bila memakai model lain.

---

## 4. Menjalankan P7

```bash
cd backend
uvicorn p7_redis_metrics:app --port 8007
```

Log startup yang benar:
```
[P7] Redis siap.
[P7] Database siap — tabel 'llm_cache' & 'request_logs' tersedia.
[P7] llama-server siap.
```

Jika `Redis tidak tersedia`, app tetap jalan tetapi tanpa cache Redis dan tanpa metrik online. Jika `Database tidak tersedia`, semantic cache dan logging dimatikan. Periksa `docker compose ps`.

Cek kesehatan:
```bash
curl http://127.0.0.1:8007/health
```
```json
{"app":"ok","llama_server_alive":true,"llama_server_ready":true,"redis_connected":true}
```

---

## 5. Alur Kode — Baris demi Baris

### 5.1 Startup: Tiga Lapis Inisialisasi

```
uvicorn p7_redis_metrics:app --port 8007
    │
    ├─ [1] embed_model = SentenceTransformer("all-MiniLM-L6-v2")  ← load SEKALI
    │
    ├─ [2] lifespan()
    │       ├─ A. init_redis()
    │       │       ├─ redis.Redis.from_url(REDIS_URL)
    │       │       ├─ redis_client.ping()    ← cek koneksi
    │       │       ├─ OK    → state["redis"] = client, log "Redis siap."
    │       │       └─ Error → state["redis"] = None, app tetap jalan (degradasi graceful)
    │       │
    │       ├─ B. init_db()
    │       │       ├─ CREATE EXTENSION IF NOT EXISTS vector
    │       │       ├─ register_vector(conn)
    │       │       ├─ CREATE TABLE llm_cache (id, prompt, response, embedding vector(384))
    │       │       ├─ CREATE INDEX hnsw ON llm_cache (embedding vector_cosine_ops)
    │       │       └─ CREATE TABLE request_logs (id, created_at, prompt, response,
    │       │                                     source, similarity, latency_ms, feedback)
    │       │
    │       └─ C. start_llama_server()   ← sama dengan P1
    └─ FastAPI siap
```

---

### 5.2 Cache Layer 1: Exact Match di Redis

```python
def make_cache_key(message, temperature, max_tokens):
    # Normalkan input sebelum hash
    raw = f"{message.strip().lower()}|{temperature}|{max_tokens}"
    # SHA-256: menghasilkan string 64 karakter tetap, aman sebagai kunci Redis
    return "p7:cache:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()

# Contoh:
# "Apa ibu kota Indonesia?" + 0.7 + 48
#   → "p7:cache:5a27535d8f3a9c..."
# "Apa ibu kota indonesia?" + 0.7 + 48  (huruf kecil setelah .lower())
#   → kunci SAMA → cache HIT
```

**Penyimpanan ke Redis:**
```python
redis_client.set(
    cache_key,           # kunci
    response_text,       # nilai (string jawaban)
    ex=CACHE_TTL         # expiry dalam detik (default 3600 = 1 jam)
)
# SET + EX dalam satu perintah atomik: kunci tidak pernah tersimpan tanpa TTL
```

**Membaca dari Redis:**
```python
cached = redis_client.get(cache_key)   # mengembalikan bytes atau None
if cached:
    response_text = cached.decode("utf-8")
    source = "redis"
    # Langsung lanjut ke: catat log, hitung metrik, kembalikan respons
    # llama-server TIDAK dipanggil!
```

---

### 5.3 Cache Layer 2: Semantic Cache di pgvector

```python
# Jika Redis miss, embed pertanyaan dan cari di pgvector:
query_vector = embed_model.encode(request.message)   # float32[384]

cur.execute(
    "SELECT response, 1 - (embedding <=> %s) AS similarity "
    "FROM llm_cache "
    "ORDER BY embedding <=> %s "   # HNSW index dipakai di sini
    "LIMIT 1",
    (query_vector, query_vector)
)
row = cur.fetchone()

# Keputusan:
if row is not None and row[1] >= SEMANTIC_THRESHOLD:   # default 0.85
    response_text = row[0]   # jawaban dari cache semantik
    similarity = row[1]      # contoh: 0.903
    source = "semantic"
    # Simpan juga ke Redis supaya hit berikutnya langsung dari Redis:
    redis_client.set(cache_key, response_text, ex=CACHE_TTL)
    # Tidak perlu panggil llama-server!
else:
    source = "llm"
    # Lanjut ke Layer 3 (panggil LLM)
```

---

### 5.4 Layer 3: Panggil LLM dan Simpan ke Dua Cache

```python
# Panggil llama-server
llm_start = time.monotonic()
resp = await client.post(LLAMA_BASE_URL + "/v1/chat/completions", json=payload)
response_text = resp.json()["choices"][0]["message"]["content"]
latency_ms = (time.monotonic() - llm_start) * 1000

# Simpan ke pgvector (semantic cache)
cur.execute(
    "INSERT INTO llm_cache (prompt, response, embedding) VALUES (%s, %s, %s)",
    (request.message, response_text, query_vector)
)
conn.commit()

# Simpan ke Redis (exact cache)
redis_client.set(cache_key, response_text, ex=CACHE_TTL)
```

**Mengapa simpan ke dua tempat?**
- pgvector: untuk query yang *maknanya serupa* di masa depan
- Redis: untuk query yang *persis sama* di masa depan (lebih cepat, ~0.1ms vs ~150ms)

---

### 5.5 Pencatatan Metrik dengan Redis Pipeline

```python
# Setelah mendapat respons (dari sumber mana pun):
pipe = redis_client.pipeline()   # kumpulkan perintah, kirim sekaligus

pipe.hincrby("p7:metrics", "requests_total", 1)     # total semua request
pipe.hincrby("p7:metrics", f"source_{source}", 1)   # source_redis / source_semantic / source_llm

pipe.lpush("p7:latency_ms", round(latency_ms, 2))   # tambah ke depan list latency
pipe.ltrim("p7:latency_ms", 0, 499)                 # jaga list max 500 item (jendela geser)

pipe.execute()   # satu round-trip ke Redis, bukan 4x
```

**Struktur data di Redis:**
```
HASH p7:metrics:
  requests_total: 42
  source_redis: 10
  source_semantic: 8
  source_llm: 24

LIST p7:latency_ms (max 500 item):
  [58.2, 62.1, 143.7, 5821.3, 148.9, ...]
  ← item terbaru ada di indeks 0
```

---

### 5.6 Logging ke PostgreSQL (`request_logs`)

```python
# Setiap request (setelah mendapat respons):
cur.execute(
    "INSERT INTO request_logs "
    "(prompt, response, source, similarity, latency_ms) "
    "VALUES (%s, %s, %s, %s, %s)",
    (request.message, response_text, source, similarity, latency_ms)
)
conn.commit()
# Kolom 'feedback' DEFAULT NULL (diisi kemudian via /feedback)
# Kolom 'created_at' DEFAULT now() (otomatis diisi DB)
```

---

### 5.7 Alur `/chat` Lengkap (Decision Tree)

```
POST /chat masuk
        │
        └── llama-server tidak ready? → 503
        │
        ▼
[A] make_cache_key(message, temperature, max_tokens)
        │
        ▼
[B] Redis GET cache_key
        ├─ HIT  → source="redis", latency ≍ 1ms
        └─ MISS → lanjut ke C
        │
        ▼
[C] embed(message) → query_vector[384]
        │
        ▼
[D] pgvector: SELECT ... ORDER BY embedding <=> query_vector LIMIT 1
        ├─ similarity >= 0.85 → source="semantic", latency ≍ 150ms
        │                        + simpan ke Redis
        └─ similarity < 0.85  → lanjut ke E
        │
        ▼
[E] llama-server POST /v1/chat/completions
        │  (ini yang paling lambat: 3–10 detik di CPU)
        ▼
    simpan ke pgvector + Redis
    source="llm", latency ≍ 5000ms
        │
        ▼ [Selalu terjadi, untuk semua source]
[F] request_logs INSERT (prompt, response, source, latency_ms)
[G] Redis pipeline: HINCRBY metrics, LPUSH latency
[H] return {response, source, request_id, similarity?, latency_ms}
```

---

### 5.8 Endpoint `/metrics/online` — Baca dari Redis

```python
@app.get("/metrics/online")
async def metrics_online():
    # Baca semua field HASH p7:metrics sekaligus
    raw = redis_client.hgetall("p7:metrics")
    requests_total = int(raw.get(b"requests_total", 0))
    source_redis   = int(raw.get(b"source_redis", 0))
    source_semantic= int(raw.get(b"source_semantic", 0))
    source_llm     = int(raw.get(b"source_llm", 0))

    # Baca window latency (500 sampel terakhir)
    raw_latencies = redis_client.lrange("p7:latency_ms", 0, -1)  # ambil semua
    latencies = [float(v) for v in raw_latencies]

    # Hitung percentile dari list
    p50 = sorted(latencies)[len(latencies) // 2] if latencies else 0
    p95 = sorted(latencies)[int(len(latencies) * 0.95)] if latencies else 0

    cache_hit_rate = (source_redis + source_semantic) / requests_total if requests_total else 0

    return {
        "requests_total": requests_total,
        "by_source": {"redis": source_redis, "semantic": source_semantic, "llm": source_llm},
        "cache_hit_rate": round(cache_hit_rate, 3),
        "latency_ms": {"avg": round(sum(latencies)/len(latencies),2), "p50": p50, "p95": p95},
    }
```

---

### 5.9 Endpoint `/metrics/offline` — Baca dari PostgreSQL

```python
# Query aggregasi dari request_logs (7 hari terakhir by default)
cur.execute("""
    SELECT
        COUNT(*)                                             AS total,
        COUNT(*) FILTER (WHERE source = 'redis')             AS redis_hits,
        COUNT(*) FILTER (WHERE source = 'semantic')          AS semantic_hits,
        AVG(latency_ms) FILTER (WHERE source = 'llm')        AS avg_llm_latency,
        percentile_cont(0.95) WITHIN GROUP
            (ORDER BY latency_ms)                            AS p95_latency,
        AVG(similarity) FILTER (WHERE source = 'semantic')   AS avg_similarity,
        COUNT(feedback)                                      AS rated_count,
        COUNT(*) FILTER (WHERE feedback = true)              AS likes
    FROM request_logs
    WHERE created_at >= now() - make_interval(days => %s)
""", (days,))
```

**Perbedaan metrik online vs offline:**

|              | Online (Redis)      | Offline (PostgreSQL)          |
| ------------ | ------------------- | ----------------------------- |
| Kecepatan    | ~1ms                | ~10–100ms                     |
| Retensi      | Sampai TTL / flush  | Permanen                      |
| Granularitas | Aggregate saja      | Per-row, bisa filter dan join |
| Cocok untuk  | Dashboard real-time | Analisis, laporan, audit      |

---

## 6. Menguji Endpoint Step by Step

Jalankan berurutan di terminal (Git Bash / PowerShell / CMD dengan curl).

**Langkah 1 – Miss (harus dijawab LLM)**
```bash
curl -X POST http://127.0.0.1:8007/chat -H "Content-Type: application/json" \
  -d "{\"message\":\"Apa ibu kota Indonesia?\",\"max_tokens\":48}"
```
Ambil `request_id` dari respons. Di pengujian kami: `"source":"llm"`, `latency_ms` sekitar 6000.

**Langkah 2 – Exact match (harus dari Redis)**
Ulangi perintah yang sama persis.
Hasil: `"source":"redis"`, `latency_ms` sekitar 60.

**Langkah 3 – Semantic match (harus dari pgvector)**
```bash
curl -X POST http://127.0.0.1:8007/chat -H "Content-Type: application/json" \
  -d "{\"message\":\"Apa ibukota Indonesia?\",\"max_tokens\":48}"
```
Hasil: `"source":"semantic"`, `"similarity":0.903`, `latency_ms` sekitar 150.

**Langkah 4 – Beri feedback**
```bash
curl -X POST http://127.0.0.1:8007/feedback -H "Content-Type: application/json" \
  -d "{\"request_id\":1,\"is_like\":true}"
```

**Langkah 5 – Metrik online**
```bash
curl http://127.0.0.1:8007/metrics/online
```
Contoh hasil:
```json
{"requests_total":4,"by_source":{"redis":1,"semantic":1,"llm":2},"cache_hit_rate":0.5,
 "latency_ms":{"window_size":4,"avg":2858.6,"p50":4943.68,"p95":6274.7}}
```

**Langkah 6 – Metrik offline**
```bash
curl "http://127.0.0.1:8007/metrics/offline?days=7"
```
Contoh hasil (dipersingkat):
```json
{"requests_total":4,"cache_hit_rate":0.5,
 "latency_ms":{"avg_llm":5609.19,"avg_cache_hit":108.01,"p95":6075.05},
 "estimated_time_saved_s":11.0,"avg_semantic_similarity":0.9031,
 "feedback":{"rated":1,"likes":1,"like_ratio":1.0},
 "daily":[{"day":"2026-10-29","requests":4,"hit_rate":0.5}]}
```

**Langkah 7 – Cek data langsung**
- Redis: `docker exec redis_cache redis-cli --scan --pattern 'p7:*'`
- PostgreSQL: buka <http://localhost:8081> lalu jalankan
  ```sql
  SELECT id, source, similarity, latency_ms, feedback FROM request_logs ORDER BY id;
  ```

---

## 7. Membaca Metrik: Contoh Interpretasi

| Metrik                       | Arti                                             | Target awal yang wajar              |
| ---------------------------- | ------------------------------------------------ | ----------------------------------- |
| `cache_hit_rate`             | Persentase request tidak perlu LLM               | > 30% untuk FAQ berulang            |
| `avg_llm` vs `avg_cache_hit` | Selisih ini adalah penghematan per request       | cache hit jauh lebih kecil          |
| `p95`                        | 5% request terlambat terdiri dari ini atau lebih | makin rendah makin baik             |
| `estimated_time_saved_s`     | Perkiraan total detik yang dihemat cache         | naik seiring hit rate               |
| `avg_semantic_similarity`    | Rata-rata kemiripan hit semantik                 | tinggi tapi tidak terlalu dekat 1.0 |
| `like_ratio`                 | Proporsi jawaban yang disukai user               | makin tinggi makin baik             |

Jika `like_ratio` rendah sementara `cache_hit_rate` tinggi, itu tanda threshold terlalu longgar: jawaban lama dipakai untuk pertanyaan yang sebenarnya berbeda.

---

## 8. Troubleshooting

| Gejala                                | Penyebab umum                              | Solusi                                                           |
| ------------------------------------- | ------------------------------------------ | ---------------------------------------------------------------- |
| `Redis tidak tersedia` saat startup   | Container Redis belum jalan                | `docker compose up -d`, cek `docker compose ps`                  |
| `redis_connected: false`              | Port atau `REDIS_URL` salah                | Pastikan `REDIS_URL=redis://localhost:6379/0`                    |
| `Database tidak tersedia`             | Postgres belum healthy                     | Tunggu status `healthy` di `docker compose ps`                   |
| `extension "vector" is not available` | Image bukan pgvector                       | Pakai image `pgvector/pgvector:pg16-trixie`                      |
| `/metrics/online` 503                 | Redis mati                                 | Jalankan Redis; metrik online tidak tersedia tanpanya            |
| llama-server tidak siap               | Model GGUF atau `LLAMA_PORT` salah         | Cek `models/` dan `backend/llama_server_p7.log`                  |
| Port 8087 sudah dipakai               | Instance P7 lain masih jalan               | Hentikan proses lama atau ganti `LLAMA_PORT`                     |
| Semua request `llm` terus             | Threshold terlalu tinggi atau cache kosong | Turunkan `SEMANTIC_THRESHOLD` sedikit (mis. 0.80)                |
| Reset metrik online                   | Redis di-flush                             | `docker exec redis_cache redis-cli del p7:metrics p7:latency_ms` |

---

## 9. Ringkasan Perintah

```bash
# 1. Docker: jalankan Postgres (pgvector), pgweb, dan Redis
docker compose up -d

# 2. Konfigurasi
cd backend
cp .env.example .env

# 3. Dependensi
pip install -r requirements.txt

# 4. Jalankan P7
uvicorn p7_redis_metrics:app --port 8007

# 5. Tes
curl http://127.0.0.1:8007/health
```
