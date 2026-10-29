# P7: Redis Cache, Metrik Online/Offline, dan pgvector Similarity

Panduan ini menjelaskan modul `backend/p7_redis_metrics.py` langkah demi langkah: dari instalasi Docker, konfigurasi, menjalankan server, sampai memahami bagaimana pgvector mencari jawaban yang mirip.

---

## 1. Gambaran Umum

P7 menggabungkan tiga lapis:

| Lapis | Teknologi | Fungsi |
|-------|-----------|--------|
| Cache exact-match | **Redis** | Pertanyaan yang sama persis langsung dijawab dari memori (ms) |
| Cache semantik | **pgvector** (PostgreSQL) | Pertanyaan yang *maknanya* mirip dijawab dari jawaban lama |
| Log permanen | **PostgreSQL** (`request_logs`) | Dasar metrik offline dan feedback |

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

| Container | Image | Port host | Fungsi |
|-----------|-------|-----------|--------|
| `pgvector_db` | `pgvector/pgvector:pg16-trixie` | 5432 | PostgreSQL + extension vector |
| `pgweb_ui` | `sosedoff/pgweb` | 8081 | UI web untuk melihat tabel |
| `redis_cache` | `redis:7-alpine` | 6379 | Cache & counter metrik |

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

| Variabel | Arti |
|----------|------|
| `REDIS_URL` | Alamat Redis. `/0` = nomor database Redis ke-0 |
| `CACHE_TTL` | Lama jawaban disimpan di Redis, dalam detik (3600 = 1 jam) |
| `SEMANTIC_THRESHOLD` | Ambang cosine similarity untuk menganggap dua pertanyaan "sama" |
| `LLAMA_PORT` | Port llama-server. Konvensi: P1=8081, … P6=8086, **P7=8087** |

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

## 5. Memahami Kode, Bagian demi Bagian

### 5.1 Cache exact-match di Redis
```python
def make_cache_key(message, temperature, max_tokens):
    raw = f"{message.strip().lower()}|{temperature}|{max_tokens}"
    return "p7:cache:" + hashlib.sha256(raw.encode("utf-8")).hexdigest()
```
- Prompt dinormalisasi (dipangkas dan huruf kecil) lalu digabung dengan parameter, kemudian di-hash SHA-256 agar kunci berukuran tetap dan aman.
- Parameter ikut masuk kunci karena `temperature` berbeda bisa menghasilkan jawaban berbeda.
- Disimpan dengan `SET key value EX 3600`: `SET` dan TTL dalam satu perintah atomik, jadi kunci tidak pernah tersimpan tanpa kedaluwarsa.

Contoh isi Redis setelah pengujian:
```text
$ docker exec redis_cache redis-cli ttl p7:cache:5a27535d...
(integer) 3500
```
TTL menurun otomatis, artinya kunci akan hilang sendiri setelah 1 jam.

### 5.2 Metrik online (Redis)
```python
pipe = redis_client.pipeline()
pipe.hincrby("p7:metrics", "requests_total", 1)
pipe.hincrby("p7:metrics", f"source_{source}", 1)
pipe.lpush("p7:latency_ms", round(latency_ms, 2))
pipe.ltrim("p7:latency_ms", 0, 499)
pipe.execute()
```
- **Counter** di HASH `p7:metrics`: `requests_total`, `source_redis`, `source_semantic`, `source_llm`.
- **Jendela geser latency** di LIST `p7:latency_ms`: hanya 500 sampel terakhir (`LTRIM`). Dari sini dihitung rata-rata, p50, dan p95.
- `pipeline()` mengirim beberapa perintah dalam satu round-trip sehingga overhead-nya kecil.

Lihat isinya langsung:
```bash
docker exec redis_cache redis-cli hgetall p7:metrics
```

### 5.3 Metrik offline (PostgreSQL)
Setiap request ditulis ke `request_logs`:
```sql
CREATE TABLE request_logs (
  id BIGSERIAL PRIMARY KEY,
  created_at TIMESTAMPTZ DEFAULT now(),
  prompt TEXT, response TEXT,
  source TEXT,          -- 'redis' | 'semantic' | 'llm'
  similarity REAL,      -- hanya untuk source = 'semantic'
  latency_ms REAL,
  feedback BOOLEAN      -- NULL sampai user memberi like/dislike
);
```

Metrik offline dihitung ulang dari tabel ini setiap kali `/metrics/offline` dipanggil, dengan agregasi `FILTER`:
```sql
SELECT
  COUNT(*),
  COUNT(*) FILTER (WHERE source = 'redis'),
  COUNT(*) FILTER (WHERE source = 'semantic'),
  AVG(latency_ms) FILTER (WHERE source = 'llm'),
  percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms),
  AVG(similarity) FILTER (WHERE source = 'semantic'),
  COUNT(feedback), COUNT(*) FILTER (WHERE feedback)
FROM request_logs
WHERE created_at >= now() - make_interval(days => 7);
```

**Perbedaan online vs offline:**

| Aspek | Online | Offline |
|-------|--------|---------|
| Sumber data | Redis | PostgreSQL (`request_logs`) |
| Kapan dihitung | Saat request masuk | Saat endpoint dipanggil / batch |
| Kecepatan | Sangat cepat | Lebih lambat, tapi lengkap |
| Bertahan restart? | Ya (AOF), tapi bisa di-reset | Ya, permanen |
| Contoh | hit rate, p95 terkini | like ratio, tren harian, estimasi penghematan |

### 5.4 pgvector: similarity antar vektor

#### Apa itu embedding?
Model `all-MiniLM-L6-v2` mengubah teks menjadi vektor 384 angka. Teks dengan makna mirip akan menghasilkan vektor yang berdekatan arahnya.

#### Apa itu pgvector?
Extension PostgreSQL yang menambahkan:
- Tipe data `vector(384)`
- Operator jarak, misalnya `<=>` (cosine distance), `<->` (L2), `<#>` (inner product)
- Index approximate nearest neighbor: **HNSW** (dipakai di P7) atau IVFFlat

#### Cosine distance vs cosine similarity
Pgvector memberi **jarak** (`<=>`), sedangkan kita butuh **kemiripan**:

```
distance   = embedding <=> query        -- 0 = identik, 2 = berlawanan
similarity = 1 - distance               -- 1.0 = identik
```

Di kode:
```sql
SELECT response, 1 - (embedding <=> %s) AS similarity
FROM llm_cache
ORDER BY embedding <=> %s      -- urut dari jarak terkecil = paling mirip
LIMIT 1;                       -- ambil satu tetangga terdekat
```

`ORDER BY` memakai operator yang sama dengan index, sehingga HNSW bisa dipakai. Hasilnya: pencarian tetap cepat walaupun data sudah jutaan baris.

#### Index HNSW
```sql
CREATE INDEX llm_cache_embedding_idx
ON llm_cache USING hnsw (embedding vector_cosine_ops);
```
- `vector_cosine_ops` memberi tahu index bahwa metrik yang dipakai adalah cosine.
- HNSW adalah graf berlapis. Pencarian melompat antar titik dekat, bukan membandingkan seluruh tabel. Ini *approximate*: hampir selalu menemukan tetangga terdekat, dengan kecepatan jauh lebih tinggi.

#### Keputusan ambang (threshold)
Kode di P7:
```python
if row is not None and row[1] >= SEMANTIC_THRESHOLD:   # 0.85
    ...jawab dari cache...
```

Contoh nilai yang kami ukur dengan model `all-MiniLM-L6-v2`:

| Pertanyaan A | Pertanyaan B | Similarity | Hasil di P7 |
|--------------|--------------|-----------:|-------------|
| Apa ibu kota Indonesia? | Apa ibukota Indonesia? | **0.903** | `semantic` (hit) |
| Apa ibu kota Indonesia? | Ibukota negara Indonesia itu apa ya? | 0.807 | `llm` (miss) |
| Apa ibu kota Indonesia? | Siapa presiden pertama Indonesia? | 0.671 | `llm` (miss) |

- Threshold **terlalu rendah** (mis. 0.6): pertanyaan berbeda bisa salah dijawab dengan jawaban lama.
- Threshold **terlalu tinggi** (mis. 0.97): cache jarang kena, penghematan kecil.
- Sesuaikan lewat `SEMANTIC_THRESHOLD` setelah melihat distribusi `avg_semantic_similarity` di `/metrics/offline`.

#### Menghitung similarity sendiri
```bash
cd backend
python -c "from sentence_transformers import SentenceTransformer, util; m=SentenceTransformer('all-MiniLM-L6-v2'); print(float(util.cos_sim(m.encode('Apa ibu kota Indonesia?'), m.encode('Apa ibukota Indonesia?'))))"
```

### 5.5 Mengapa Redis dan pgvector dipakai bersama?
- **Redis** menjawab kasus *persis sama* dalam ~0.1 detik tanpa perlu embedding atau query SQL.
- **pgvector** menangkap kasus *beda kata, makna sama*, yang tidak mungkin ditangkap Redis.
- Setelah pgvector menemukan jawaban, hasilnya disimpan juga ke Redis (`redis_set`), sehingga pertanyaan yang sama persis berikutnya langsung kena Redis.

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

| Metrik | Arti | Target awal yang wajar |
|--------|------|------------------------|
| `cache_hit_rate` | Persentase request tidak perlu LLM | > 30% untuk FAQ berulang |
| `avg_llm` vs `avg_cache_hit` | Selisih ini adalah penghematan per request | cache hit jauh lebih kecil |
| `p95` | 5% request terlambat terdiri dari ini atau lebih | makin rendah makin baik |
| `estimated_time_saved_s` | Perkiraan total detik yang dihemat cache | naik seiring hit rate |
| `avg_semantic_similarity` | Rata-rata kemiripan hit semantik | tinggi tapi tidak terlalu dekat 1.0 |
| `like_ratio` | Proporsi jawaban yang disukai user | makin tinggi makin baik |

Jika `like_ratio` rendah sementara `cache_hit_rate` tinggi, itu tanda threshold terlalu longgar: jawaban lama dipakai untuk pertanyaan yang sebenarnya berbeda.

---

## 8. Troubleshooting

| Gejala | Penyebab umum | Solusi |
|--------|---------------|--------|
| `Redis tidak tersedia` saat startup | Container Redis belum jalan | `docker compose up -d`, cek `docker compose ps` |
| `redis_connected: false` | Port atau `REDIS_URL` salah | Pastikan `REDIS_URL=redis://localhost:6379/0` |
| `Database tidak tersedia` | Postgres belum healthy | Tunggu status `healthy` di `docker compose ps` |
| `extension "vector" is not available` | Image bukan pgvector | Pakai image `pgvector/pgvector:pg16-trixie` |
| `/metrics/online` 503 | Redis mati | Jalankan Redis; metrik online tidak tersedia tanpanya |
| llama-server tidak siap | Model GGUF atau `LLAMA_PORT` salah | Cek `models/` dan `backend/llama_server_p7.log` |
| Port 8087 sudah dipakai | Instance P7 lain masih jalan | Hentikan proses lama atau ganti `LLAMA_PORT` |
| Semua request `llm` terus | Threshold terlalu tinggi atau cache kosong | Turunkan `SEMANTIC_THRESHOLD` sedikit (mis. 0.80) |
| Reset metrik online | Redis di-flush | `docker exec redis_cache redis-cli del p7:metrics p7:latency_ms` |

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
