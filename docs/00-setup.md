# 00. Setup Bersama (berlaku untuk P1–P7)

Dokumen ini berisi langkah yang sama untuk semua modul. Selesaikan sekali, lalu lanjut ke panduan modul masing-masing.

- [P1 – Basic LLM](P1-basic-llm.md)
- [P2 – Saka-NLP Optimization](P2-saka-nlp-optimization.md)
- [P3 – Semantic Cache (pgvector)](P3-semantic-cache-pgvector.md)
- [P4 – Feedback Loop (pgvector)](P4-feedback-loop-pgvector.md)
- [P5 – RAG with DuckDB](P5-rag-duckdb.md)
- [P6 – RAG with pgvector](P6-rag-pgvector.md)
- [P7 – Redis Cache + Metrics](P7-redis-metrics-pgvector.md)

---

## 1. Prasyarat

| Kebutuhan                      | Keterangan                                                     |
| ------------------------------ | -------------------------------------------------------------- |
| Python 3.11                    | Cek dengan `python --version`                                  |
| Docker Desktop                 | Dibutuhkan untuk P3, P4, P6, P7 (PostgreSQL + pgvector, Redis) |
| `backend/bin/llama-server.exe` | Sudah ada di repo                                              |
| File model GGUF                | Letakkan di folder `models/` di root proyek                    |

Contoh model yang dipakai di konfigurasi default: `qwen2.5-0.5b-instruct-q4_k_m.gguf`.

---

## 2. Install Dependensi Python

Dari folder `backend/`:

```bash
cd backend
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

- `requirements.txt` berisi `fastapi`, `uvicorn`, `httpx`, `sentence-transformers`, `duckdb` (P5), `psycopg2-binary`, `pgvector`, `saka-nlp`, `redis`, dan lainnya.
- Tidak perlu install library tambahan untuk P5. DuckDB sudah ada di `requirements.txt`.
- Pemasangan pertama akan mengunduh model embedding `all-MiniLM-L6-v2` (butuh internet sekali).

---

## 3. Konfigurasi `.env`

```bash
cd backend
cp .env.example .env
```

Variabel yang dipakai modul-modul:

| Variabel         | Default di kode                                                          | Dipakai oleh   | Arti                                 |
| ---------------- | ------------------------------------------------------------------------ | -------------- | ------------------------------------ |
| `LLM_MODEL_GGUF` | `qwen2.5-0.5b-instruct-q4_k_m.gguf`                                      | semua          | Nama file model di `models/`         |
| `LLAMA_PORT`     | 8081 (P1) … 8087 (P7)                                                    | semua          | Port llama-server, berbeda per modul |
| `LLAMA_CTX`      | `2048`                                                                   | semua          | Ukuran konteks                       |
| `LLAMA_NGL`      | `0`                                                                      | semua          | Jumlah layer di GPU (0 = CPU)        |
| `LLAMA_THREADS`  | jumlah core − 1                                                          | semua          | Thread CPU                           |
| `DB_CONFIG`      | `dbname=mydatabase user=user password=password host=localhost port=5432` | P3, P4, P6, P7 | Koneksi PostgreSQL                   |
| `REDIS_URL`      | `redis://localhost:6379/0`                                               | P7             | Koneksi Redis                        |

> **Perhatian port:** `.env.example` menulis `LLAMA_PORT=8080`. Nilai itu akan dipakai *semua* modul kalau `.env` aktif. Untuk menjalankan satu modul dengan port konvensinya, set variabel di terminal sebelum menjalankan (lihat bagian 6). Variabel environment yang sudah ada akan menang atas `.env`, karena `load_dotenv` tidak menimpanya.

---

## 4. Menjalankan PostgreSQL dan Redis (Docker)

Dari folder root proyek (`End-to-End LLM Serving/`):

```bash
docker compose up -d
docker compose ps
```

| Container                                | Port | Dipakai oleh                                 |
| ---------------------------------------- | ---- | -------------------------------------------- |
| `pgvector_db` (PostgreSQL 16 + pgvector) | 5432 | P3, P4, P6, P7                               |
| `pgweb_ui` (UI database)                 | 8081 | pengecekan manual di <http://localhost:8081> |
| `redis_cache`                            | 6379 | P7                                           |

Tunggu sampai `pgvector_db` berstatus `healthy`. Uji koneksi:

```bash
docker exec pgvector_db psql -U user -d mydatabase -c "SELECT 1;"
docker exec redis_cache redis-cli ping
```

Hentikan dengan `docker compose down` (data tetap). `docker compose down -v` juga menghapus data.

---

## 5. Port per Modul

Setiap modul menjalankan **llama-server-nya sendiri** di port `LLAMA_PORT`. Karena itu:

| Modul | Port API (uvicorn) | Port llama-server (default) | Perlu Docker?         |
| ----- | ------------------ | --------------------------- | --------------------- |
| P1    | 8001               | 8081                        | Tidak                 |
| P2    | 8002               | 8082                        | Tidak                 |
| P3    | 8003               | 8083                        | Ya (pgvector)         |
| P4    | 8004               | 8084                        | Ya (pgvector)         |
| P5    | 8005               | 8085                        | Tidak                 |
| P6    | 8006               | 8086                        | Ya (pgvector)         |
| P7    | 8007               | 8087                        | Ya (pgvector + Redis) |

**Aturan praktis:** jalankan **satu modul dalam satu waktu**, atau beri `LLAMA_PORT` yang berbeda untuk setiap modul. Dua modul yang sama-sama memakai port llama-server yang sama akan saling bentrok.

---

## 6. Menjalankan Modul

Pola umum (ganti nama file dan port sesuai tabel di atas):

```bash
cd backend
venv\Scripts\activate
uvicorn p1_basic_llm:app --port 8001
```

Untuk memakai port llama-server konvensi tanpa mengubah `.env`, set variabel di terminal yang sama (PowerShell):

```powershell
$env:LLAMA_PORT="8081"
uvicorn p1_basic_llm:app --port 8001
```

Hentikan dengan **Ctrl+C**. Shutdown modul ikut mematikan llama-server-nya.

Saat startup, perhatikan log:
- `llama-server siap.` → model sudah dimuat, endpoint `/chat` siap.
- `ERROR saat startup llama-server` → app tetap naik, tetapi `/chat` mengembalikan 503. Baca `backend/llama_server_pX.log` untuk penyebabnya.

---

## 7. Cara Memanggil API

- **PowerShell:** `curl` adalah alias `Invoke-WebRequest`. Gunakan `curl.exe` agar contoh di docs berjalan.
- **Git Bash / CMD:** contoh `curl` di docs bisa langsung dipakai.

Uji cepat (ganti port sesuai modul):

```bash
curl http://127.0.0.1:8001/health
```

Contoh respons:
```json
{"app":"ok","llama_server_alive":true,"llama_server_ready":true}
```

Gunakan `127.0.0.1` bukan `localhost` (sudah dijelaskan di komentar kode: di Windows, `localhost` kadang resolve ke IPv6).

---

## 8. Cek pgvector dan Redis via Terminal Docker

### 8.1 Masuk ke Container

```bash
# Masuk ke shell PostgreSQL (pgvector)
docker exec -it pgvector_db psql -U user -d mydatabase

# Masuk ke shell Redis CLI
docker exec -it redis_cache redis-cli
```

---

### 8.2 Cek pgvector

#### ✅ Cek extension vector aktif
```bash
docker exec pgvector_db psql -U user -d mydatabase -c \
  "SELECT extname, extversion FROM pg_extension WHERE extname = 'vector';"
```
Output yang diharapkan:
```
 extname | extversion
---------+------------
 vector  | 0.8.0
```

#### ✅ Cek tabel yang ada
```bash
docker exec pgvector_db psql -U user -d mydatabase -c "\dt"
```
Output setelah menjalankan beberapa modul:
```
          List of relations
 Schema |     Name      | Type  | Owner
--------+---------------+-------+-------
 public | documents     | table | user    ← P6
 public | interactions  | table | user    ← P4
 public | llm_cache     | table | user    ← P7
 public | request_logs  | table | user    ← P7
 public | semantic_cache| table | user    ← P3
```

#### ✅ Cek isi tabel dokumen (P6)
```bash
docker exec pgvector_db psql -U user -d mydatabase -c \
  "SELECT id, LEFT(content, 60) AS content FROM documents ORDER BY id;"
```

#### ✅ Cek jumlah baris di semua tabel sekaligus
```bash
docker exec pgvector_db psql -U user -d mydatabase -c "
SELECT
  relname AS tabel,
  n_live_tup AS jumlah_baris
FROM pg_stat_user_tables
ORDER BY relname;
"
```

#### ✅ Cek embedding tersimpan (vektor tidak kosong)
```bash
docker exec pgvector_db psql -U user -d mydatabase -c \
  "SELECT id, LEFT(content,40), vector_dims(embedding) AS dimensi FROM documents LIMIT 5;"
```
`vector_dims` harus mengembalikan `384` untuk model `all-MiniLM-L6-v2`.

#### ✅ Uji operator cosine distance `<=>` secara manual
```bash
docker exec pgvector_db psql -U user -d mydatabase -c "
SELECT '[1,0,0]'::vector <=> '[0,1,0]'::vector AS cosine_distance;
"
```
Output: `1` (jarak = 1, berarti dua vektor tegak lurus / tidak mirip).

```bash
docker exec pgvector_db psql -U user -d mydatabase -c "
SELECT '[1,0,0]'::vector <=> '[1,0,0]'::vector AS cosine_distance;
"
```
Output: `0` (jarak = 0, berarti identik).

#### ✅ Cek index HNSW (P7)
```bash
docker exec pgvector_db psql -U user -d mydatabase -c \
  "SELECT indexname, indexdef FROM pg_indexes WHERE tablename = 'llm_cache';"
```
Output yang diharapkan:
```
          indexname           |                   indexdef
------------------------------+----------------------------------------------
 llm_cache_embedding_idx      | CREATE INDEX ... USING hnsw (embedding ...)
```

#### ✅ Cek feedback di tabel interactions (P4)
```bash
docker exec pgvector_db psql -U user -d mydatabase -c "
SELECT
  COUNT(*) AS total,
  COUNT(*) FILTER (WHERE feedback = true)  AS likes,
  COUNT(*) FILTER (WHERE feedback = false) AS dislikes,
  COUNT(*) FILTER (WHERE feedback IS NULL) AS belum_dinilai
FROM interactions;
"
```

#### 🗑️ Reset tabel (hati-hati: data hilang)
```bash
# Hapus semua dokumen di P6
docker exec pgvector_db psql -U user -d mydatabase -c "DELETE FROM documents;"

# Hapus semua cache semantik di P3
docker exec pgvector_db psql -U user -d mydatabase -c "DELETE FROM semantic_cache;"

# Drop seluruh tabel (perlu restart server agar dibuat ulang)
docker exec pgvector_db psql -U user -d mydatabase -c "DROP TABLE IF EXISTS documents CASCADE;"
```

---

### 8.3 Cek Redis

#### ✅ Ping — pastikan Redis hidup
```bash
docker exec redis_cache redis-cli ping
# Output: PONG
```

#### ✅ Info server Redis
```bash
docker exec redis_cache redis-cli info server | grep -E "redis_version|uptime|os"
```

#### ✅ Lihat semua kunci yang ada
```bash
docker exec redis_cache redis-cli --scan --pattern "*"
```
Atau dengan pattern khusus P7:
```bash
docker exec redis_cache redis-cli --scan --pattern "p7:*"
```

#### ✅ Cek metrik online P7
```bash
docker exec redis_cache redis-cli hgetall p7:metrics
```
Output contoh:
```
1) "requests_total"
2) "42"
3) "source_redis"
4) "10"
5) "source_semantic"
6) "8"
7) "source_llm"
8) "24"
```

#### ✅ Cek window latency (500 sampel terakhir)
```bash
# Lihat 10 sampel latency terakhir (ms)
docker exec redis_cache redis-cli lrange p7:latency_ms 0 9
```

#### ✅ Cek TTL kunci cache
```bash
# Ganti <hash> dengan 64 karakter hash dari kunci cache
docker exec redis_cache redis-cli ttl "p7:cache:<hash>"
# Output: sisa detik hingga kedaluwarsa (misal: 3421)
# Output -2: kunci tidak ada
# Output -1: kunci ada tapi tidak punya TTL (tidak seharusnya terjadi)
```

#### ✅ Cek ukuran memory Redis
```bash
docker exec redis_cache redis-cli info memory | grep -E "used_memory_human|maxmemory_human"
```

#### ✅ Monitor perintah Redis secara real-time
```bash
docker exec redis_cache redis-cli monitor
# Ctrl+C untuk berhenti
# Berguna saat debugging: tampilkan setiap perintah yang masuk ke Redis
```

#### 🗑️ Reset data Redis
```bash
# Hapus hanya metrik P7
docker exec redis_cache redis-cli del p7:metrics p7:latency_ms

# Hapus semua kunci cache P7 (jalankan dari shell)
docker exec redis_cache redis-cli --scan --pattern "p7:cache:*" | xargs docker exec redis_cache redis-cli del

# Reset SEMUA data Redis (hati-hati!)
docker exec redis_cache redis-cli flushall
```

---

### 8.4 Ringkasan Perintah Cepat

```bash
# --- STATUS UMUM ---
docker compose ps                          # status semua container

# --- PGVECTOR ---
docker exec pgvector_db psql -U user -d mydatabase -c "SELECT extname, extversion FROM pg_extension WHERE extname='vector';"
docker exec pgvector_db psql -U user -d mydatabase -c "\dt"
docker exec pgvector_db psql -U user -d mydatabase -c "SELECT id, LEFT(content,50) FROM documents;"
docker exec pgvector_db psql -U user -d mydatabase -c "SELECT '[1,0,0]'::vector <=> '[0,1,0]'::vector;"

# --- REDIS ---
docker exec redis_cache redis-cli ping
docker exec redis_cache redis-cli hgetall p7:metrics
docker exec redis_cache redis-cli --scan --pattern "p7:*"
docker exec redis_cache redis-cli info memory | grep used_memory_human
```

---

## 9. Troubleshooting Umum

| Gejala                                     | Penyebab                               | Solusi                                                      |
| ------------------------------------------ | -------------------------------------- | ----------------------------------------------------------- |
| `llama-server tidak ditemukan`             | `backend/bin/llama-server.exe` hilang  | Pastikan file ada                                           |
| `Model GGUF tidak ditemukan`               | Nama file tidak cocok                  | Cek `models/` dan `LLM_MODEL_GGUF`                          |
| `llama-server tidak siap setelah 60 detik` | Model besar / CPU lambat               | Naikkan `LLAMA_READY_TIMEOUT`, atau pakai model lebih kecil |
| `/chat` 503 "Model backend belum siap"     | llama-server gagal start               | Cek `/health` dan file `llama_server_pX.log`                |
| `DB connection error`                      | Docker belum jalan / `DB_CONFIG` salah | Jalankan `docker compose up -d`                             |
| `address already in use`                   | Port sudah dipakai                     | Hentikan modul lain atau ganti port                         |
