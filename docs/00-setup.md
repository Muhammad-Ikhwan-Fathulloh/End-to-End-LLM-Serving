# 00. Setup Bersama (berlaku untuk P1–P7)

Dokumen ini berisi langkah yang sama untuk semua modul. Selesaikan sekali, lalu lanjut ke panduan modul masing-masing.

- [P1 – Basic LLM](P1-basic-llm.md)
- [P2 – Saka-NLP Optimization](P2-saka-nlp-optimization.md)
- [P3 – Semantic Cache (pgvector)](P3-semantic-cache-pgvector.md)
- [P4 – Feedback Loop (pgvector)](P4-feedback-loop-pgvector.md)
- [P5 – RAG with FAISS](P5-rag-faiss.md)
- [P6 – RAG with pgvector](P6-rag-pgvector.md)
- [P7 – Redis Cache + Metrics](P7-redis-metrics-pgvector.md)

---

## 1. Prasyarat

| Kebutuhan | Keterangan |
|-----------|------------|
| Python 3.11 | Cek dengan `python --version` |
| Docker Desktop | Dibutuhkan untuk P3, P4, P6, P7 (PostgreSQL + pgvector, Redis) |
| `backend/bin/llama-server.exe` | Sudah ada di repo |
| File model GGUF | Letakkan di folder `models/` di root proyek |

Contoh model yang dipakai di konfigurasi default: `qwen2.5-0.5b-instruct-q4_k_m.gguf`.

---

## 2. Install Dependensi Python

Dari folder `backend/`:

```bash
cd backend
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
pip install faiss-cpu
```

- `requirements.txt` berisi `fastapi`, `uvicorn`, `httpx`, `sentence-transformers`, `psycopg2-binary`, `pgvector`, `saka-nlp`, `redis`, dan lainnya.
- `faiss-cpu` **wajib** untuk P5 dan memang tidak ada di `requirements.txt` (baris itu dikomentari).
- Pemasangan pertama akan mengunduh model embedding `all-MiniLM-L6-v2` (butuh internet sekali).

---

## 3. Konfigurasi `.env`

```bash
cd backend
cp .env.example .env
```

Variabel yang dipakai modul-modul:

| Variabel | Default di kode | Dipakai oleh | Arti |
|----------|-----------------|--------------|------|
| `LLM_MODEL_GGUF` | `qwen2.5-0.5b-instruct-q4_k_m.gguf` | semua | Nama file model di `models/` |
| `LLAMA_PORT` | 8081 (P1) … 8087 (P7) | semua | Port llama-server, berbeda per modul |
| `LLAMA_CTX` | `2048` | semua | Ukuran konteks |
| `LLAMA_NGL` | `0` | semua | Jumlah layer di GPU (0 = CPU) |
| `LLAMA_THREADS` | jumlah core − 1 | semua | Thread CPU |
| `DB_CONFIG` | `dbname=mydatabase user=user password=password host=localhost port=5432` | P3, P4, P6, P7 | Koneksi PostgreSQL |
| `REDIS_URL` | `redis://localhost:6379/0` | P7 | Koneksi Redis |

> **Perhatian port:** `.env.example` menulis `LLAMA_PORT=8080`. Nilai itu akan dipakai *semua* modul kalau `.env` aktif. Untuk menjalankan satu modul dengan port konvensinya, set variabel di terminal sebelum menjalankan (lihat bagian 6). Variabel environment yang sudah ada akan menang atas `.env`, karena `load_dotenv` tidak menimpanya.

---

## 4. Menjalankan PostgreSQL dan Redis (Docker)

Dari folder root proyek (`End-to-End LLM Serving/`):

```bash
docker compose up -d
docker compose ps
```

| Container | Port | Dipakai oleh |
|-----------|------|--------------|
| `pgvector_db` (PostgreSQL 16 + pgvector) | 5432 | P3, P4, P6, P7 |
| `pgweb_ui` (UI database) | 8081 | pengecekan manual di <http://localhost:8081> |
| `redis_cache` | 6379 | P7 |

Tunggu sampai `pgvector_db` berstatus `healthy`. Uji koneksi:

```bash
docker exec pgvector_db psql -U user -d mydatabase -c "SELECT 1;"
docker exec redis_cache redis-cli ping
```

Hentikan dengan `docker compose down` (data tetap). `docker compose down -v` juga menghapus data.

---

## 5. Port per Modul

Setiap modul menjalankan **llama-server-nya sendiri** di port `LLAMA_PORT`. Karena itu:

| Modul | Port API (uvicorn) | Port llama-server (default) | Perlu Docker? |
|-------|-------------------|------------------------------|---------------|
| P1 | 8001 | 8081 | Tidak |
| P2 | 8002 | 8082 | Tidak |
| P3 | 8003 | 8083 | Ya (pgvector) |
| P4 | 8004 | 8084 | Ya (pgvector) |
| P5 | 8005 | 8085 | Tidak |
| P6 | 8006 | 8086 | Ya (pgvector) |
| P7 | 8007 | 8087 | Ya (pgvector + Redis) |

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

## 8. Troubleshooting Umum

| Gejala | Penyebab | Solusi |
|--------|----------|--------|
| `llama-server tidak ditemukan` | `backend/bin/llama-server.exe` hilang | Pastikan file ada |
| `Model GGUF tidak ditemukan` | Nama file tidak cocok | Cek `models/` dan `LLM_MODEL_GGUF` |
| `llama-server tidak siap setelah 60 detik` | Model besar / CPU lambat | Naikkan `LLAMA_READY_TIMEOUT`, atau pakai model lebih kecil |
| `/chat` 503 "Model backend belum siap" | llama-server gagal start | Cek `/health` dan file `llama_server_pX.log` |
| `DB connection error` | Docker belum jalan / `DB_CONFIG` salah | Jalankan `docker compose up -d` |
| `address already in use` | Port sudah dipakai | Hentikan modul lain atau ganti port |
