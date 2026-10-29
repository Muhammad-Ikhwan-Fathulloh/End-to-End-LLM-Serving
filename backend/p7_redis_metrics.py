"""
P7: Redis Cache + Online/Offline Metrics + pgvector Similarity
===============================================================
Tiga lapis cache & metrik dalam satu layanan:

  1. Redis      -> cache exact-match (kunci = SHA-256 dari prompt + parameter)
                   + metrik ONLINE (counter & latency real-time)
  2. pgvector   -> semantic cache: cari jawaban lama yang MAKNANYA mirip
                   (cosine distance antar embedding, index HNSW)
  3. PostgreSQL -> tabel request_logs (log permanen) untuk metrik OFFLINE
                   (dihitung dari data historis)

Alur /chat:
  Redis exact hit  -> jawab (source = "redis")
    -> pgvector similarity >= SEMANTIC_THRESHOLD -> jawab (source = "semantic")
      -> llama-server (source = "llm"), lalu simpan ke pgvector & Redis

Endpoint:
  POST /chat             kirim pertanyaan
  POST /feedback         like/dislike untuk sebuah request_id
  GET  /metrics/online   metrik real-time dari Redis
  GET  /metrics/offline  metrik historis dari PostgreSQL
  GET  /health

Jalankan: uvicorn p7_redis_metrics:app --port 8007
Pastikan Docker Compose (pgvector + redis) sudah jalan.
"""

import os
import time
import hashlib
import platform
import subprocess
import asyncio
from contextlib import asynccontextmanager
from dotenv import load_dotenv

# Muat konfigurasi dari file .env
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)
load_dotenv(os.path.join(BASE_DIR, ".env"))

import httpx
import redis
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer
import psycopg2
from pgvector.psycopg2 import register_vector

# ---------------------------------------------------------------------------
# Konfigurasi — bisa di-override lewat environment variable tanpa ubah kode.
# Contoh (PowerShell): $env:CACHE_TTL="600"
# ---------------------------------------------------------------------------
MODELS_DIR = os.path.join(ROOT_DIR, "models")
BIN_DIR = os.path.join(BASE_DIR, "bin")

LLM_MODEL_GGUF = os.environ.get("LLM_MODEL_GGUF", "qwen2.5-0.5b-instruct-q4_k_m.gguf")
MODEL_PATH = os.path.join(MODELS_DIR, LLM_MODEL_GGUF)

_EXE_NAME = "llama-server.exe" if platform.system() == "Windows" else "llama-server"
LLAMA_SERVER_EXE = os.path.join(BIN_DIR, _EXE_NAME)

LLAMA_PORT = int(os.environ.get("LLAMA_PORT", "8087"))
LLAMA_CTX = os.environ.get("LLAMA_CTX", "2048")
LLAMA_NGL = os.environ.get("LLAMA_NGL", "0")
LLAMA_THREADS = os.environ.get("LLAMA_THREADS", str(max(1, (os.cpu_count() or 4) - 1)))
LLAMA_READY_TIMEOUT = int(os.environ.get("LLAMA_READY_TIMEOUT", "60"))  # detik

DB_CONFIG = os.environ.get("DB_CONFIG", "dbname=mydatabase user=user password=password host=localhost port=5432")
REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
CACHE_TTL = int(os.environ.get("CACHE_TTL", "3600"))  # detik, masa hidup cache Redis
# Ambang cosine similarity untuk semantic cache (0..1). Makin tinggi makin ketat.
SEMANTIC_THRESHOLD = float(os.environ.get("SEMANTIC_THRESHOLD", "0.85"))
LATENCY_WINDOW = 500  # jumlah sampel latency terakhir untuk p50/p95 online

# PENTING: pakai 127.0.0.1 (bukan "localhost"), lihat komentar di p1_basic_llm.py
LLAMA_BASE_URL = f"http://127.0.0.1:{LLAMA_PORT}"
LOG_PATH = os.path.join(BASE_DIR, "llama_server_p7.log")

# Nama key di Redis. Diberi prefix "p7:" supaya tidak bentrok dengan modul lain.
CACHE_KEY_PREFIX = "p7:cache:"
METRICS_HASH = "p7:metrics"            # HASH: counter (requests_total, source_*)
LATENCY_LIST = "p7:latency_ms"         # LIST: jendela latency terakhir

embed_model = SentenceTransformer("all-MiniLM-L6-v2")
redis_client: redis.Redis | None = None
state = {"process": None, "ready": False, "client": None}


def _read_log_tail(n_chars: int = 2000) -> str:
    """Baca beberapa ratus baris terakhir log llama-server untuk debugging."""
    try:
        with open(LOG_PATH, "r", errors="ignore") as f:
            return f.read()[-n_chars:]
    except OSError:
        return "(log tidak ditemukan)"


# ---------------------------------------------------------------------------
# Redis
# ---------------------------------------------------------------------------
def init_redis() -> bool:
    """Sambung ke Redis. Kalau gagal, cache & metrik online dinonaktifkan (app tetap jalan)."""
    global redis_client
    try:
        client = redis.Redis.from_url(REDIS_URL, decode_responses=True, socket_connect_timeout=2)
        client.ping()
        redis_client = client
        print("[P7] Redis siap.")
        return True
    except redis.RedisError as e:
        print(f"[P7] WARNING: Redis tidak tersedia, cache Redis dinonaktifkan: {e}")
        redis_client = None
        return False


def make_cache_key(message: str, temperature: float, max_tokens: int) -> str:
    """Kunci exact-match: prompt yang sama persis + parameter yang sama -> kunci yang sama."""
    raw = f"{message.strip().lower()}|{temperature}|{max_tokens}"
    return CACHE_KEY_PREFIX + hashlib.sha256(raw.encode("utf-8")).hexdigest()


def redis_get(key: str) -> str | None:
    if redis_client is None:
        return None
    try:
        return redis_client.get(key)
    except redis.RedisError as e:
        print(f"[P7] Redis GET error: {e}")
        return None


def redis_set(key: str, value: str) -> None:
    if redis_client is None:
        return
    try:
        redis_client.set(key, value, ex=CACHE_TTL)  # SET + TTL dalam satu perintah
    except redis.RedisError as e:
        print(f"[P7] Redis SET error: {e}")


def record_online(source: str, latency_ms: float) -> None:
    """Metrik ONLINE: tambah counter dan simpan latency ke jendela geser (LIST)."""
    if redis_client is None:
        return
    try:
        pipe = redis_client.pipeline()  # kirim beberapa perintah sekaligus = satu round-trip
        pipe.hincrby(METRICS_HASH, "requests_total", 1)
        pipe.hincrby(METRICS_HASH, f"source_{source}", 1)
        pipe.lpush(LATENCY_LIST, round(latency_ms, 2))
        pipe.ltrim(LATENCY_LIST, 0, LATENCY_WINDOW - 1)  # buang sampel lama
        pipe.execute()
    except redis.RedisError as e:
        print(f"[P7] Redis metrics error: {e}")


def percentile(sorted_values: list[float], p: float) -> float:
    """Nearest-rank percentile. Input harus sudah terurut."""
    if not sorted_values:
        return 0.0
    idx = min(len(sorted_values) - 1, int(round(p / 100 * (len(sorted_values) - 1))))
    return sorted_values[idx]


# ---------------------------------------------------------------------------
# PostgreSQL + pgvector
# ---------------------------------------------------------------------------
def get_db_connection(register: bool = True):
    try:
        conn = psycopg2.connect(DB_CONFIG)
        if register:
            register_vector(conn)
        return conn
    except Exception as e:
        print(f"[P7] DB connection error: {e}")
        return None


def init_db(max_retries: int = 5, retry_delay: float = 2.0) -> bool:
    """Buat extension vector, tabel llm_cache (semantic cache), dan request_logs (offline)."""
    for attempt in range(1, max_retries + 1):
        print(f"[P7] Mencoba koneksi database (percobaan {attempt}/{max_retries})...")
        conn = get_db_connection(register=False)
        if conn:
            try:
                with conn.cursor() as cur:
                    cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
                conn.commit()

                register_vector(conn)  # hanya bisa dipanggil setelah extension ada
                with conn.cursor() as cur:
                    cur.execute(
                        "CREATE TABLE IF NOT EXISTS llm_cache ("
                        "id SERIAL PRIMARY KEY, prompt TEXT, response TEXT, "
                        "embedding vector(384), created_at TIMESTAMPTZ DEFAULT now())"
                    )
                    # Index HNSW: pencarian tetangga terdekat tidak lagi scan seluruh tabel.
                    cur.execute(
                        "CREATE INDEX IF NOT EXISTS llm_cache_embedding_idx "
                        "ON llm_cache USING hnsw (embedding vector_cosine_ops)"
                    )
                    cur.execute(
                        "CREATE TABLE IF NOT EXISTS request_logs ("
                        "id BIGSERIAL PRIMARY KEY, "
                        "created_at TIMESTAMPTZ DEFAULT now(), "
                        "prompt TEXT, response TEXT, "
                        "source TEXT, similarity REAL, latency_ms REAL, "
                        "feedback BOOLEAN)"
                    )
                conn.commit()
                print("[P7] Database siap — tabel 'llm_cache' & 'request_logs' tersedia.")
                return True
            except Exception as e:
                print(f"[P7] Gagal membuat tabel: {e}")
                conn.rollback()
            finally:
                conn.close()
        if attempt < max_retries:
            print(f"[P7] Menunggu {retry_delay}s sebelum retry...")
            time.sleep(retry_delay)
    print("[P7] WARNING: Database tidak tersedia setelah semua percobaan.")
    return False


def semantic_lookup(conn, embedding):
    """
    Cari prompt lama yang paling mirip.
    '<=>' = cosine DISTANCE (0 = identik, 2 = berlawanan).
    similarity = 1 - distance  ->  1.0 = identik.
    Return None kalau tabel masih kosong.
    """
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT response, 1 - (embedding <=> %s) AS similarity
            FROM llm_cache
            ORDER BY embedding <=> %s
            LIMIT 1
            """,
            (embedding, embedding),
        )
        return cur.fetchone()


def insert_semantic_cache(conn, prompt: str, response: str, embedding) -> None:
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO llm_cache (prompt, response, embedding) VALUES (%s, %s, %s)",
            (prompt, response, embedding),
        )


def log_request(conn, prompt, response, source, similarity, latency_ms) -> int | None:
    """Simpan setiap request ke request_logs. Dipakai untuk metrik offline & feedback."""
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO request_logs (prompt, response, source, similarity, latency_ms) "
            "VALUES (%s, %s, %s, %s, %s) RETURNING id",
            (prompt, response, source, similarity, latency_ms),
        )
        return cur.fetchone()[0]


# ---------------------------------------------------------------------------
# llama-server (sama seperti modul P1-P6)
# ---------------------------------------------------------------------------
async def start_llama_server() -> None:
    if not os.path.isfile(LLAMA_SERVER_EXE):
        raise RuntimeError(f"llama-server tidak ditemukan di: {LLAMA_SERVER_EXE}")
    if not os.path.isfile(MODEL_PATH):
        raise RuntimeError(f"Model GGUF tidak ditemukan di: {MODEL_PATH}")

    cmd = [
        LLAMA_SERVER_EXE,
        "-m", MODEL_PATH,
        "--host", "127.0.0.1",
        "--port", str(LLAMA_PORT),
        "-c", LLAMA_CTX,
        "--n-gpu-layers", LLAMA_NGL,
        "--threads", LLAMA_THREADS,
        "--threads-batch", LLAMA_THREADS,
    ]

    print(f"[P7] Menjalankan llama-server: {' '.join(cmd)}")
    log_file = open(LOG_PATH, "w")
    process = subprocess.Popen(
        cmd,
        cwd=BIN_DIR,
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    state["process"] = process

    async with httpx.AsyncClient(timeout=5.0) as probe:
        deadline = time.monotonic() + LLAMA_READY_TIMEOUT
        while time.monotonic() < deadline:
            if process.poll() is not None:
                log_file.flush()
                raise RuntimeError(
                    f"llama-server berhenti sendiri (exit code {process.returncode}).\n"
                    f"--- isi {LOG_PATH} ---\n{_read_log_tail()}"
                )
            try:
                resp = await probe.get(f"{LLAMA_BASE_URL}/health")
                if resp.status_code == 200:
                    print("[P7] llama-server siap.")
                    state["ready"] = True
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(1)

    raise RuntimeError(
        f"llama-server tidak siap setelah {LLAMA_READY_TIMEOUT} detik.\n"
        f"--- isi {LOG_PATH} ---\n{_read_log_tail()}"
    )


def stop_llama_server() -> None:
    process = state.get("process")
    if process and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["client"] = httpx.AsyncClient(timeout=120.0)

    init_redis()   # Redis opsional: kalau mati, app tetap jalan tanpa cache Redis
    init_db()

    try:
        await start_llama_server()
    except Exception as e:
        print(f"[P7] ERROR saat startup llama-server: {e}")
    yield
    stop_llama_server()
    await state["client"].aclose()
    if redis_client is not None:
        redis_client.close()


app = FastAPI(title="P7: Redis Cache + Metrics + pgvector", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(256, ge=1, le=2048)


class FeedbackRequest(BaseModel):
    request_id: int
    is_like: bool


@app.get("/health")
async def health():
    process = state.get("process")
    alive = process is not None and process.poll() is None
    redis_ok = False
    if redis_client is not None:
        try:
            redis_ok = bool(redis_client.ping())
        except redis.RedisError:
            redis_ok = False
    return {
        "app": "ok",
        "llama_server_alive": alive,
        "llama_server_ready": state.get("ready", False),
        "redis_connected": redis_ok,
    }


async def ask_llama(message: str, temperature: float, max_tokens: int) -> str:
    payload = {
        "messages": [{"role": "user", "content": message}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    client: httpx.AsyncClient = state["client"]
    try:
        resp = await client.post(f"{LLAMA_BASE_URL}/v1/chat/completions", json=payload)
    except httpx.ConnectError:
        raise HTTPException(
            status_code=503,
            detail=f"Tidak bisa terhubung ke llama-server. Cek {LOG_PATH}.",
        )

    try:
        result = resp.json()
    except ValueError:
        raise HTTPException(status_code=502, detail=f"Respons backend bukan JSON valid: {resp.text[:300]}")

    if "choices" not in result:
        print(f"[P7] ERROR: Respons backend tidak terduga: {result}")
        raise HTTPException(status_code=502, detail=f"Backend Error: {result}")

    return result["choices"][0]["message"]["content"]


@app.post("/chat")
async def chat(request: ChatRequest):
    if not state.get("ready"):
        raise HTTPException(
            status_code=503,
            detail=f"Model backend belum siap. Cek endpoint /health atau file {LOG_PATH}.",
        )

    started = time.perf_counter()
    key = make_cache_key(request.message, request.temperature, request.max_tokens)
    conn = get_db_connection()

    def finish(response_text: str, source: str, similarity: float | None) -> dict:
        latency_ms = (time.perf_counter() - started) * 1000
        request_id = None
        if conn:
            request_id = log_request(conn, request.message, response_text, source, similarity, latency_ms)
            conn.commit()
        record_online(source, latency_ms)
        return {
            "request_id": request_id,
            "response": response_text,
            "source": source,
            "similarity": similarity,
            "latency_ms": round(latency_ms, 2),
            "cached": source != "llm",
        }

    try:
        # 1) Redis exact-match — paling cepat, tidak perlu embedding.
        cached = redis_get(key)
        if cached is not None:
            return finish(cached, "redis", 1.0)

        # 2) pgvector semantic cache — jawaban untuk pertanyaan yang maknanya mirip.
        embedding = embed_model.encode(request.message)
        if conn:
            row = semantic_lookup(conn, embedding)
            if row is not None and row[1] >= SEMANTIC_THRESHOLD:
                redis_set(key, row[0])  # isi Redis supaya pertanyaan persis berikutnya lebih cepat
                return finish(row[0], "semantic", float(row[1]))

        # 3) Miss: tanya LLM, lalu simpan ke pgvector dan Redis.
        response_text = await ask_llama(request.message, request.temperature, request.max_tokens)
        if conn:
            insert_semantic_cache(conn, request.message, response_text, embedding)
        redis_set(key, response_text)
        return finish(response_text, "llm", None)
    finally:
        if conn:
            conn.close()


@app.post("/feedback")
async def feedback(request: FeedbackRequest):
    conn = get_db_connection(register=False)
    if not conn:
        raise HTTPException(status_code=500, detail="Database tidak tersedia.")
    try:
        with conn.cursor() as cur:
            cur.execute(
                "UPDATE request_logs SET feedback = %s WHERE id = %s",
                (request.is_like, request.request_id),
            )
            updated = cur.rowcount
        conn.commit()
    finally:
        conn.close()

    if updated == 0:
        raise HTTPException(status_code=404, detail=f"request_id {request.request_id} tidak ditemukan.")
    return {"status": "success"}


@app.get("/metrics/online")
async def metrics_online():
    """Metrik real-time dari Redis (reset kalau Redis di-flush)."""
    if redis_client is None:
        raise HTTPException(status_code=503, detail="Redis tidak tersedia.")
    try:
        counters = {k: int(v) for k, v in redis_client.hgetall(METRICS_HASH).items()}
        latencies = sorted(float(x) for x in redis_client.lrange(LATENCY_LIST, 0, -1))
    except redis.RedisError as e:
        raise HTTPException(status_code=503, detail=f"Redis error: {e}")

    total = counters.get("requests_total", 0)
    hits = counters.get("source_redis", 0) + counters.get("source_semantic", 0)
    return {
        "requests_total": total,
        "by_source": {
            "redis": counters.get("source_redis", 0),
            "semantic": counters.get("source_semantic", 0),
            "llm": counters.get("source_llm", 0),
        },
        "cache_hit_rate": round(hits / total, 4) if total else 0.0,
        "latency_ms": {
            "window_size": len(latencies),
            "avg": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
            "p50": percentile(latencies, 50),
            "p95": percentile(latencies, 95),
        },
    }


@app.get("/metrics/offline")
async def metrics_offline(days: int = Query(7, ge=1, le=365)):
    """Metrik historis dari PostgreSQL, dihitung ulang setiap dipanggil (batch/offline)."""
    conn = get_db_connection(register=False)
    if not conn:
        raise HTTPException(status_code=503, detail="Database tidak tersedia.")
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT
                    COUNT(*),
                    COUNT(*) FILTER (WHERE source = 'redis'),
                    COUNT(*) FILTER (WHERE source = 'semantic'),
                    COUNT(*) FILTER (WHERE source = 'llm'),
                    AVG(latency_ms) FILTER (WHERE source = 'llm'),
                    AVG(latency_ms) FILTER (WHERE source <> 'llm'),
                    percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms),
                    AVG(similarity) FILTER (WHERE source = 'semantic'),
                    COUNT(feedback),
                    COUNT(*) FILTER (WHERE feedback)
                FROM request_logs
                WHERE created_at >= now() - make_interval(days => %s)
                """,
                (days,),
            )
            (total, redis_hits, semantic_hits, llm_calls, avg_llm_ms, avg_hit_ms,
             p95_ms, avg_sim, rated, likes) = cur.fetchone()

            cur.execute(
                """
                SELECT date_trunc('day', created_at)::date AS day,
                       COUNT(*),
                       COUNT(*) FILTER (WHERE source <> 'llm')
                FROM request_logs
                WHERE created_at >= now() - make_interval(days => %s)
                GROUP BY day
                ORDER BY day
                """,
                (days,),
            )
            daily = [
                {
                    "day": day.isoformat(),
                    "requests": n,
                    "hit_rate": round(hits / n, 4) if n else 0.0,
                }
                for day, n, hits in cur.fetchall()
            ]
    finally:
        conn.close()

    hits = redis_hits + semantic_hits
    saved_ms = 0.0
    if avg_llm_ms is not None and avg_hit_ms is not None and hits:
        # Perkiraan: tiap cache hit menghemat (rata-rata latency LLM - rata-rata latency hit)
        saved_ms = hits * (avg_llm_ms - avg_hit_ms)

    return {
        "window_days": days,
        "requests_total": total,
        "by_source": {"redis": redis_hits, "semantic": semantic_hits, "llm": llm_calls},
        "cache_hit_rate": round(hits / total, 4) if total else 0.0,
        "latency_ms": {
            "avg_llm": round(avg_llm_ms, 2) if avg_llm_ms is not None else None,
            "avg_cache_hit": round(avg_hit_ms, 2) if avg_hit_ms is not None else None,
            "p95": round(p95_ms, 2) if p95_ms is not None else None,
        },
        "estimated_time_saved_s": round(saved_ms / 1000, 2),
        "avg_semantic_similarity": round(avg_sim, 4) if avg_sim is not None else None,
        "feedback": {
            "rated": rated,
            "likes": likes,
            "like_ratio": round(likes / rated, 4) if rated else None,
        },
        "daily": daily,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8007)
