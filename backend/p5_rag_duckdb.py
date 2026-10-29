"""
P5: RAG with DuckDB
====================
Retrieval-Augmented Generation menggunakan DuckDB untuk pencarian vektor (cosine similarity).
Jalankan: uvicorn p5_rag_duckdb:app --port 8005
"""

import os
import time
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
import duckdb
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Konfigurasi — bisa di-override lewat environment variable tanpa ubah kode.
# Contoh (PowerShell): $env:LLAMA_NGL="20"  (offload 20 layer ke GPU)
# ---------------------------------------------------------------------------
MODELS_DIR = os.path.join(ROOT_DIR, "models")
BIN_DIR = os.path.join(BASE_DIR, "bin")

LLM_MODEL_GGUF = os.environ.get("LLM_MODEL_GGUF", "qwen2.5-0.5b-instruct-q4_k_m.gguf")
MODEL_PATH = os.path.join(MODELS_DIR, LLM_MODEL_GGUF)

_EXE_NAME = "llama-server.exe" if platform.system() == "Windows" else "llama-server"
LLAMA_SERVER_EXE = os.path.join(BIN_DIR, _EXE_NAME)

LLAMA_PORT = int(os.environ.get("LLAMA_PORT", "8085"))
LLAMA_CTX = os.environ.get("LLAMA_CTX", "2048")
# 0 = full CPU, aman & ringan untuk laptop tanpa GPU dedicated.
# Naikkan nilainya kalau ada GPU NVIDIA/Metal supaya lebih cepat.
LLAMA_NGL = os.environ.get("LLAMA_NGL", "0")
# Otomatis pakai (jumlah core - 1) supaya OS tetap responsif.
LLAMA_THREADS = os.environ.get("LLAMA_THREADS", str(max(1, (os.cpu_count() or 4) - 1)))
LLAMA_READY_TIMEOUT = int(os.environ.get("LLAMA_READY_TIMEOUT", "60"))  # detik

# File database DuckDB. ":memory:" = hilang saat server berhenti.
# Isi path (mis. data/p5.duckdb) agar dokumen tersimpan permanen.
DUCKDB_PATH = os.environ.get("DUCKDB_PATH", ":memory:")
EMBED_DIM = 384  # dimensi output all-MiniLM-L6-v2

# PENTING: pakai 127.0.0.1 (bukan "localhost"). Di Windows, "localhost" kadang
# resolve ke ::1 (IPv6) dulu, sementara llama-server cuma listen di IPv4 —
# ini bikin health-check lambat/gagal padahal servernya sudah hidup.
LLAMA_BASE_URL = f"http://127.0.0.1:{LLAMA_PORT}"
LOG_PATH = os.path.join(BASE_DIR, "llama_server_p5.log")

embed_model = SentenceTransformer("all-MiniLM-L6-v2")
state = {"process": None, "ready": False, "client": None}

# Contoh dokumen — ganti dengan data Anda sendiri.
DOCUMENTS = [
    "The capital of Indonesia is Jakarta.",
    "Saka-NLP is for Indonesian text optimization.",
    "DuckDB is an in-process analytical database with vector functions.",
    "Qwen2.5 is a large language model by Alibaba.",
]
db: duckdb.DuckDBPyConnection | None = None


def _read_log_tail(n_chars: int = 2000) -> str:
    """Baca beberapa ratus baris terakhir log llama-server untuk debugging."""
    try:
        with open(LOG_PATH, "r", errors="ignore") as f:
            return f.read()[-n_chars:]
    except OSError:
        return "(log tidak ditemukan)"


def init_duckdb() -> duckdb.DuckDBPyConnection:
    """Buat tabel documents dan isi dengan DOCUMENTS kalau tabelnya masih kosong."""
    if DUCKDB_PATH != ":memory:":
        os.makedirs(os.path.dirname(os.path.abspath(DUCKDB_PATH)), exist_ok=True)
    con = duckdb.connect(DUCKDB_PATH)
    con.execute(
        f"CREATE TABLE IF NOT EXISTS documents "
        f"(id INTEGER PRIMARY KEY, content TEXT, embedding FLOAT[{EMBED_DIM}])"
    )

    count = con.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
    if count == 0:
        embeddings = embed_model.encode(DOCUMENTS)
        rows = [
            (i, text, emb.tolist())
            for i, (text, emb) in enumerate(zip(DOCUMENTS, embeddings), start=1)
        ]
        con.executemany("INSERT INTO documents VALUES (?, ?, ?)", rows)
        count = len(rows)
    print(f"[P5] DuckDB siap ({count} dokumen, sumber: {DUCKDB_PATH}).")
    return con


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

    print(f"[P5] Menjalankan llama-server: {' '.join(cmd)}")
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
                    print("[P5] llama-server siap.")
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
    global db
    # Satu client yang dipakai ulang untuk semua request /chat — jauh lebih
    # ringan daripada buka-tutup koneksi TCP baru setiap kali ada chat masuk.
    state["client"] = httpx.AsyncClient(timeout=120.0)

    db = init_duckdb()

    try:
        await start_llama_server()
    except Exception as e:
        # App tetap dijalankan supaya /health bisa melaporkan masalahnya
        # dengan jelas, daripada FastAPI gagal start total tanpa pesan.
        print(f"[P5] ERROR saat startup llama-server: {e}")
    yield
    stop_llama_server()
    await state["client"].aclose()
    db.close()


app = FastAPI(title="P5: RAG with DuckDB", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(256, ge=1, le=2048)  # batasi panjang jawaban -> lebih ringan & cepat


@app.get("/health")
async def health():
    process = state.get("process")
    alive = process is not None and process.poll() is None
    return {
        "app": "ok",
        "llama_server_alive": alive,
        "llama_server_ready": state.get("ready", False),
    }


@app.post("/chat")
async def chat(request: ChatRequest):
    if not state.get("ready"):
        raise HTTPException(
            status_code=503,
            detail=f"Model backend belum siap. Cek endpoint /health atau file {LOG_PATH}.",
        )

    query_embedding = embed_model.encode(request.message).tolist()
    # array_cosine_similarity: 1.0 = arah vektor sama (makin besar makin mirip).
    # ORDER BY similarity DESC lalu LIMIT 1 = dokumen paling relevan.
    row = db.execute(
        f"SELECT content, array_cosine_similarity(embedding, CAST(? AS FLOAT[{EMBED_DIM}])) AS similarity "
        "FROM documents ORDER BY similarity DESC LIMIT 1",
        [query_embedding],
    ).fetchone()
    context, similarity = (row[0], float(row[1])) if row else ("", None)

    payload = {
        "messages": [{"role": "user", "content": f"Context: {context}\n\nQuestion: {request.message}"}],
        "temperature": request.temperature,
        "max_tokens": request.max_tokens,
    }
    client: httpx.AsyncClient = state["client"]
    try:
        resp = await client.post(f"{LLAMA_BASE_URL}/v1/chat/completions", json=payload)
    except httpx.ConnectError:
        raise HTTPException(
            status_code=503,
            detail=f"Tidak bisa terhubung ke llama-server. Proses backend mungkin sudah mati, cek {LOG_PATH}.",
        )

    try:
        result = resp.json()
    except ValueError:
        raise HTTPException(status_code=502, detail=f"Respons backend bukan JSON valid: {resp.text[:300]}")

    if "choices" not in result:
        print(f"[P5] ERROR: Respons backend tidak terduga: {result}")
        raise HTTPException(status_code=502, detail=f"Backend Error: {result}")

    return {
        "response": result["choices"][0]["message"]["content"],
        "context": context,
        "similarity": similarity,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8005)
