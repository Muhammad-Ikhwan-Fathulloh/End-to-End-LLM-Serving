# P6: RAG with pgvector

Sumber: [backend/p6_rag_pgvector.py](../backend/p6_rag_pgvector.py)
Prasyarat umum: [00-setup.md](00-setup.md). P6 **membutuhkan** Docker (PostgreSQL + pgvector).

---

## 1. Tujuan

P6 adalah versi **persisten** dari P5. Dokumen disimpan di PostgreSQL, bukan di memori, sehingga tidak hilang saat server restart. Dokumen ditambahkan lewat API, lalu setiap pertanyaan dicocokkan ke dokumen terdekat dengan operator `<=>` pgvector.

```
POST /add-text ──► chunk(teks) ──► embed(chunk) ──► INSERT INTO documents (content, embedding)

POST /chat ──► embed(pertanyaan)
                 └─► SELECT content FROM documents ORDER BY embedding <=> q LIMIT k
                        └─► prompt "Context: ... Question: ..." ──► llama-server ──► jawaban
```

---

## 2. Pengenalan pgvector

### 2.1 Apa itu pgvector?

**pgvector** adalah ekstensi open-source untuk PostgreSQL yang menambahkan tipe data `vector` dan operator pencarian kemiripan berbasis vektor (*vector similarity search*). Dengan pgvector, PostgreSQL menjadi **vector database** tanpa perlu service tambahan seperti Pinecone, Weaviate, atau Qdrant.

### 2.2 Fungsi dan Operator Utama

| Fungsi / Operator         | Kegunaan                                           | Contoh                         |
| ------------------------- | -------------------------------------------------- | ------------------------------ |
| `vector(n)`               | Tipe kolom vektor berdimensi-n                     | `embedding vector(384)`        |
| `<=>`                     | Cosine distance (0 = identik, 2 = berlawanan)      | `ORDER BY embedding <=> q`     |
| `<->`                     | Euclidean (L2) distance                            | `ORDER BY embedding <-> q`     |
| `<#>`                     | Negative inner product (untuk dot product)         | `ORDER BY embedding <#> q`     |
| `1 - (v <=> q)`           | Cosine *similarity* (0–1, makin besar makin mirip) | `SELECT 1 - (embedding <=> q)` |
| `CREATE EXTENSION vector` | Mengaktifkan pgvector di database                  | Dijalankan satu kali           |
| `register_vector(conn)`   | Python: mendaftarkan tipe `vector` ke psycopg2     | Wajib setelah koneksi dibuka   |

#### Pilih operator jarak yang tepat

```
Teks / NLP (embedding cosine-optimized) → gunakan  <=>  (cosine distance)
Image / audio embedding (L2-optimized)   → gunakan  <->  (euclidean)
Dot-product model (e.g. OpenAI ada-002)  → gunakan  <#>  (inner product)
```

> **Aturan praktis**: Model `sentence-transformers` (termasuk `all-MiniLM-L6-v2`) menghasilkan vektor yang dinormalisasi, sehingga `<=>` dan `<->` menghasilkan ranking yang sama. Namun **cosine `<=>`** adalah konvensi standar untuk teks.

### 2.3 Index Vektor (untuk Data Besar)

Tanpa index, pgvector melakukan **brute-force** (scan semua baris). Cukup untuk < 10.000 dokumen. Untuk data lebih besar, tambahkan index:

#### Index HNSW (Hierarchical Navigable Small World) — Direkomendasikan
```sql
-- Buat setelah data sudah di-insert
CREATE INDEX ON documents USING hnsw (embedding vector_cosine_ops);
```

#### Index IVFFlat (Inverted File Flat)
```sql
-- Buat setelah data sudah di-insert (minimal ~1000 baris sebelum buat index)
CREATE INDEX ON documents USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);
```

|                  | HNSW                | IVFFlat         |
| ---------------- | ------------------- | --------------- |
| Kecepatan query  | ⚡ Sangat cepat      | 🟡 Cepat         |
| Akurasi (recall) | 🟢 Tinggi            | 🟡 Sedang        |
| Build time       | 🟡 Lambat            | 🟢 Cepat         |
| Cocok untuk      | Pencarian real-time | Batch / offline |

---

## 3. Pemilihan Model Embedding

Model embedding mengubah teks menjadi vektor angka. Kualitas embedding **sangat menentukan** kualitas retrieval RAG. Berikut perbandingan model yang relevan untuk proyek ini:

### 3.1 Model Ringan (CPU-friendly, cocok untuk laptop)

| Model                                    | Dimensi | Ukuran  | Bahasa     | Cocok untuk                   |
| ---------------------------------------- | ------- | ------- | ---------- | ----------------------------- |
| `all-MiniLM-L6-v2` ✅ **(dipakai di P6)** | 384     | ~22 MB  | Inggris    | Demo, prototipe, data Inggris |
| `all-MiniLM-L12-v2`                      | 384     | ~33 MB  | Inggris    | Inggris, lebih akurat dari L6 |
| `paraphrase-multilingual-MiniLM-L12-v2`  | 384     | ~118 MB | 50+ bahasa | **Bahasa Indonesia** ✅        |
| `LaBSE`                                  | 768     | ~487 MB | 109 bahasa | Multilingual, akurasi tinggi  |

### 3.2 Model Kuat (GPU atau API)

| Model                             | Dimensi | Keterangan                             |
| --------------------------------- | ------- | -------------------------------------- |
| `text-embedding-3-small` (OpenAI) | 1536    | Via API, berbayar, performa tinggi     |
| `text-embedding-3-large` (OpenAI) | 3072    | Via API, berbayar, terbaik OpenAI      |
| `intfloat/multilingual-e5-large`  | 1024    | Open-source, multilingual, sangat baik |
| `BAAI/bge-m3`                     | 1024    | Open-source terbaik saat ini (2024)    |

### 3.3 Cara Ganti Model di Kode

```python
# Di backend/p6_rag_pgvector.py, baris 60:
# Default (Inggris, ringan):
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

# Ganti untuk support Bahasa Indonesia:
embed_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

# PENTING: jika ganti model, dimensi vektor di tabel harus disesuaikan:
# all-MiniLM-L6-v2              → vector(384)   ← sudah di CREATE TABLE
# paraphrase-multilingual-*     → vector(384)   ← sama, tidak perlu ubah tabel
# intfloat/multilingual-e5-large → vector(1024) ← UBAH tabel!
# BAAI/bge-m3                   → vector(1024) ← UBAH tabel!
```

> **Peringatan**: Jika Anda mengganti model setelah ada data di tabel, **hapus tabel lama** (`DROP TABLE documents`) dan buat ulang dengan dimensi yang benar, lalu re-insert semua dokumen. Mencampur embedding dari model berbeda di satu kolom akan menghasilkan retrieval yang kacau.

---

## 4. Strategi Chunking yang Benar

**Chunking** adalah proses memotong dokumen panjang menjadi potongan-potongan kecil (*chunks*) sebelum di-embed dan disimpan ke database. Ini adalah langkah **paling kritis** dalam RAG — chunking buruk = retrieval buruk = jawaban buruk.

### 4.1 Mengapa Chunking Diperlukan?

Model embedding memiliki batas panjang token (biasanya 256–512 token untuk model ringan). Dokumen panjang yang dipaksakan melebihi batas ini akan **terpotong tanpa peringatan**, dan konteks di akhir dokumen hilang.

```
Dokumen 5000 kata → embed langsung → HANYA 512 token pertama yang di-encode ❌

Dokumen 5000 kata → chunk 500 kata → 10 chunk → embed tiap chunk → retrieval akurat ✅
```

### 4.2 Strategi Chunking

#### **A. Fixed-Size Chunking** (Paling Sederhana)
Potong dokumen setiap N karakter atau N token, dengan **overlap** agar konteks antar-chunk tidak hilang.

```python
def chunk_fixed(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    """Potong teks setiap chunk_size karakter, dengan overlap karakter."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap  # mundur sebesar overlap
    return chunks

# Contoh penggunaan:
# text = "Dokumen panjang berisi banyak informasi..."
# chunks = chunk_fixed(text, chunk_size=500, overlap=100)
```

**Kapan pakai**: Data tidak terstruktur, teks biasa, prototipe cepat.

#### **B. Sentence / Paragraph Chunking** (Direkomendasikan untuk Teks Alami)
Potong berdasarkan batas kalimat atau paragraf, sehingga setiap chunk bermakna utuh.

```python
import re

def chunk_by_paragraph(text: str, max_chars: int = 800) -> list[str]:
    """Gabungkan paragraf hingga batas max_chars, lalu potong."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []
    current = ""
    for para in paragraphs:
        if len(current) + len(para) + 2 <= max_chars:
            current += ("\n\n" if current else "") + para
        else:
            if current:
                chunks.append(current)
            current = para
    if current:
        chunks.append(current)
    return chunks
```

**Kapan pakai**: Artikel, berita, dokumen Word/PDF dengan struktur paragraf.

#### **C. Semantic Chunking** (Paling Cerdas, Lebih Berat)
Potong berdasarkan pergeseran makna antar kalimat. Membutuhkan library seperti `langchain` atau `llama-index`.

```python
# Dengan LangChain (install: pip install langchain-text-splitters)
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,        # target karakter per chunk
    chunk_overlap=100,     # overlap antar chunk
    separators=["\n\n", "\n", ". ", " ", ""],  # urutan prioritas pemisah
)
chunks = splitter.split_text(long_text)
```

**Kapan pakai**: Dokumen teknis, buku, laporan panjang.

### 4.3 Panduan Ukuran Chunk

| Kasus Penggunaan        | Ukuran Chunk   | Overlap | Alasan                                  |
| ----------------------- | -------------- | ------- | --------------------------------------- |
| FAQ / chatbot pendek    | 200–300 token  | 20–50   | Jawaban ringkas, context window kecil   |
| Artikel / blog          | 400–600 token  | 50–100  | Paragraf alami biasanya 300–500 token   |
| Dokumen teknis / manual | 600–800 token  | 100–150 | Perlu konteks lebih luas antar paragraf |
| Buku / laporan panjang  | 800–1000 token | 150–200 | Bab dan sub-bab punya konteks besar     |

> **Aturan praktis**:
> - Terlalu kecil (< 100 token): chunk kehilangan konteks, retrieval tidak akurat.
> - Terlalu besar (> 1000 token): melebihi batas model embedding, noise meningkat.
> - **Selalu tambahkan overlap** (10–20% dari ukuran chunk) agar kalimat di perbatasan tidak terpotong maknanya.

### 4.4 Menambahkan Metadata ke Chunk

Sematkan informasi sumber pada setiap chunk agar LLM tahu dari mana konteks berasal:

```python
# Contoh: chunk dengan metadata sumber
chunks_with_meta = [
    f"[Sumber: Panduan Pengguna, Bab 3] {chunk}"
    for chunk in chunks
]
```

---

## 5. Alur Lengkap: Dokumen → pgvector → LLM

Berikut alur lengkap sistem RAG dari dokumen mentah hingga jawaban LLM:

```
┌─────────────────────────────────────────────────────────────────────┐
│                        FASE INDEXING (sekali)                       │
│                                                                     │
│  Dokumen Mentah                                                     │
│  (PDF, TXT, dll)                                                    │
│       │                                                             │
│       ▼                                                             │
│  ┌─────────┐   chunk_by_paragraph()   ┌──────────────────────┐     │
│  │ Parsing │ ─────────────────────── ► │  Chunk 1 (500 token) │     │
│  │ Dokumen │                           │  Chunk 2 (500 token) │     │
│  └─────────┘                           │  Chunk 3 (500 token) │     │
│                                        └──────────────────────┘     │
│                                                  │                  │
│                                                  ▼                  │
│                              ┌─────────────────────────────────┐   │
│                              │  SentenceTransformer.encode()   │   │
│                              │  "all-MiniLM-L6-v2"             │   │
│                              │  Teks → Vektor 384 dimensi      │   │
│                              └─────────────────────────────────┘   │
│                                                  │                  │
│                                                  ▼                  │
│                              ┌─────────────────────────────────┐   │
│                              │  PostgreSQL + pgvector           │   │
│                              │  INSERT INTO documents           │   │
│                              │  (content TEXT, embedding v384) │   │
│                              └─────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│                        FASE RETRIEVAL (tiap pertanyaan)             │
│                                                                     │
│  Pertanyaan User: "Di mana kucing oren biasa tidur?"                │
│       │                                                             │
│       ▼                                                             │
│  SentenceTransformer.encode(pertanyaan) → Vektor query [384]       │
│       │                                                             │
│       ▼                                                             │
│  PostgreSQL:                                                        │
│  SELECT content                                                     │
│  FROM documents                                                     │
│  ORDER BY embedding <=> query_vector   ← cosine distance           │
│  LIMIT 3;                              ← ambil 3 chunk terdekat    │
│       │                                                             │
│       ▼                                                             │
│  context = "Kucing oren suka tidur siang di atas genteng..."       │
│       │                                                             │
│       ▼                                                             │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │  Prompt RAG:                                                │   │
│  │  "Context: Kucing oren suka tidur siang di atas genteng...  │   │
│  │                                                             │   │
│  │   Question: Di mana kucing oren biasa tidur?"               │   │
│  └─────────────────────────────────────────────────────────────┘   │
│       │                                                             │
│       ▼                                                             │
│  llama-server (Qwen2.5 / model GGUF apapun)                        │
│       │                                                             │
│       ▼                                                             │
│  Jawaban: "Kucing oren biasa tidur siang di atas genteng tetangga." │
└─────────────────────────────────────────────────────────────────────┘
```

### 5.1 Penjelasan Tiap Langkah

| Langkah             | Kode di P6                                                  | Penjelasan                                                            |
| ------------------- | ----------------------------------------------------------- | --------------------------------------------------------------------- |
| **1. Parsing**      | `request.texts` (manual via API)                            | Di P6, teks dikirim langsung. Di produksi, ekstrak dari PDF/DOCX dulu |
| **2. Chunking**     | *(belum ada, teks langsung disimpan)*                       | Teks pendek oke; untuk dokumen panjang, chunk dulu                    |
| **3. Embedding**    | `embed_model.encode(text)`                                  | `all-MiniLM-L6-v2` → array float32 [384]                              |
| **4. Simpan ke DB** | `INSERT INTO documents (content, embedding)`                | pgvector menyimpan array sebagai `vector(384)`                        |
| **5. Embed query**  | `embed_model.encode(request.message)`                       | Vektor pertanyaan user                                                |
| **6. Retrieval**    | `ORDER BY embedding <=> %s LIMIT 1`                         | Cosine distance, ambil chunk terdekat                                 |
| **7. Buat prompt**  | `f"Context: {context}\n\nQuestion: {request.message}"`      | Gabungkan konteks + pertanyaan                                        |
| **8. Kirim ke LLM** | `client.post(f"{LLAMA_BASE_URL}/v1/chat/completions", ...)` | llama-server memproses dan menjawab                                   |

### 5.2 Bagaimana LLM Membaca Context?

LLM membaca seluruh prompt sebagai satu string. Format yang dikirim:

```
Context: Kucing oren suka tidur siang di atas genteng tetangga.

Question: Di mana kucing oren biasa tidur?
```

LLM yang baik akan **mengutamakan informasi dari Context** daripada pengetahuan internalnya. Ini yang membuat RAG berguna: LLM bisa menjawab pertanyaan tentang data privat/terbaru yang tidak ada di training data-nya.

> **Tips prompt**: Tambahkan instruksi eksplisit agar LLM tidak mengarang:
> ```python
> prompt = (
>     f"Gunakan HANYA informasi berikut untuk menjawab. "
>     f"Jika jawabannya tidak ada di konteks, katakan 'Saya tidak tahu'.\n\n"
>     f"Context:\n{context}\n\n"
>     f"Question: {request.message}"
> )
> ```

---

## 6. Langkah Menjalankan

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

## 7. Endpoint

### `POST /add-text`
| Field   | Tipe           | Keterangan                                   |
| ------- | -------------- | -------------------------------------------- |
| `texts` | list of string | Wajib. Teks kosong atau hanya spasi dilewati |

Respons: `{"status": "success", "inserted": int}`. Jika DB gagal, respons 500 dan transaksi di-rollback.

### `POST /chat`
| Field         | Tipe   | Default   | Batas     |
| ------------- | ------ | --------- | --------- |
| `message`     | string | – (wajib) | –         |
| `temperature` | float  | `0.7`     | 0.0 – 2.0 |
| `max_tokens`  | int    | `256`     | 1 – 2048  |

Respons: `{"response": string, "context": string}`

Jika tabel `documents` kosong, `context` bernilai `""` dan LLM menjawab tanpa konteks.

### `GET /health`
Sama dengan P1.

---

## 8. Alur Kode — Baris demi Baris

### 8.1 Startup

```mermaid
flowchart TD
    A(["uvicorn p6_rag_pgvector:app --port 8006"]) --> B["load_dotenv() — baca .env"]
    B --> C["SentenceTransformer\n'all-MiniLM-L6-v2' loaded \u224d22MB"]
    C --> D["lifespan()"]
    D --> E["Buat httpx.AsyncClient"]
    E --> F["init_db()\nCREATE EXTENSION vector\nCREATE TABLE documents"]
    F --> G["start_llama_server()"]
    G --> H(["FastAPI siap — /add-text & /chat aktif"])

    style H fill:#16a34a,color:#fff
    style F fill:#0284c7,color:#fff
```

---

### 8.2 `init_db()` — Urutan yang Kritis

```python
def init_db(max_retries=5, retry_delay=2.0):
    for attempt in range(1, max_retries + 1):

        # [A] Koneksi TANPA register_vector dahulu
        conn = get_db_connection(register=False)
        if conn:
            # [B] Aktifkan extension vector DAHULU
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            conn.commit()
            # ⚠️ JANGAN tukar urutan B dan C!
            # register_vector butuh extension sudah ada di DB

            # [C] Baru register tipe Python-nya
            register_vector(conn)
            # Ini mendaftarkan tipe "vector" ke psycopg2
            # Tanpa ini, psycopg2 tidak bisa serialize/deserialize array float ↔ vector

            # [D] Buat tabel (idempotent: IF NOT EXISTS)
            cur.execute(
                "CREATE TABLE IF NOT EXISTS documents "
                "(id SERIAL PRIMARY KEY, "
                " content TEXT, "
                " embedding vector(384))"  # dimensi HARUS cocok dengan model
            )
            conn.commit()
            return True

        # Jika gagal, tunggu dan coba lagi
        time.sleep(retry_delay)  # default 2 detik
```

**Kenapa `SERIAL` untuk `id`?** SERIAL = auto-increment integer. Setiap dokumen baru otomatis dapat nomor urut tanpa perlu kode Python.

---

### 8.3 Diagram Alur `POST /add-text`

```mermaid
flowchart TD
    A(["POST /add-text\n{texts: ['teks1','teks2',...]}"])
    A --> B["get_db_connection()"]
    B --> C{"DB tersedia?"}
    C -- "Tidak" --> D(["500 Database connection failed"])
    C -- "Ya" --> E["Mulai transaksi"]
    E --> F{"Loop tiap teks"}
    F -- "Kosong / spasi" --> F
    F -- "Ada isi" --> G["embed_model.encode(text)\n→ float32 x384"]
    G --> H["INSERT INTO documents\n(content, embedding)"]
    H --> F
    F -- "Selesai" --> I["conn.commit() — atomik"]
    I --> J(["return {status: success, inserted: N}"])
    E -- "Exception" --> K["conn.rollback()\nbatalkan semua"]
    K --> L(["500 Database error"])

    style D fill:#dc2626,color:#fff
    style L fill:#dc2626,color:#fff
    style J fill:#16a34a,color:#fff
```

### 8.3 Alur `POST /add-text` — Indexing Dokumen

```python
# Request: {"texts": ["Kalimat 1", "Kalimat 2", "  ", ...]}

conn = get_db_connection()   # buka koneksi (termasuk register_vector)
# Satu transaksi untuk SEMUA teks:
try:
    for text in request.texts:

        # [1] Skip teks kosong atau hanya spasi
        if not text.strip():
            continue

        # [2] Embed teks menjadi vektor 384 dimensi
        embedding = embed_model.encode(text)
        # encode() mengembalikan numpy array float32[384]
        # pgvector.psycopg2 otomatis convert numpy array → tipe vector PostgreSQL

        # [3] Simpan ke database
        cur.execute(
            "INSERT INTO documents (content, embedding) VALUES (%s, %s)",
            (text, embedding)
        )
        inserted_count += 1

    conn.commit()   # simpan semua sekaligus (atomik)
except Exception as e:
    conn.rollback()  # batalkan SEMUA jika ada satu yang gagal
    raise HTTPException(500, ...)
finally:
    conn.close()

return {"status": "success", "inserted": inserted_count}
```

**Mengapa satu transaksi untuk semua teks?**
Jika insert ke-3 dari 5 gagal, transaksi di-rollback sehingga tidak ada data setengah-tersimpan.

---

### 8.4 Diagram Alur `POST /chat`

```mermaid
flowchart TD
    A(["POST /chat {message}"]) --> B{"llama-server ready?"}
    B -- "Tidak" --> C(["503 Service Unavailable"])
    B -- "Ya" --> D["embed_model.encode(message)\n→ embedding float32 x384"]
    D --> E{"DB tersedia?"}
    E -- "Ya" --> F["SELECT content FROM documents\nORDER BY embedding<=>q LIMIT 1"]
    F --> G["context = dokumen terdekat"]
    E -- "DB mati" --> H["context = ''\ndegradasi graceful"]
    G --> I
    H --> I["Buat prompt RAG:\n'Context: {context}\n\nQuestion: {message}'"]
    I --> J["POST /v1/chat/completions\nke llama-server"]
    J --> K["return {response, context}"]

    style C fill:#dc2626,color:#fff
    style K fill:#16a34a,color:#fff
    style H fill:#f59e0b,color:#fff
    style J fill:#7c3aed,color:#fff
```

### 8.4 Alur `POST /chat` — Retrieval + Generation

```python
# Langkah 1 — Guard
if not state.get("ready"):
    raise HTTPException(503, ...)

# Langkah 2 — Embed pertanyaan
embedding = embed_model.encode(request.message)
# "Di mana kucing oren biasa tidur?" → float32[384]

# Langkah 3 — Retrieval: cari dokumen terdekat
context = ""
conn = get_db_connection()
if conn:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT content "
            "FROM documents "
            "ORDER BY embedding <=> %s "  # <=> = cosine distance, terkecil = paling mirip
            "LIMIT 1",                   # ambil 1 dokumen saja
            (embedding,)
        )
        row = cur.fetchone()
        if row:
            context = row[0]   # string teks dokumen
    conn.close()
# Jika DB mati: context tetap "", LLM menjawab tanpa konteks (degradasi graceful)

# Langkah 4 — Buat prompt RAG
payload = {
    "messages": [{
        "role": "user",
        "content": f"Context: {context}\n\nQuestion: {request.message}"
        # Jika context="": LLM menerima "Context: \n\nQuestion: ..."
        # LLM tetap bisa menjawab dari pengetahuan internalnya
    }],
    "temperature": request.temperature,
    "max_tokens": request.max_tokens,
}

# Langkah 5 — Kirim ke llama-server
resp = await client.post(LLAMA_BASE_URL + "/v1/chat/completions", json=payload)
# await: non-blocking, tidak memblokir request lain selama menunggu LLM

# Langkah 6 — Parse dan kembalikan
result = resp.json()
return {
    "response": result["choices"][0]["message"]["content"],
    "context": context,  # field ini untuk debugging - client bisa cek konteks yang dipakai
}
```

---

### 8.5 Bagaimana LLM Membaca Context?

```
String yang dikirim ke llama-server (role: user):

"Context: Kucing oren suka tidur siang di atas genteng tetangga.

Question: Di mana kucing oren biasa tidur?"

                         ↓
                    Model LLM
                         ↓
"Berdasarkan informasi yang diberikan, kucing oren biasa tidur
 siang di atas genteng tetangga."
```

Model LLM membaca context + question sebagai **satu teks panjang**. Tidak ada "slot" khusus untuk context — itu hanyalah format teks manual yang sudah terbukti efektif. LLM yang dilatih untuk instruction-following (seperti Qwen2.5-Instruct) cenderung memprioritaskan informasi di context daripada pengetahuan internalnya.

---

### 8.6 Hirarki Error

| Kondisi                   | HTTP Status     | Keterangan                                  |
| ------------------------- | --------------- | ------------------------------------------- |
| `state["ready"] = False`  | **503**         | llama-server belum siap                     |
| DB mati saat `/add-text`  | **500**         | Transaksi di-rollback, data tidak tersimpan |
| DB mati saat `/chat`      | — (tidak error) | context kosong, LLM tetap menjawab          |
| `httpx.ConnectError`      | **503**         | llama-server mati saat request di proses    |
| Respons bukan JSON        | **502**         | llama-server crash atau kirim HTML          |
| Tidak ada field `choices` | **502**         | Format respons tidak terduga                |

---

## 9. Cara Menguji Retrieval Tanpa LLM

Ada skrip uji di `backend/test_p6_without_llm.py` dan `backend/test_p6.py`.

> **Peringatan:** `test_p6.py` menjalankan `DELETE FROM documents` di awal. Semua dokumen Anda akan terhapus. Jalankan hanya di database uji atau setelah backup.

Cek manual isi tabel:
```bash
docker exec pgvector_db psql -U user -d mydatabase -c "SELECT id, LEFT(content,50) FROM documents;"
```

---

## 10. Troubleshooting

| Gejala                                        | Penyebab                                            | Solusi                                                                    |
| --------------------------------------------- | --------------------------------------------------- | ------------------------------------------------------------------------- |
| `/add-text` 500 "Database connection failed"  | Postgres mati                                       | `docker compose up -d`                                                    |
| `context` kosong                              | Tabel `documents` kosong                            | Panggil `/add-text` dulu                                                  |
| Jawaban tidak sesuai dokumen                  | Retrieval top-1 memilih dokumen yang kurang relevan | Tambah dokumen lebih spesifik, atau naikkan LIMIT                         |
| `type "vector" does not exist`                | Extension belum dibuat                              | Pastikan image `pgvector/pgvector:pg16-trixie` dipakai                    |
| `/chat` 503                                   | llama-server belum siap                             | Baca `backend/llama_server_p6.log`                                        |
| Retrieval lambat (> 1 detik) untuk data > 10k | Tidak ada index vektor                              | Tambah index HNSW (lihat bagian 2.3)                                      |
| Jawaban LLM mengarang / hallucinate           | Context tidak relevan                               | Perbaiki chunking, tambah instruksi "jika tidak tahu, katakan tidak tahu" |

---

## 11. Langkah Lanjut

- Ambil lebih dari satu dokumen (`LIMIT 3`) dan gabungkan sebagai konteks.
- Tambahkan ambang similarity agar pertanyaan di luar topik tidak memakai konteks.
- Tambahkan index HNSW untuk data besar (lihat [P7-redis-metrics-pgvector.md](P7-redis-metrics-pgvector.md#54-pgvector-similarity-antar-vektor)).
- Implementasi chunking otomatis dari PDF menggunakan `pypdf` atau `pdfplumber`.
- Gunakan model embedding multilingual untuk support Bahasa Indonesia.
