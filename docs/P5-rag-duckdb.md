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
| Field         | Tipe   | Default   | Batas     |
| ------------- | ------ | --------- | --------- |
| `message`     | string | – (wajib) | –         |
| `temperature` | float  | `0.7`     | 0.0 – 2.0 |
| `max_tokens`  | int    | `256`     | 1 – 2048  |

Respons: `{"response": string, "context": string, "similarity": float | null}`. `similarity` bernilai `null` hanya jika tabel kosong.

### `GET /health`
Sama dengan P1.

---

## 4. Alur Kode — Baris demi Baris

### 4.1 Startup: Inisialisasi DuckDB dan Embed Dokumen Awal

```mermaid
flowchart TD
    A(["uvicorn p5_rag_duckdb:app --port 8005"]) --> B["SentenceTransformer\n'all-MiniLM-L6-v2' loaded ke memori"]
    B --> C["lifespan() → init_duckdb()"]
    C --> D["duckdb.connect(DUCKDB_PATH)\n':memory:' atau path file"]
    D --> E["CREATE TABLE IF NOT EXISTS documents\nid · content · embedding FLOAT[384]"]
    E --> F{"SELECT COUNT(*) = 0?"}
    F -- "Kosong" --> G["embed tiap DOCUMENT\nINSERT INTO documents"]
    F -- "Sudah ada data" --> H["Skip insert\npakai data yang ada"]
    G --> I["start_llama_server()"]
    H --> I
    I --> J(["FastAPI siap"])

    style J fill:#16a34a,color:#fff
    style G fill:#2563eb,color:#fff
```

**List `DOCUMENTS` di kode:**
```python
DOCUMENTS = [
    "The capital of Indonesia is Jakarta.",
    "Bali is a popular tourist destination in Indonesia.",
    "Indonesian cuisine includes dishes like rendang and nasi goreng.",
    "The Komodo dragon is native to Indonesia.",
]
# 4 dokumen ini di-embed satu per satu saat startup (jika tabel kosong)
# Setiap dokumen menjadi satu baris di tabel documents
```

---

### 4.2 Proses Embed Dokumen Awal

```python
for idx, doc in enumerate(DOCUMENTS):
    emb = embed_model.encode(doc)   # str → list[float] panjang 384
    params_list.append((idx, doc, emb))

con.executemany(
    "INSERT INTO documents VALUES (?, ?, ?)",  # DuckDB pakai ?, bukan %s
    params_list
)
# executemany: lebih efisien dari loop INSERT satu persatu
```

---

### 4.3 Diagram Alur `/chat` — RAG dengan DuckDB

```mermaid
flowchart TD
    A(["POST /chat — message"]) --> B["embed_model.encode(message)\n→ query_vector float32 x384"]
    B --> C["DuckDB\nSELECT content, array_cosine_similarity(embedding, ?)\nFROM documents ORDER BY similarity DESC LIMIT 1"]
    C --> D{"row ada?"}
    D -- "Tidak" --> E["context = ''\nsimilarity = null"]
    D -- "Ya" --> F["context = row[0]\nsimilarity = row[1]"]
    E --> G
    F --> G["Buat prompt RAG:\n'Context: {context}\n\nQuestion: {message}'"]
    G --> H["POST /v1/chat/completions\nke llama-server"]
    H --> I["return {response, context, similarity}"]

    style I fill:#16a34a,color:#fff
    style H fill:#7c3aed,color:#fff
```

### 4.3 Alur `/chat` — RAG dengan DuckDB

```python
# Langkah 1 — Embed pertanyaan user
query_vector = embed_model.encode(request.message)
# "What is the capital of Indonesia?" → [0.021, -0.134, 0.087, ...] (384 angka)

# Langkah 2 — Cari dokumen paling mirip di DuckDB
row = con.execute(
    "SELECT content, "
    "array_cosine_similarity(embedding, CAST(? AS FLOAT[384])) AS similarity "
    "FROM documents "
    "ORDER BY similarity DESC "  # makin besar makin mirip (kebalikan dari pgvector!)
    "LIMIT 1",
    [query_vector],
).fetchone()
# row = ("The capital of Indonesia is Jakarta.", 0.872)

# Langkah 3 — Ambil konteks dan similarity
context = row[0] if row else ""      # dokumen paling relevan
similarity = float(row[1]) if row else None

# Langkah 4 — Buat prompt RAG
payload = {
    "messages": [{
        "role": "user",
        # Gabungkan konteks + pertanyaan dalam satu pesan
        "content": f"Context: {context}\n\nQuestion: {request.message}"
        # Format yang dikirim ke LLM:
        # "Context: The capital of Indonesia is Jakarta.
        #
        #  Question: What is the capital of Indonesia?"
    }],
    "temperature": request.temperature,
    "max_tokens": request.max_tokens,
}

# Langkah 5 — Kirim ke llama-server
resp = await client.post(LLAMA_BASE_URL + "/v1/chat/completions", json=payload)
result = resp.json()

# Langkah 6 — Kembalikan jawaban beserta konteks yang dipakai
return {
    "response": result["choices"][0]["message"]["content"],
    "context": context,    # ← transparan: client bisa lihat konteks yang dipakai
    "similarity": similarity,  # ← seberapa mirip pertanyaan dengan dokumen
}
```

---

### 4.4 DuckDB `array_cosine_similarity` vs pgvector `<=>`

|                | DuckDB (`array_cosine_similarity`)       | pgvector (`<=>`)                        |
| -------------- | ---------------------------------------- | --------------------------------------- |
| Nilai          | 1.0 = identik, makin kecil makin jauh    | 0.0 = identik, makin besar makin jauh   |
| Sort           | `ORDER BY ... DESC` (terbesar = terbaik) | `ORDER BY ... ASC` (terkecil = terbaik) |
| Fungsi         | `array_cosine_similarity(a, b)`          | `a <=> b`                               |
| Tipe parameter | `CAST(? AS FLOAT[384])`                  | `%s` (register_vector sudah handle)     |

---

### 4.5 Mode Penyimpanan: Memory vs File

```python
DUCKDB_PATH = os.environ.get("DUCKDB_PATH", ":memory:")
con = duckdb.connect(DUCKDB_PATH)
```

| `DUCKDB_PATH`        | Perilaku                                                                      |
| -------------------- | ----------------------------------------------------------------------------- |
| `:memory:` (default) | Database hilang saat server berhenti. Dokumen di-reload tiap startup          |
| `data/p5.duckdb`     | Persisten seperti PostgreSQL. Dokumen tidak di-reload jika tabel sudah berisi |

**Mengubah `DOCUMENTS` setelah pakai file DuckDB:**
Karena dokumen hanya dimasukkan jika tabel kosong, Anda harus hapus file DuckDB dulu:
```bash
del backend\data\p5.duckdb   # Windows
rm backend/data/p5.duckdb    # Linux/Mac
uvicorn p5_rag_duckdb:app --port 8005  # restart, dokumen baru akan dimasukkan
```

---

### 4.6 Shutdown

```python
# Di lifespan, setelah yield:
con.close()   # tutup koneksi DuckDB dengan benar
              # penting terutama untuk mode file (unlock file DuckDB)
```

---

## 5. Perbandingan P5 (DuckDB) dan P6 (pgvector)

| Aspek                    | P5 (DuckDB)                            | P6 (pgvector)                           |
| ------------------------ | -------------------------------------- | --------------------------------------- |
| Tempat penyimpanan       | File DuckDB, atau memori (`:memory:`)  | PostgreSQL (server terpisah)            |
| Butuh Docker             | Tidak                                  | Ya                                      |
| Metrik kemiripan         | Cosine (`array_cosine_similarity`)     | Cosine (`<=>`)                          |
| Pencarian                | Brute force (scan semua baris)         | Brute force, bisa dipercepat index HNSW |
| Cocok untuk              | Prototipe, data lokal, analitik ringan | Data besar, banyak client, persisten    |
| Tambah dokumen lewat API | Belum (edit `DOCUMENTS`)               | Ya (`POST /add-text`)                   |

Lihat [P6-rag-pgvector.md](P6-rag-pgvector.md) untuk versi berbasis PostgreSQL.

---

## 6. Batasan yang Perlu Diketahui

- Hanya **satu** dokumen yang dikirim ke LLM (`LIMIT 1`). Pertanyaan yang butuh dua fakta dari dua dokumen tidak terjawab lengkap.
- Tidak ada ambang relevansi. Pertanyaan di luar topik tetap mendapat konteks, dan LLM bisa berhalusinasi. Nilai `similarity` bisa dipakai sebagai dasar ambang.
- Dokumen di `:memory:` hilang setiap server berhenti.

---

## 7. Troubleshooting

| Gejala                                                 | Penyebab                                        | Solusi                                               |
| ------------------------------------------------------ | ----------------------------------------------- | ---------------------------------------------------- |
| `ModuleNotFoundError: duckdb`                          | Dependensi belum terpasang                      | `pip install -r requirements.txt`                    |
| `Cannot open file ... p5.duckdb` atau `file is locked` | Dua proses memakai file DuckDB yang sama        | Hentikan server lain yang memakai file itu           |
| Dokumen lama tetap muncul setelah edit `DOCUMENTS`     | Tabel sudah berisi (isi awal hanya jika kosong) | Pakai `:memory:` atau hapus file DuckDB lalu restart |
| `similarity` `null`                                    | Tabel `documents` kosong                        | Periksa log startup dan isi `DOCUMENTS`              |
| `/chat` 503                                            | llama-server belum siap                         | Baca `backend/llama_server_p5.log`                   |
