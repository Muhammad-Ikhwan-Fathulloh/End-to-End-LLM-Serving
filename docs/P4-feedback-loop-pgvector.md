# P4: Feedback Loop with pgvector

Sumber: [backend/p4_feedback_pgvector.py](../backend/p4_feedback_pgvector.py)
Prasyarat umum: [00-setup.md](00-setup.md). P4 **membutuhkan** Docker (PostgreSQL + pgvector).

---

## 1. Tujuan

P4 mencatat **setiap** interaksi chat beserta embedding pertanyaannya, lalu membiarkan user memberi penilaian **like** atau **dislike** pada jawaban tertentu. Data ini bisa dipakai untuk evaluasi kualitas jawaban di kemudian hari.

Berbeda dengan P3, P4 **tidak** menjawab dari cache. Setiap request selalu dikirim ke LLM.

```
POST /chat ──► llama-server ──► simpan (id, prompt, response, embedding) ──► {interaction_id, response}
POST /feedback {interaction_id, is_like} ──► UPDATE feedback
```

---

## 2. Langkah Menjalankan

**Langkah 1 – Nyalakan PostgreSQL**
```bash
docker compose up -d
```

**Langkah 2 – Setup umum selesai** ([00-setup.md](00-setup.md)).

**Langkah 3 – Jalankan**
```bash
cd backend
venv\Scripts\activate
uvicorn p4_feedback_pgvector:app --port 8004
```
Log: `[P4] Database siap — tabel 'interactions' sudah tersedia.` lalu `[P4] llama-server siap.`

**Langkah 4 – Kirim pertanyaan dan simpan `interaction_id`**
```bash
curl -X POST http://127.0.0.1:8004/chat -H "Content-Type: application/json" \
  -d "{\"message\":\"Apa itu pgvector?\",\"max_tokens\":128}"
```
Respons:
```json
{"interaction_id": "7c1e...-uuid", "response": "..."}
```

**Langkah 5 – Beri like**
```bash
curl -X POST http://127.0.0.1:8004/feedback -H "Content-Type: application/json" \
  -d "{\"interaction_id\":\"7c1e...-uuid\",\"is_like\":true}"
```
Ganti `7c1e...-uuid` dengan nilai dari langkah 4.

**Langkah 6 – Beri dislike** dengan `"is_like": false`.

**Langkah 7 – Lihat hasilnya di pgweb** (<http://localhost:8081>):
```sql
SELECT interaction_id, LEFT(prompt, 40) AS prompt, feedback FROM interactions;
```
`feedback` berisi `NULL` (belum dinilai), `true` (like), atau `false` (dislike).

---

## 3. Endpoint

### `POST /chat`
| Field         | Tipe   | Default   | Batas     |
| ------------- | ------ | --------- | --------- |
| `message`     | string | – (wajib) | –         |
| `temperature` | float  | `0.7`     | 0.0 – 2.0 |
| `max_tokens`  | int    | `256`     | 1 – 2048  |

Respons: `{"interaction_id": string (UUID), "response": string}`

### `POST /feedback`
| Field            | Tipe   | Keterangan                       |
| ---------------- | ------ | -------------------------------- |
| `interaction_id` | string | UUID dari `/chat`                |
| `is_like`        | bool   | `true` = like, `false` = dislike |

Respons: `{"status": "success"}`

### `GET /health`
Sama dengan P1.

---

## 4. Alur Kode — Baris demi Baris

### 4.1 Startup (sama dengan P3)

Lihat [P1-basic-llm.md §4.1](P1-basic-llm.md#41-startup-apa-yang-terjadi-saat-uvicorn-dijalankan) untuk startup umum. Di P4, `lifespan` menginisialisasi DB terlebih dahulu:

```python
async def lifespan(app):
    state["client"] = httpx.AsyncClient(timeout=120.0)
    init_db()              # buat tabel interactions (jika belum ada)
    await start_llama_server()
    yield
    stop_llama_server()
    await state["client"].aclose()
```

---

### 4.2 Skema tabel dan artinya

```sql
CREATE TABLE IF NOT EXISTS interactions (
    interaction_id TEXT PRIMARY KEY,  -- UUID v4 dari server (bukan auto-increment)
    prompt TEXT,                      -- pertanyaan user asli
    response TEXT,                    -- jawaban LLM
    feedback BOOLEAN,                 -- NULL=belum dinilai, TRUE=like, FALSE=dislike
    embedding vector(384)             -- vektor pertanyaan (untuk analisis di masa depan)
);
```

**Mengapa `interaction_id` pakai TEXT (UUID) bukan SERIAL (integer)?**
Karena UUID bisa dibuat di sisi server tanpa perlu query ke DB terlebih dahulu, dan lebih aman untuk API publik (tidak bisa ditebak angkanya).

---

### 4.3 Diagram Alur `/chat`

```mermaid
flowchart TD
    A(["POST /chat — request.message"]) --> B{"llama-server ready?"}
    B -- "Tidak" --> C(["503 Service Unavailable"])
    B -- "Ya" --> D["POST /v1/chat/completions\nke llama-server — tanpa RAG"]
    D --> E["Dapat response_text dari LLM"]
    E --> F["uuid.uuid4()\n→ interaction_id unik"]
    F --> G["embed_model.encode(message)\n→ embedding float32 x384"]
    G --> H{"DB tersedia?"}
    H -- "Ya" --> I["INSERT INTO interactions\n(id, prompt, response, embedding)\nfeedback = NULL"]
    H -- "Tidak" --> J["Skip simpan\nchat tetap berjalan"]
    I --> K["return {interaction_id, response}"]
    J --> K

    style C fill:#dc2626,color:#fff
    style K fill:#16a34a,color:#fff
    style J fill:#f59e0b,color:#fff
```

### 4.3 Alur `/chat` — Tahap per Tahap

```python
# Langkah 1 — Guard
if not state.get("ready"):
    raise HTTPException(503, ...)

# Langkah 2 — Kirim ke llama-server (TANPA RAG, langsung ke LLM)
payload = {
    "messages": [{"role": "user", "content": request.message}],
    # Tidak ada system prompt, tidak ada context
    "temperature": request.temperature,
    "max_tokens": request.max_tokens,
}
resp = await client.post(LLAMA_BASE_URL + "/v1/chat/completions", json=payload)
response_text = resp.json()["choices"][0]["message"]["content"]

# Langkah 3 — Generate UUID untuk interaction ini
interaction_id = str(uuid.uuid4())
# Contoh: "7c1e9c0b-4f2a-4b3d-8c1e-9c0b4f2a4b3d"
# UUID v4: random, tidak bisa ditebak, unik secara global

# Langkah 4 — Embed pertanyaan (untuk keperluan analisis/retrieval di masa depan)
embedding = embed_model.encode(request.message)
# → array float32[384] dari model all-MiniLM-L6-v2
# Di P4, embedding ini DISIMPAN tapi TIDAK DIPAKAI untuk retrieval
# (berbeda dengan P3 yang memakai embedding untuk mencari cache)

# Langkah 5 — Simpan ke PostgreSQL
conn = get_db_connection()
if conn:                    # DB opsional! Jika mati, chat tetap berjalan
    cur.execute(
        "INSERT INTO interactions "
        "(interaction_id, prompt, response, embedding) "
        "VALUES (%s, %s, %s, %s)",
        (interaction_id, request.message, response_text, embedding)
    )
    conn.commit()
    conn.close()
# Catatan: feedback belum ada saat insert → kolom feedback = NULL secara default

# Langkah 6 — Kembalikan ke client
return {"interaction_id": interaction_id, "response": response_text}
# Client harus simpan interaction_id untuk dipakai di /feedback
```

---

### 4.4 Diagram Alur `/feedback`

```mermaid
flowchart TD
    A(["POST /feedback\n{interaction_id, is_like}"]) --> B{"DB tersedia?"}
    B -- "Tidak" --> C(["500 Internal Server Error"])
    B -- "Ya" --> D["UPDATE interactions\nSET feedback = is_like\nWHERE interaction_id = ..."]
    D --> E{"rowcount > 0?"}
    E -- "Ya — data diupdate" --> F(["return {status: success}"])
    E -- "Tidak — ID tidak ditemukan" --> G(["return {status: success}\n⚠️ silent, tidak 404"])

    style C fill:#dc2626,color:#fff
    style F fill:#16a34a,color:#fff
    style G fill:#f59e0b,color:#fff
```

### 4.4 Alur `/feedback` — Update Penilaian

```python
# Request body: {interaction_id: "uuid...", is_like: true/false}

# Langkah 1 — Koneksi ke DB (WAJIB, tidak seperti /chat)
conn = get_db_connection()
if not conn:
    raise HTTPException(500, "Database tidak tersedia.")  # feedback gagal jika DB mati

# Langkah 2 — Update kolom feedback
with conn.cursor() as cur:
    cur.execute(
        "UPDATE interactions SET feedback = %s WHERE interaction_id = %s",
        (request.is_like, request.interaction_id)
    )
    # is_like = True  → feedback = TRUE (like)
    # is_like = False → feedback = FALSE (dislike)
conn.commit()
conn.close()

return {"status": "success"}
# ⚠️ PERHATIAN: "success" dikembalikan bahkan jika interaction_id tidak ditemukan!
# UPDATE yang tidak mengubah baris mana pun tidak dianggap error di PostgreSQL.
# Untuk mendapatkan 404, cek: if cur.rowcount == 0: raise HTTPException(404)
```

---

### 4.5 Perbedaan Utama P4 vs P3

| Aspek                   | P3 (Semantic Cache)              | P4 (Feedback Loop)             |
| ----------------------- | -------------------------------- | ------------------------------ |
| Embedding dipakai untuk | Pencarian cache                  | Disimpan saja (untuk analisis) |
| Setiap request ke LLM?  | Tidak (bisa dari cache)          | **Selalu**                     |
| Endpoint tambahan       | —                                | `/feedback`                    |
| Tabel DB                | `semantic_cache`                 | `interactions`                 |
| Respons `/chat`         | `{response, cached, similarity}` | `{response, interaction_id}`   |

---

### 4.6 Cara Baca Data Feedback

```sql
-- Lihat semua interaksi dengan feedbacknya:
SELECT interaction_id, LEFT(prompt, 40), response, feedback
FROM interactions
ORDER BY interaction_id;

-- Hitung statistik:
SELECT
    COUNT(*) FILTER (WHERE feedback = true)  AS likes,
    COUNT(*) FILTER (WHERE feedback = false) AS dislikes,
    COUNT(*) FILTER (WHERE feedback IS NULL) AS belum_dinilai,
    ROUND(COUNT(*) FILTER (WHERE feedback = true)::numeric /
          NULLIF(COUNT(*) FILTER (WHERE feedback IS NOT NULL), 0) * 100, 1) AS like_pct
FROM interactions;
```

---

## 5. Contoh Analisis Sederhana

Hitung rasio like dari SQL:
```sql
SELECT
  COUNT(*) FILTER (WHERE feedback = true)  AS likes,
  COUNT(*) FILTER (WHERE feedback = false) AS dislikes,
  COUNT(*) FILTER (WHERE feedback IS NULL) AS belum_dinilai
FROM interactions;
```

Metrik serupa dengan endpoint otomatis tersedia di P7 (`/metrics/offline`).

---

## 6. Troubleshooting

| Gejala                                       | Penyebab                                 | Solusi                                |
| -------------------------------------------- | ---------------------------------------- | ------------------------------------- |
| `/feedback` 500 "Database tidak tersedia"    | Postgres mati                            | `docker compose up -d`                |
| Like tidak tersimpan                         | `interaction_id` salah ketik             | Salin ulang UUID dari respons `/chat` |
| `interactions` kosong padahal `/chat` sukses | Insert gagal diam-diam (DB sempat putus) | Cek log `[P4] DB connection error`    |
| `/chat` 503                                  | llama-server belum siap                  | Baca `backend/llama_server_p4.log`    |
