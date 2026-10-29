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
| Field | Tipe | Default | Batas |
|-------|------|---------|-------|
| `message` | string | – (wajib) | – |
| `temperature` | float | `0.7` | 0.0 – 2.0 |
| `max_tokens` | int | `256` | 1 – 2048 |

Respons: `{"interaction_id": string (UUID), "response": string}`

### `POST /feedback`
| Field | Tipe | Keterangan |
|-------|------|------------|
| `interaction_id` | string | UUID dari `/chat` |
| `is_like` | bool | `true` = like, `false` = dislike |

Respons: `{"status": "success"}`

### `GET /health`
Sama dengan P1.

---

## 4. Cara Kerja Kode

**a. Tabel interaksi** (dibuat otomatis):
```sql
CREATE TABLE IF NOT EXISTS interactions (
  interaction_id TEXT PRIMARY KEY,
  prompt TEXT,
  response TEXT,
  feedback BOOLEAN,
  embedding vector(384)
);
```
- `interaction_id` adalah UUID v4 yang dibuat di server (`uuid.uuid4()`), sehingga client tidak perlu membuatnya sendiri.
- `feedback` bersifat tristate: `NULL`, `true`, atau `false`.

**b. Penyimpanan di `/chat`.** Setelah llama-server membalas, kode membuat UUID, menghitung embedding, lalu `INSERT`.

**c. Update di `/feedback`:**
```sql
UPDATE interactions SET feedback = %s WHERE interaction_id = %s;
```

**d. Perilaku yang perlu diperhatikan:** endpoint `/feedback` mengembalikan `success` walaupun `interaction_id` tidak ditemukan, karena `UPDATE` yang tidak mengubah baris tidak dianggap error. Kalau ingin 404, cek `cursor.rowcount` seperti di P7.

**e. Koneksi database dibuka per request.** Kalau database tidak tersedia, `/chat` tetap menjawab tetapi interaksi tidak tersimpan; `/feedback` mengembalikan 500.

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

| Gejala | Penyebab | Solusi |
|--------|----------|--------|
| `/feedback` 500 "Database tidak tersedia" | Postgres mati | `docker compose up -d` |
| Like tidak tersimpan | `interaction_id` salah ketik | Salin ulang UUID dari respons `/chat` |
| `interactions` kosong padahal `/chat` sukses | Insert gagal diam-diam (DB sempat putus) | Cek log `[P4] DB connection error` |
| `/chat` 503 | llama-server belum siap | Baca `backend/llama_server_p4.log` |
