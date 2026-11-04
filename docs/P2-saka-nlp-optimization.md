# P2: Dedicated Saka-NLP Optimization

Sumber: [backend/p2_saka_id_optimization.py](../backend/p2_saka_id_optimization.py)
Prasyarat umum: lihat [00-setup.md](00-setup.md). P2 **tidak** membutuhkan Docker.

---

## 1. Tujuan

P2 adalah varian P1 yang difokuskan pada **normalisasi bahasa Indonesia** dan **gaya jawaban formal**. Perbedaan utamanya:

| Aspek                       | P1                                   | P2                                   |
| --------------------------- | ------------------------------------ | ------------------------------------ |
| `system_prompt` dari client | Ya                                   | **Tidak** (tetap, formal dan santun) |
| `temperature` default       | 0.7                                  | **0.5** (jawaban lebih konsisten)    |
| Nama field request          | `message`                            | `message` (sama)                     |
| Nama field respons          | `original_input`, `normalized_input` | `original`, `normalized`             |
| Port default llama-server   | 8081                                 | **8082**                             |

```
client ──POST /chat──► FastAPI (P2)
                         ├─ saka.normalize(message)
                         ├─ system: "Jawablah dalam Bahasa Indonesia yang formal dan santun."
                         └─ POST http://127.0.0.1:8082/v1/chat/completions
```

---

## 2. Langkah Menjalankan

**Langkah 1 – Setup umum selesai** ([00-setup.md](00-setup.md)).

**Langkah 2 – Jalankan**
```bash
cd backend
venv\Scripts\activate
uvicorn p2_saka_id_optimization:app --port 8002
```

**Langkah 3 – Tunggu log `[P2] llama-server siap.`**

**Langkah 4 – Cek kesehatan**
```bash
curl http://127.0.0.1:8002/health
```

**Langkah 5 – Kirim pertanyaan dengan ejaan tidak baku**
```bash
curl -X POST http://127.0.0.1:8002/chat -H "Content-Type: application/json" \
  -d "{\"message\":\"gmn cara biar tidur nyenyak?\",\"max_tokens\":150}"
```

Struktur respons:
```json
{
  "original": "gmn cara biar tidur nyenyak?",
  "normalized": "...hasil saka.normalize...",
  "response": "...jawaban formal..."
}
```

**Langkah 6 – Bandingkan P1 dan P2 untuk pertanyaan yang sama.** Jalankan P1 (port 8001) dengan pertanyaan yang sama, lalu catat perbedaan gaya jawabannya. Ingat: hanya satu modul yang boleh berjalan sekaligus (lihat [00-setup.md](00-setup.md) bagian 5).

---

## 3. Endpoint

### `POST /chat`

| Field         | Tipe   | Default   | Batas     |
| ------------- | ------ | --------- | --------- |
| `message`     | string | – (wajib) | –         |
| `temperature` | float  | `0.5`     | 0.0 – 2.0 |
| `max_tokens`  | int    | `256`     | 1 – 2048  |

### `GET /health`
Sama dengan P1.

---

## 4. Alur Kode — Baris demi Baris

Struktur P2 **identik** dengan P1 (lifespan, startup, polling, shutdown). Yang berbeda hanya di endpoint `/chat`. Baca [P1-basic-llm.md §4](P1-basic-llm.md#4-alur-kode--baris-demi-baris) untuk penjelasan startup lengkap.

### 4.1 Perbedaan Request Model

```python
# P1 — user bisa atur system_prompt:
class ChatRequest(BaseModel):
    message: str
    system_prompt: str = "You are a helpful assistant."  # ← bisa di-override
    temperature: float = Field(0.7, ...)

# P2 — system_prompt dihapus dari model:
class IDChatRequest(BaseModel):
    message: str
    temperature: float = Field(0.5, ...)  # ← default lebih rendah (lebih konsisten)
    # max_tokens tetap 256
```

Menghapus `system_prompt` dari request model memastikan **tidak ada client yang bisa mengubah gaya jawaban**. Cocok untuk layanan publik yang harus konsisten formal.

---

### 4.2 Diagram Alur `/chat`

```mermaid
flowchart TD
    A(["POST /chat {message, temperature, max_tokens}"]) --> B{"state['ready']?"}
    B -- "False" --> C(["503 — llama-server belum siap"])
    B -- "True" --> D["saka.normalize(message)\nNormalisasi bahasa Indonesia"]
    D --> E["Buat payload\nrole:system = 'Jawablah dalam Bahasa Indonesia yang formal dan santun.'\nrole:user = normalized"]
    E --> F["POST /v1/chat/completions\nke llama-server :8082\ntemperature default = 0.5"]
    F --> G(["return {original, normalized, response}"])

    style C fill:#dc2626,color:#fff
    style G fill:#16a34a,color:#fff
    style E fill:#0284c7,color:#fff
```

### 4.2 Alur `/chat` — Tahap per Tahap

```python
# Langkah 1 — Guard (sama dengan P1)
if not state.get("ready"):
    raise HTTPException(503, ...)

# Langkah 2 — Normalisasi
normalized = saka.normalize(request.message)
# Contoh transformasi saka-nlp:
#   "gmn cara biar tidur nyenyak?"  → "bagaimana cara agar tidur nyenyak?"
#   "gpp kok"                       → "tidak apa-apa kok"
#   "mau tanya dong"                → "mau bertanya dong"

# Langkah 3 — Payload dengan system prompt TETAP
payload = {
    "messages": [
        {
            "role": "system",
            # Di P1: "{system_prompt}. Jawablah dalam Bahasa Indonesia yang baik."
            # Di P2: di-hardcode, tidak bisa diubah dari luar
            "content": "Jawablah dalam Bahasa Indonesia yang formal dan santun."
        },
        {
            "role": "user",
            "content": normalized   # teks yang sudah dinormalisasi
        },
    ],
    "temperature": request.temperature,  # default 0.5 (lebih deterministik dari P1=0.7)
    "max_tokens": request.max_tokens,
}

# Langkah 4–6 identik dengan P1:
# POST /v1/chat/completions → parse JSON → kembalikan {"original", "normalized", "response"}
```

---

### 4.3 Mengapa temperature 0.5 bukan 0.7 seperti P1?

| Temperature | Efek pada jawaban                                                |
| ----------- | ---------------------------------------------------------------- |
| 0.0 – 0.3   | Sangat deterministik, hampir selalu sama untuk input yang sama   |
| 0.5         | ✅ **P2** — Konsisten tapi tidak kaku, cocok untuk jawaban formal |
| 0.7         | ✅ **P1** — Lebih variatif, cocok untuk percakapan umum           |
| 1.0+        | Kreatif/random, bisa tidak konsisten                             |

---

### 4.4 Perbedaan Nama Field Respons

```
P1:  { "original_input": ..., "normalized_input": ..., "response": ... }
P2:  { "original": ...,       "normalized": ...,        "response": ... }
```

Nama yang lebih pendek di P2 bukan bug — ini desain yang disengaja untuk API yang lebih ringkas.

---

### 4.5 Alur error identik dengan P1

Untuk penjelasan error 503/502, lihat [P1-basic-llm.md §4.5](P1-basic-llm.md#45-hirarki-error-di-chat).

---

## 5. Troubleshooting

| Gejala                              | Penyebab                     | Solusi                                          |
| ----------------------------------- | ---------------------------- | ----------------------------------------------- |
| Jawaban tidak sesuai bahasa         | Prompt sistem di-hardcode    | Ubah string di `payload["messages"][0]`         |
| `normalized` sama dengan `original` | Teks sudah baku              | Normal, bukan error                             |
| `/chat` 503                         | llama-server belum siap      | Cek `/health` dan `backend/llama_server_p2.log` |
| Port 8082 bentrok                   | Modul lain memakai port sama | Lihat [00-setup.md](00-setup.md) bagian 5       |
