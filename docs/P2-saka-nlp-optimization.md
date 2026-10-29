# P2: Dedicated Saka-NLP Optimization

Sumber: [backend/p2_saka_id_optimization.py](../backend/p2_saka_id_optimization.py)
Prasyarat umum: lihat [00-setup.md](00-setup.md). P2 **tidak** membutuhkan Docker.

---

## 1. Tujuan

P2 adalah varian P1 yang difokuskan pada **normalisasi bahasa Indonesia** dan **gaya jawaban formal**. Perbedaan utamanya:

| Aspek | P1 | P2 |
|-------|----|----|
| `system_prompt` dari client | Ya | **Tidak** (tetap, formal dan santun) |
| `temperature` default | 0.7 | **0.5** (jawaban lebih konsisten) |
| Nama field request | `message` | `message` (sama) |
| Nama field respons | `original_input`, `normalized_input` | `original`, `normalized` |
| Port default llama-server | 8081 | **8082** |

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

| Field | Tipe | Default | Batas |
|-------|------|---------|-------|
| `message` | string | – (wajib) | – |
| `temperature` | float | `0.5` | 0.0 – 2.0 |
| `max_tokens` | int | `256` | 1 – 2048 |

### `GET /health`
Sama dengan P1.

---

## 4. Cara Kerja Kode

Bagian yang berbeda dari P1 hanya satu:

```python
normalized = saka.normalize(request.message)

payload = {
    "messages": [
        {"role": "system", "content": "Jawablah dalam Bahasa Indonesia yang formal dan santun."},
        {"role": "user", "content": normalized},
    ],
    ...
}
```

- Prompt sistem di-hardcode, sehingga setiap jawaban konsisten bergaya formal.
- Setiap request ke llama-server memakai `normalized`, bukan teks asli.
- Logika lifespan, startup llama-server, dan penanganan error **identik** dengan P1. Untuk penjelasan rinci, baca [P1-basic-llm.md](P1-basic-llm.md#4-cara-kerja-kode).

---

## 5. Troubleshooting

| Gejala | Penyebab | Solusi |
|--------|----------|--------|
| Jawaban tidak sesuai bahasa | Prompt sistem di-hardcode | Ubah string di `payload["messages"][0]` |
| `normalized` sama dengan `original` | Teks sudah baku | Normal, bukan error |
| `/chat` 503 | llama-server belum siap | Cek `/health` dan `backend/llama_server_p2.log` |
| Port 8082 bentrok | Modul lain memakai port sama | Lihat [00-setup.md](00-setup.md) bagian 5 |
