# P1: Basic LLM & Indonesia Optimization

Sumber: [backend/p1_basic_llm.py](../backend/p1_basic_llm.py)
Prasyarat umum: lihat [00-setup.md](00-setup.md). P1 **tidak** membutuhkan Docker.

---

## 1. Tujuan

P1 adalah pola paling dasar: menerima pertanyaan, menormalkan teks bahasa Indonesia dengan **saka-nlp**, lalu meneruskannya ke **llama-server** (LLM lokal) dan mengembalikan jawabannya.

```
client ──POST /chat──► FastAPI (P1)
                         ├─ saka.normalize(message)
                         └─ POST http://127.0.0.1:8081/v1/chat/completions
                                       │
                         ◄──── jawaban ┘
```

---

## 2. Langkah Menjalankan

**Langkah 1 – Pastikan setup umum selesai** (lihat [00-setup.md](00-setup.md)): venv aktif, dependensi terpasang, model ada di `models/`.

**Langkah 2 – Jalankan server**
```bash
cd backend
venv\Scripts\activate
uvicorn p1_basic_llm:app --port 8001
```

**Langkah 3 – Tunggu log `[P1] llama-server siap.`**

**Langkah 4 – Cek kesehatan**
```bash
curl http://127.0.0.1:8001/health
```
Respons yang diharapkan: `"llama_server_ready": true`.

**Langkah 5 – Kirim pertanyaan**
```bash
curl -X POST http://127.0.0.1:8001/chat -H "Content-Type: application/json" \
  -d "{\"message\":\"Apa ibu kota Indonesia?\",\"max_tokens\":128}"
```

Struktur respons:
```json
{
  "original_input": "Apa ibu kota Indonesia?",
  "normalized_input": "...hasil saka.normalize...",
  "response": "...jawaban dari LLM..."
}
```

**Langkah 6 – Bandingkan `original_input` dan `normalized_input`.** Perbedaan di antara keduanya menunjukkan apa yang dilakukan normalisasi saka-nlp.

**Langkah 7 – Coba ubah parameter**
```bash
curl -X POST http://127.0.0.1:8001/chat -H "Content-Type: application/json" \
  -d "{\"message\":\"Ceritakan tentang Jakarta\",\"system_prompt\":\"Kamu pemandu wisata\",\"temperature\":0.2,\"max_tokens\":200}"
```

---

## 3. Endpoint

### `POST /chat`

| Field | Tipe | Default | Batas | Keterangan |
|-------|------|---------|-------|------------|
| `message` | string | – (wajib) | – | Pertanyaan user |
| `system_prompt` | string | `"You are a helpful assistant."` | – | Peran sistem; ditambah instruksi "Jawablah dalam Bahasa Indonesia yang baik." |
| `temperature` | float | `0.7` | 0.0 – 2.0 | Makin tinggi makin variatif |
| `max_tokens` | int | `256` | 1 – 2048 | Batas panjang jawaban |

### `GET /health`
Mengembalikan `app`, `llama_server_alive`, dan `llama_server_ready`.

---

## 4. Cara Kerja Kode

**a. Konfigurasi dari environment.** Setiap nilai dibaca dengan `os.environ.get(...)` sehingga bisa diubah tanpa menyentuh kode. `LLAMA_PORT` default `8081`.

**b. Menyalakan llama-server di dalam lifespan.**
`start_llama_server()` menjalankan `llama-server.exe` sebagai subprocess lalu memeriksa `/health` setiap detik sampai `200 OK` atau timeout (`LLAMA_READY_TIMEOUT`, default 60 detik). Log llama-server disimpan ke `backend/llama_server_p1.log`.

**c. Satu HTTP client yang dipakai ulang.** `state["client"]` dibuat sekali di `lifespan`, bukan setiap request.

**d. Startup yang tidak fatal.** Kalau llama-server gagal, error dicetak tetapi FastAPI tetap jalan, supaya `/health` bisa melaporkan masalahnya. Akibatnya `/chat` menjawab 503.

**e. Normalisasi lalu generasi.**
```python
normalized_message = saka.normalize(request.message)
payload = {
    "messages": [
        {"role": "system", "content": f"{request.system_prompt}. Jawablah dalam Bahasa Indonesia yang baik."},
        {"role": "user", "content": normalized_message},
    ],
    "temperature": request.temperature,
    "max_tokens": request.max_tokens,
}
```
Payload memakai format OpenAI-compatible `/v1/chat/completions` yang disediakan llama-server.

**f. Penanganan error di `/chat`:**
- llama-server tidak terhubung → 503
- respons bukan JSON → 502
- tidak ada field `choices` → 502 dengan isi respons backend

---

## 5. Troubleshooting

| Gejala | Penyebab | Solusi |
|--------|----------|--------|
| `/chat` 503 | llama-server belum siap / mati | `curl /health`, lalu baca `backend/llama_server_p1.log` |
| Jawaban terpotong | `max_tokens` terlalu kecil | Naikkan `max_tokens` (maks 2048) |
| Jawaban lambat | Berjalan di CPU | Naikkan `LLAMA_NGL` bila ada GPU |
| Port 8081 bentrok dengan modul lain | Dua modul memakai `LLAMA_PORT` sama | Jalankan satu modul, atau ganti `LLAMA_PORT` |
