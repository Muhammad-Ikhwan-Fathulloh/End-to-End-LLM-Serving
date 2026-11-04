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

| Field           | Tipe   | Default                          | Batas     | Keterangan                                                                    |
| --------------- | ------ | -------------------------------- | --------- | ----------------------------------------------------------------------------- |
| `message`       | string | – (wajib)                        | –         | Pertanyaan user                                                               |
| `system_prompt` | string | `"You are a helpful assistant."` | –         | Peran sistem; ditambah instruksi "Jawablah dalam Bahasa Indonesia yang baik." |
| `temperature`   | float  | `0.7`                            | 0.0 – 2.0 | Makin tinggi makin variatif                                                   |
| `max_tokens`    | int    | `256`                            | 1 – 2048  | Batas panjang jawaban                                                         |

### `GET /health`
Mengembalikan `app`, `llama_server_alive`, dan `llama_server_ready`.

---

## 4. Alur Kode — Baris demi Baris

### 4.1 Startup: apa yang terjadi saat `uvicorn` dijalankan?

```mermaid
flowchart TD
    A(["uvicorn p1_basic_llm:app --port 8001"]) --> B["load_dotenv() — baca .env"]
    B --> C["Baca konstanta\nLLAMA_PORT · LLAMA_NGL · LLAMA_THREADS"]
    C --> D["lifespan() dipanggil"]
    D --> E["Buat httpx.AsyncClient\ndisimpan di state['client']"]
    E --> F["start_llama_server()"]
    F --> G{"llama-server.exe\ndan model .gguf ada?"}
    G -- "Tidak" --> H(["RuntimeError — file tidak ditemukan"])
    G -- "Ya" --> I["subprocess.Popen\nstdout+stderr → llama_server_p1.log"]
    I --> J["Loop polling GET /health\nsetiap 1 detik"]
    J --> K{"Hasil poll?"}
    K -- "process mati" --> L(["RuntimeError — server crash"])
    K -- "GET /health = 200 OK" --> M["state['ready'] = True"]
    K -- "Timeout 60 dtk" --> N(["RuntimeError — tidak siap"])
    M --> O(["FastAPI siap menerima request"])

    style O fill:#16a34a,color:#fff
    style H fill:#dc2626,color:#fff
    style L fill:#dc2626,color:#fff
    style N fill:#dc2626,color:#fff
```

**Mengapa `127.0.0.1` bukan `localhost`?**
Di Windows, `localhost` kadang di-resolve ke `::1` (IPv6) lebih dulu, sementara llama-server hanya listen di IPv4. Akibatnya health-check lambat atau gagal walaupun server sudah hidup.

**Mengapa `state = {"process", "ready", "client"}`?**
FastAPI berjalan asinkron dan bisa menerima banyak request sekaligus. Dictionary `state` dipakai sebagai "memori bersama" antar-request tanpa perlu class global.

**Mengapa `httpx.AsyncClient` dibuat sekali (bukan per request)?**
Membuka koneksi TCP baru setiap request mahal. Satu client yang di-reuse membuat koneksi ke llama-server tetap hidup (HTTP keep-alive), sehingga latency lebih rendah.

---

### 4.2 Alur `/chat` — setiap request

```mermaid
flowchart TD
    A(["POST /chat {message, system_prompt, temperature, max_tokens}"]) --> B{"state['ready']?"}
    B -- "False" --> C(["503 — llama-server belum siap"])
    B -- "True" --> D["saka.normalize(message)\n'gmn kabar?' → 'bagaimana kabar?'"]
    D --> E["Buat payload OpenAI-compatible\nrole:system = system_prompt + instruksi ID\nrole:user = normalized_message"]
    E --> F["POST /v1/chat/completions\nke llama-server :8081"]
    F -- "ConnectError" --> G(["503 — llama-server mati"])
    F -- "Bukan JSON" --> H(["502 — respons tidak valid"])
    F -- "OK" --> I["Ambil choices[0].message.content"]
    I --> J(["return {original_input, normalized_input, response}"])

    style C fill:#dc2626,color:#fff
    style G fill:#dc2626,color:#fff
    style H fill:#dc2626,color:#fff
    style J fill:#16a34a,color:#fff
    style D fill:#0284c7,color:#fff
```

```python
# Langkah 1 — Guard: pastikan llama-server sudah siap
if not state.get("ready"):          # state["ready"] = True hanya setelah polling sukses
    raise HTTPException(503, ...)   # kembalikan 503 ke client

# Langkah 2 — Normalisasi bahasa Indonesia
normalized_message = saka.normalize(request.message)
# Contoh: "gmn kabar?" → "bagaimana kabar?"
# saka-nlp mendukung: singkatan, typo umum, kata gaul Bahasa Indonesia

# Langkah 3 — Buat payload OpenAI-compatible
payload = {
    "messages": [
        {
            "role": "system",
            "content": f"{request.system_prompt}. Jawablah dalam Bahasa Indonesia yang baik."
            # system_prompt default: "You are a helpful assistant."
            # instruksi Bahasa Indonesia selalu ditambahkan di belakang
        },
        {
            "role": "user",
            "content": normalized_message   # teks yang sudah dinormalisasi
        },
    ],
    "temperature": request.temperature,   # 0.7 default — semakin tinggi semakin kreatif
    "max_tokens": request.max_tokens,     # 256 default — batas panjang jawaban
}

# Langkah 4 — Kirim ke llama-server (OpenAI-compatible endpoint)
resp = await client.post(
    f"http://127.0.0.1:{LLAMA_PORT}/v1/chat/completions",
    json=payload
)
# ← await: tidak memblokir event loop, request lain bisa diproses bersamaan

# Langkah 5 — Parse JSON respons
result = resp.json()
# Format respons llama-server:
# {
#   "choices": [
#     { "message": { "content": "Jawaban LLM di sini" } }
#   ]
# }

# Langkah 6 — Kembalikan ke client
return {
    "original_input": request.message,       # teks asli dari user
    "normalized_input": normalized_message,  # teks setelah normalisasi
    "response": result["choices"][0]["message"]["content"],  # jawaban LLM
}
```

---

### 4.3 Alur `/health`

```python
process = state.get("process")          # subprocess llama-server
alive = process is not None             # subprocess ada...
        and process.poll() is None      # ...dan belum berhenti (poll() = None artinya masih jalan)
return {
    "app": "ok",                        # FastAPI sendiri selalu "ok" jika sampai sini
    "llama_server_alive": alive,        # apakah proses llama-server masih hidup
    "llama_server_ready": state["ready"] # apakah polling health berhasil saat startup
}
```

---

### 4.4 Shutdown: apa yang terjadi saat server dihentikan?

```python
def stop_llama_server():
    process = state.get("process")
    if process and process.poll() is None:  # masih jalan?
        process.terminate()                  # kirim SIGTERM
        try:
            process.wait(timeout=5)          # tunggu 5 detik biarkan process selesai
        except subprocess.TimeoutExpired:
            process.kill()                   # paksa matikan dengan SIGKILL
```
Setelah `yield` di `lifespan`, FastAPI memanggil `stop_llama_server()` dan `client.aclose()` secara otomatis.

---

### 4.5 Hirarki Error di `/chat`

| Kondisi                   | HTTP Status | Penyebab                                       |
| ------------------------- | ----------- | ---------------------------------------------- |
| `state["ready"] = False`  | **503**     | llama-server belum siap / gagal start          |
| `httpx.ConnectError`      | **503**     | llama-server mati saat request masuk           |
| Respons bukan JSON valid  | **502**     | llama-server mengembalikan HTML error / crash  |
| Tidak ada field `choices` | **502**     | Format respons tidak terduga dari llama-server |

---

## 5. Troubleshooting

| Gejala                              | Penyebab                            | Solusi                                                  |
| ----------------------------------- | ----------------------------------- | ------------------------------------------------------- |
| `/chat` 503                         | llama-server belum siap / mati      | `curl /health`, lalu baca `backend/llama_server_p1.log` |
| Jawaban terpotong                   | `max_tokens` terlalu kecil          | Naikkan `max_tokens` (maks 2048)                        |
| Jawaban lambat                      | Berjalan di CPU                     | Naikkan `LLAMA_NGL` bila ada GPU                        |
| Port 8081 bentrok dengan modul lain | Dua modul memakai `LLAMA_PORT` sama | Jalankan satu modul, atau ganti `LLAMA_PORT`            |
