# Product Requirements Document

## Face Similarity API — target migrasi Go

**Status:** Baseline produk yang sedang berjalan  
**Snapshot:** branch `feature/windows-control-panel`, commit `106b0a4`  
**Versi aplikasi:** `1.0.0`  
**Tanggal dokumen:** 2026-12-06  

## 1. Ringkasan produk

Face Similarity API adalah service HTTP stateless untuk mendukung aplikasi Laravel ESAS. Service menerima lima foto referensi dan satu video atau foto capture, kemudian mengembalikan skor kemiripan wajah, keputusan `match`/`no_match`/`inconclusive`, dan — bila diminta — hasil liveness berbasis challenge.

Codebase yang sama juga melayani dua workload terpisah:

- **Speech:** speech-to-text lokal berbasis faster-whisper dan text-to-speech berbasis Edge provider.
- **OCR:** pembacaan PNG/PDF, termasuk ekstraksi field terstruktur dengan verifikasi ulang dan provenance.

Di production workload dijalankan sebagai proses terpisah. `FSA_RUNTIME_ROLE=all` hanya untuk development/test.

## 2. Masalah yang diselesaikan

1. Aplikasi Laravel membutuhkan verifikasi wajah yang konsisten dan dapat dipanggil server-to-server.
2. Verifikasi video perlu membedakan kemiripan identitas dari bukti gerakan sederhana.
3. Audio perlu dikonversi menjadi teks atau MP3 tanpa membuat kontrak aplikasi bergantung pada identifier provider.
4. Dokumen PNG/PDF perlu dibaca secara bounded, terisolasi, dan tanpa menyimpan file setelah request.
5. Ekstraksi field tidak boleh mengarang nilai. Nilai yang tidak terbukti berasal dari teks dokumen harus menjadi `null` dengan alasan yang dapat ditindaklanjuti.

## 3. Tujuan

### Tujuan produk

- Menyediakan endpoint Face, Liveness, Speech, dan OCR yang stabil untuk aplikasi pemanggil.
- Menjaga data biometrik, audio, dan dokumen tetap ephemeral.
- Menyediakan batas ukuran, waktu, concurrency, dan queue agar workload CPU/native tidak menghabiskan host.
- Menyediakan error code yang dapat dibedakan oleh pemanggil tanpa parsing pesan bahasa manusia.
- Menyediakan readiness probe yang aman untuk load balancer/orchestrator.
- Memungkinkan migrasi implementasi ke Go tanpa perubahan kontrak eksternal.

### Tujuan migrasi Go

- Mempertahankan byte-level OpenAPI dan semantik response/error yang sudah digunakan aplikasi Laravel.
- Mempertahankan pemisahan runtime dan isolasi library native.
- Mempertahankan kebijakan keamanan, cleanup, disconnect handling, dan admission control.
- Memungkinkan pengujian contract, differential, dan load sebelum cutover.

## 4. Bukan tujuan

- Membuat database, session, queue persisten, atau cache persisten.
- Menjadikan `/face/verify-image` sebagai liveness check.
- Mengganti provider/model tanpa evaluasi dan keputusan eksplisit.
- Menafsirkan isi dokumen bisnis di dalam service OCR.
- Menyediakan anti-spoofing lengkap terhadap deepfake real-time.
- Membiarkan provider Face, Speech, atau TTS memilih model/hardware secara otomatis berdasarkan request.

## 5. Pengguna dan sistem terkait

| Aktor | Kebutuhan |
|---|---|
| Laravel tenancy/attendance app | Memanggil Face/Liveness, menerima `passed`, menyimpan hasil bisnis di sistemnya sendiri. |
| Laravel workflow/AI features | Memanggil Speech dan OCR sebagai service internal. |
| Operator/deployer | Memprovision model/data bahasa, mengatur environment, memantau readiness. |
| Load balancer/nginx | Mengarahkan request berdasarkan prefix runtime, membatasi sender/workspace, menyediakan TLS. |
| Orchestrator/monitor | Memanggil `/health`, `/ocr/ready`, atau `/speech/ready` tanpa API key. |
| Admin Windows | Menjalankan dan memonitor engine melalui control panel/WinSW. |

## 6. Ruang lingkup fitur

### 6.1 Face similarity

- Menerima tepat lima foto referensi pada konfigurasi default.
- Menerima video untuk scoring per frame.
- Memilih wajah paling mirip terhadap referensi ketika satu frame berisi beberapa wajah.
- Menghasilkan skor agregat dari top-K frame terbaik.
- Menghasilkan laporan referensi, laporan video, threshold yang dipakai, warning, dan waktu proses.
- Menyediakan `include_best_frame` secara opsional.
- Mendukung provider default OpenCV YuNet + SFace dan provider legacy InsightFace `buffalo_l` bila dipilih eksplisit.
- Tidak mengunduh model saat request.

### 6.2 Liveness challenge

- Menerbitkan action acak yang ditandatangani HMAC.
- Menyimpan semua state challenge di token; service tetap stateless.
- Memastikan action berbeda sumbu agar baseline median tidak rusak.
- Memeriksa action berurutan menggunakan cursor yang hanya maju.
- Menyatukan hasil Face dan Liveness pada `passed` untuk endpoint video.
- Menolak token invalid, kosong, atau expired.

### 6.3 Speech

- STT multipart untuk WAV, MP3, AAC, M4A/MP4, OGG/Opus, FLAC, dan WebM sesuai decoder/allow-list.
- Language opsional dengan allow-list ISO code.
- Segment bertimestamp opsional.
- TTS JSON dengan text, alias voice, rate, dan volume.
- Response TTS selalu MP3 (`audio/mpeg`).
- Voice alias adalah kontrak publik; provider voice identifier tidak boleh keluar ke client.
- Capabilities dan readiness berasal dari konfigurasi/status, bukan request ke client.
- Model STT diprovision offline dan diverifikasi manifest; Edge TTS tetap memiliki dependency provider sesuai implementasi aktif.

### 6.4 OCR dokumen

- Menerima PNG atau PDF.
- Menentukan tipe berdasarkan bytes/decoder, bukan filename atau Content-Type saja.
- PDF native text, OCR, atau hybrid per halaman.
- Detail response `page`, `line`, atau `word`.
- Mengembalikan posisi sebagai pecahan halaman dengan origin kiri atas.
- Menjalankan Tesseract sebagai child process.
- Menjalankan PDFium di child process terisolasi secara default.
- Menghapus working directory request pada cleanup.
- Menyediakan `/ocr/ready` tanpa API key.

### 6.5 OCR field extraction

- Menerima schema dinamis terbatas, bukan JSON Schema umum.
- Mendukung scalar, nested object, array/table, type, alias, dan subset pattern/derive yang disetujui.
- Mengembalikan hanya field yang diminta di `data`.
- Menaruh provenance, status, candidate, evidence, reread, semantic status, dan timing di `meta`.
- Memastikan nilai diterima hanya jika berasal dari teks halaman.
- Mengembalikan `null` untuk `not_found`, `ambiguous`, `conflict`, `invalid`, atau `low_confidence`.
- Model embedding hanya untuk ranking label, bukan sumber nilai.

### 6.6 Deployment/control panel

- Menyediakan unit systemd Face, Speech, dan OCR.
- Menyediakan nginx routing dan rate/concurrency zones.
- Menyediakan Windows control panel untuk start/stop/restart/status/log/supervisor.
- Menyediakan packaging/frozen build dan verifikasi hash tool yang diperlukan.

## 7. Kontrak endpoint

Prefix default adalah `/api/v1`.

| Method | Endpoint | Auth | Ringkasan | Output utama |
|---|---|---:|---|---|
| POST | `/face/verify` | Ya | 5 foto + video, optional challenge | `VerificationResponse` |
| POST | `/face/verify-image` | Ya | 5 foto + satu foto | `ImageVerificationResponse` |
| POST | `/liveness/challenge` | Ya | Terbitkan challenge HMAC | `ChallengeResponse` |
| POST | `/liveness/verify` | Ya | Verifikasi video terhadap token | `LivenessResponse` |
| GET | `/health` | Tidak | Kontrak health Face | `HealthResponse` |
| POST | `/speech/transcribe` | Ya | Audio ke teks | `TranscriptionResponse` |
| POST | `/speech/synthesize` | Ya | Text ke MP3 | binary MP3 |
| GET | `/speech/voices` | Ya | Alias voice aktif | `VoicesResponse` |
| GET | `/speech/capabilities` | Ya | Kapabilitas STT/TTS | `SpeechCapabilitiesResponse` |
| GET | `/speech/ready` | Tidak | Readiness tiap fitur | `SpeechReadiness` |
| POST | `/ocr/extract` | Ya | PNG/PDF ke halaman teks | `OcrResponse` |
| POST | `/ocr/extract-fields` | Ya | PNG/PDF ke field schema | `FieldsResponse` |
| GET | `/ocr/extract-fields/capabilities` | Ya | Kosakata/batas field | `FieldsCapabilities` |
| GET | `/ocr/ready` | Tidak | Readiness OCR | `OcrReadiness` |

Endpoint `/`, `/demo`, `/docs`, `/redoc`, dan `/openapi.json` dapat tersedia di aplikasi development, tetapi harus diblokir menjadi 404 oleh nginx production.

## 8. Aturan keputusan Face

### Video

```text
K = min(number_of_face_frames, max(3, ceil(0.3 × sampled_frames)))
score = mean(top-K frame similarities)
match = score >= match_threshold AND match_ratio >= min_match_ratio
```

Decision menjadi `inconclusive` bila frame berwajah kurang dari minimum, skor berada di sekitar threshold sesuai `inconclusive_band`, atau skor melewati threshold tetapi rasio frame tidak cukup.

Default kontrak saat snapshot ini: `match_threshold=0.38`, `frame_match_threshold=0.38`, `min_match_ratio=0.60`, `top_k_ratio=0.30`, `top_k_min_frames=3`, `min_frames_with_face=3`, `inconclusive_band=0.03`.

### Still image

```text
score = mean(top-3 reference similarities)
match = score >= match_threshold AND matched_references >= 3
```

Still tidak memiliki blok `liveness` dan tidak boleh diperlakukan sebagai bukti kehadiran.

## 9. Aturan keputusan `passed`

- Video tanpa challenge: `passed` mengikuti hasil Face match.
- Video dengan challenge: `passed = face_match AND liveness.live`.
- Still: `passed` hanya mengikuti Face match terhadap reference set.
- Client harus gate pada `passed`, bukan pada `match` atau `score` saja.

## 10. Keamanan dan privasi

- Semua endpoint berbiaya CPU, kecuali probe terbuka, wajib memakai `X-API-Key` melalui `GuardDep`.
- API key tidak boleh masuk log; log hanya menyebut label caller.
- Jika key tidak dikonfigurasi, service production menjawab 503; `FSA_DEBUG=true` adalah jalur development yang eksplisit.
- CORS bukan access control.
- Upload multipart dapat diparse sebelum dependency auth berjalan; reverse proxy wajib membatasi body dan sender.
- File upload, audio, video, dan dokumen hanya temporer dan dihapus pada `finally`/cleanup.
- Secret challenge harus identik pada semua worker; challenge replay dicegah oleh pemanggil dengan `challenge_id` dari payload token.
- PDFium dijalankan terisolasi sebagai proses anak secara default.
- Tesseract dipanggil dengan argv list dan environment terkontrol.

## 11. Non-functional requirements

| ID | Requirement |
|---|---|
| NFR-01 | API tetap stateless dan tidak memerlukan database. |
| NFR-02 | Inference/decoding CPU-bound tidak boleh memblokir event loop/HTTP accept loop. |
| NFR-03 | Setiap workload memiliki semaphore/queue/deadline sendiri. |
| NFR-04 | Request penuh ditolak dengan error JSON stabil, bukan partial result diam-diam. |
| NFR-05 | Client disconnect menghentikan pekerjaan pada safe point; native call yang sedang berjalan boleh selesai lalu hasil dibuang. |
| NFR-06 | Readiness menjelaskan status tanpa membocorkan path, secret, atau pesan library mentah. |
| NFR-07 | Error memiliki status HTTP, code stabil, details machine-readable, dan `Retry-After` bila relevan. |
| NFR-08 | Contract tests Go dan Python harus membandingkan OpenAPI, response, dan error behavior. |
| NFR-09 | Tidak ada download model dari request production. |
| NFR-10 | Sistem produksi harus diletakkan di belakang reverse proxy. |

## 12. Acceptance criteria migrasi

Migrasi dianggap siap canary jika seluruh poin berikut terpenuhi:

1. OpenAPI runtime Go dibandingkan dengan baseline Python dan tidak ada breaking change tanpa approval.
2. Laravel client dapat berpindah endpoint tanpa perubahan payload atau interpretasi `passed`.
3. Golden tests Face/Liveness lulus untuk keputusan, threshold report, dan action order.
4. Golden tests Speech lulus untuk validation, segment, voice alias, output headers, dan error code.
5. Golden tests OCR lulus untuk page/line/word, bounding box, native/OCR/hybrid, request id, dan cleanup.
6. Golden tests field extraction membuktikan nilai tidak berasal dari luar teks halaman.
7. Load tests membuktikan queue, semaphore, `503 busy`, `429 rate_limited`, dan `Retry-After`.
8. Security tests membuktikan route guarded, endpoint probe terbuka, no-key default closed, dan nginx exposure.
9. Provisioning offline diuji untuk model Face/STT/semantic dan language data OCR.
10. Canary dan rollback berjalan tanpa kehilangan service Python.

## 13. Sumber kebenaran

- API schema: `app/schemas/` dan route annotations.
- Runtime/config: `app/core/config.py`, `.env.example`, `deploy/env/`.
- Keputusan Speech: `SPEECH_MODULE_PLAN.md`, khususnya bagian R.
- Deployment: `deploy/nginx/`, `deploy/systemd/`, dan README bagian Deployment.
- Test behavior: `tests/`, terutama test access, lifecycle, limits, isolation, dan contract.

