# Changelog

Dokumen ini mencatat baseline product/repository dan perubahan yang relevan terhadap migrasi Go. Riwayat tidak menggantikan `git log`; commit dicantumkan bila terlihat dari snapshot.

## [1.0.0] — current baseline

### Added

- FastAPI stateless Face Similarity API dengan Face + Liveness.
- OpenCV YuNet + SFace sebagai provider Face default; InsightFace `buffalo_l` sebagai provider legacy eksplisit.
- Signed HMAC liveness challenge dengan action order dan axis-aware pool.
- `POST /face/verify-image` untuk still verification tanpa klaim liveness.
- Runtime roles `face`, `speech`, `ocr`, dan `all`.
- Speech STT berbasis faster-whisper dan TTS berbasis Edge melalui Protocol/provider boundary.
- Voice aliases yang menyembunyikan provider voice identifiers dari client.
- OCR PNG/PDF dengan Tesseract child process dan PDFium process isolation.
- OCR field extraction dengan schema vocabulary terbatas, table handling, derive, semantic ranking opsional, reread, glyph check, dan provenance.
- Readiness endpoints untuk Speech dan OCR.
- Nginx/systemd deployment templates untuk tiga runtime.
- Windows control panel, engine host, packaging, dan smoke/build artifacts.

### Security and reliability

- API key guard closed-by-default.
- Caller-label logging tanpa mencatat API key.
- Application fixed-window rate limiter dan bounded inference/processing queues.
- `Retry-After` pada rate limit dan service busy.
- Per-request temporary file/workdir cleanup.
- Client disconnect safe-point handling.
- Image/video/audio/document size, pixel, page, output, deadline, dan model readiness checks.
- Nginx sender/workspace limits dan production 404 fallback untuk UI/docs.
- Systemd process separation untuk Face, Speech, dan OCR.

### Contract notes

- `passed` adalah field bisnis utama untuk Face verification.
- `match` hanya true untuk `decision=match`.
- `/face/verify` dapat mengembalikan `liveness`; `/face/verify-image` tidak pernah mengembalikan blok tersebut.
- OCR response memakai envelope `{success, request_id, data, meta}`.
- Field extraction tidak mengembalikan confidence terkalibrasi; nilai harus berasal dari page text dan unresolved menjadi null.

## Repository milestones visible in snapshot

### `14e355f` — Windows control panel, engine host, packaging and CI

Menambahkan control panel Windows, supervisor/service integration, packaging spec, dan operasi build yang sekarang harus dipertahankan atau digantikan padanannya pada migrasi Go.

### `7cf3afb` — Windows CI switch handling

Memperbaiki pengiriman `TrustOnFirstUse` sebagai switch pada workflow/build PowerShell.

### `d69affc` — Test requirements ordering

Memastikan test requirements dipasang sebelum pre-package test run.

### `106b0a4` — Pin WinSW SHA-256

Memperketat reproducibility/security paket Windows dengan pin hash WinSW.

## Known limitations retained in baseline

- Lisensi komersial bobot YuNet + SFace belum terverifikasi secara penuh.
- `buffalo_l` bersifat non-komersial dan tidak boleh menjadi fallback diam-diam.
- Linux 1 vCPU/1 GB belum diverifikasi end-to-end pada snapshot laporan.
- OCR field extraction gagal pada beberapa evaluasi independen; baseline suite bukan bukti generalisasi.
- Liveness bukan anti-spoofing deepfake lengkap.
- Rate limit aplikasi per process; enforcement deployment ada di nginx.
- Token challenge dapat direplay selama valid; replay prevention adalah tanggung jawab pemanggil.
- Edge TTS bergantung pada provider/network behavior sesuai adapter aktif.

## [Unreleased] — Go migration

Belum ada perubahan implementasi Go pada snapshot dokumen ini.

### Planned

- Port contract/config/error/auth/admission.
- Port Face, Liveness, Speech, OCR, field extraction, deployment, dan Windows control panel.
- Differential validation dan canary cutover.

### Compatibility policy

Setiap perubahan pada endpoint, JSON shape, error code/status, headers, threshold, model, atau cleanup behavior harus dicatat di sini dan disertai keputusan migrasi/rollback.

