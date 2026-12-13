# Migration Progress

## 1. Snapshot

| Item | Status |
|---|---|
| Branch | `feature/windows-control-panel` |
| Commit | `106b0a453e9379f6ec6d51ed3cdc8f8c3638fb0d` |
| Version file | `1.0.0` |
| Current implementation | Python/FastAPI |
| Target | Go, contract-compatible |
| Runtime roles | `face`, `speech`, `ocr`, `all` |
| Database | Tidak ada; stateless |
| Graph index | Ready; 3,332 nodes / 17,380 edges, best-effort coverage |
| Docs generated | 2026-12-06 |

## 2. Overall status

**Status migrasi: belum dimulai secara implementatif; baseline discovery dan migration specification selesai.**

```text
Baseline understanding       [██████████] 100%
Contract documentation       [██████████] 100%
Go skeleton                  [░░░░░░░░░░]   0%
HTTP/auth/admission port     [░░░░░░░░░░]   0%
Face/Liveness port           [░░░░░░░░░░]   0%
Speech port                  [░░░░░░░░░░]   0%
OCR raw port                 [░░░░░░░░░░]   0%
OCR fields port              [░░░░░░░░░░]   0%
Deployment/Windows port     [░░░░░░░░░░]   0%
Differential validation     [░░░░░░░░░░]   0%
Canary/cutover              [░░░░░░░░░░]   0%
```

Persentase di atas adalah status pekerjaan migrasi, bukan tingkat kematangan baseline Python.

## 3. Yang sudah tersedia di baseline Python

### Product/API

- [x] Face video verification dan still verification.
- [x] Signed liveness challenge/verification.
- [x] Speech transcribe/synthesize/voices/capabilities.
- [x] OCR extract/readiness.
- [x] OCR extract-fields/capabilities.
- [x] Common error envelope dan stable error classes.
- [x] API key guard dan rate limit.

### Reliability/security

- [x] Bounded concurrency dan queue timeout per workload.
- [x] Upload/media/pixel/page/response limits.
- [x] Client disconnect safe points.
- [x] Temporary file/workdir cleanup.
- [x] PDFium isolation dan Tesseract child process.
- [x] Production nginx routing, sender/workspace limits, 404 fallback.
- [x] Systemd unit separation.
- [x] Windows service/control panel packaging.

### Test/evaluation evidence

Catatan berikut berasal dari laporan repo `AGENTS.md` dan belum dianggap sebagai run baru pada tanggal dokumen ini:

- [x] Suite branch Speech pernah tercatat `1654 passed, 0 failed, 0 skipped` pada commit `56eac9d`.
- [~] Suite penuh dengan provider Face nyata pernah tercatat `1760 passed, 3 failed`; tiga kegagalan berbasis waktu pada host sibuk dan perlu rerun di host tenang.
- [x] `ruff check .` dan `pip check` pernah tercatat bersih.
- [x] Face SFace LFW calibration pernah tercatat 99,33% ± 0,14% pair 10-fold; ini bukan kalibrasi karyawan/video/liveness.
- [x] Offline Face verification pernah tercatat tidak melakukan egress eksternal.
- [x] OCR real corpus pernah tercatat 18/19 dokumen lulus; satu angka `III` terbaca `111`.
- [~] OCR field extraction corpus independen pertama, kedua, dan ketiga tercatat gagal target generalisasi.
- [x] Glyph blind set sintetis tercatat sehat pada bukti yang tersedia, tetapi bukan bukti scan dunia nyata.
- [~] Linux Ubuntu 24.04 x86_64 validation belum dijalankan.

## 4. Evidence used for this document

- Codebase graph project `esas-supports-current`, branch aktif, status ready.
- Source route/schema/service di `app/`.
- `README.md` untuk endpoint, deployment, evaluasi, dan batasan.
- `SPEECH_MODULE_PLAN.md` untuk keputusan arsitektur Speech yang mengikat.
- `.env.example`, `requirements*.txt`, `pyproject.toml` untuk config/dependency.
- `deploy/nginx`, `deploy/systemd`, `packaging/windows` untuk operasi.
- `tests/` dan `tests_controlpanel/` untuk behavior/acceptance evidence.

Graph memiliki `parse_partial` pada `.env.example` dan `Makefile`; direktori `deploy`, `scripts`, dan file `.env` tidak diindeks by design. Detail area tersebut diverifikasi dari source file langsung.

## 5. Blockers sebelum implementasi Go

| ID | Blocker/risk | Dampak | Exit condition |
|---|---|---|---|
| B-01 | Native Face integration belum dipilih | Menentukan cgo/sidecar/process dan latency | ADR + spike yang menghasilkan score parity |
| B-02 | PyAV/faster-whisper Go integration belum dipilih | STT parity/packaging | Adapter spike + audio golden tests |
| B-03 | PDFium/Tesseract process protocol belum dipetakan ke Go | OCR isolation | Protocol implementation + kill/reap tests |
| B-04 | Field extraction masih gagal evaluasi independen | Generalisasi dan acceptance bisnis belum cukup | Keputusan product tentang target/known limitation + regression gate |
| B-05 | Lisensi komersial Face belum terverifikasi | Legal/release risk | Legal approval atau provider/model replacement |
| B-06 | Linux validation belum ada | Production sizing risk | Run `scripts/linux_validation.sh matrix`/padanan Go |
| B-07 | Edge provider behavior bisa berubah | TTS availability | Provider smoke test, timeout, fallback policy |
| B-08 | Baseline OpenAPI canonical belum diarsipkan | Differential compare sulit | Export dan commit contract artifact |

## 6. Next 10 actions

1. Export OpenAPI Python baseline.
2. Build golden fixtures non-rahasia untuk semua route.
3. Pilih strategi native adapter untuk Face, Speech, PDFium, dan Tesseract.
4. Buat Go module dan `internal/config`/`internal/errors`.
5. Implement health/readiness dan strict error envelope.
6. Implement auth, rate limiter, bounded queue, request-id, dan multipart limits.
7. Implement route skeleton dengan fake providers.
8. Jalankan contract tests Python vs Go sebelum model/native integration.
9. Port Face/Liveness lalu differential-test keputusan.
10. Port OCR raw sebelum field extraction.

## 7. Definition of done per area

### Contract

- JSON/OpenAPI parity disetujui.
- Unknown fields, omitted fields, nulls, enum values, headers, dan status code parity.

### Runtime

- Role isolation terbukti melalui import/process/model tests.
- Startup/readiness messages stable dan tidak membocorkan secret/path.

### Resource

- Queue full, deadline, output/body limit, process kill/reap, dan cleanup terbukti dengan test.

### Quality

- Unit + integration + differential + load + security tests lulus pada host target.

## 8. Handoff notes

- Jangan menjadikan `README.md` saja sebagai contract; gunakan `SCHEMA.md` + actual OpenAPI.
- Jangan mengubah threshold/model saat porting untuk membuat golden test lulus. Perubahan model adalah migration decision tersendiri.
- Jangan menghapus `verify.py` trust boundary pada field extraction.
- Jangan menggabungkan runtime production hanya karena binary Go mudah dibuat satu.
- Simpan Python service sampai canary dan rollback window selesai.

