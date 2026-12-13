# Migration Tasks

## 1. Cara memakai dokumen ini

Task di bawah disusun agar kontrak dan safety boundary selesai sebelum porting algoritma. Status awal disesuaikan dengan snapshot codebase saat dokumen dibuat.

Legenda: `[ ]` belum dikerjakan, `[~]` sedang/parsial, `[x]` tersedia di baseline Python dan harus dipertahankan/diuji ulang di Go.

## 2. Milestone dan dependency

```text
M0 Baseline + contract freeze
  -> M1 Go skeleton/config/errors/auth
  -> M2 HTTP contract + admission
  -> M3 Face/Liveness
  -> M4 Speech
  -> M5 OCR raw + process isolation
  -> M6 OCR fields
  -> M7 Deployment/Windows/observability
  -> M8 Differential/load/security validation
  -> M9 Canary + cutover + decommission plan
```

M3, M4, M5 dapat dikerjakan paralel setelah M2. M6 bergantung pada M5 document model atau adapter yang kompatibel.

## 3. M0 — Baseline and contract freeze

- [x] **M0-01** Bekukan snapshot branch/commit, version, dan daftar endpoint.
  - Acceptance: `docs/SCHEMA.md` dan baseline OpenAPI disimpan sebagai artefak.
- [x] **M0-02** Inventaris settings `FSA_*` dan default/role-aware validation.
  - Acceptance: tidak ada setting production yang hilang dari mapping migrasi.
- [x] **M0-03** Inventaris stable error code, status HTTP, headers, dan details.
  - Acceptance: semua class `AppError` memiliki mapping test.
- [ ] **M0-04** Export OpenAPI baseline yang canonical dan commit sebagai `contract/openapi-python.json`.
- [ ] **M0-05** Kumpulkan golden fixtures non-rahasia: Face images/video, audio, PNG/PDF, field corpus, expected JSON.
- [ ] **M0-06** Tetapkan policy toleransi float: field mana harus identik, field mana boleh epsilon.
- [ ] **M0-07** Verifikasi apakah baseline branch saat cutover sama dengan snapshot dokumen ini.

## 4. M1 — Go foundation

- [ ] **M1-01** Buat Go module, build metadata, version endpoint, dan reproducible build.
- [ ] **M1-02** Implement `internal/config` dengan parsing `FSA_*`, role, defaults, validation, secret redaction.
- [ ] **M1-03** Implement typed domain error dengan code/status/details/headers.
- [ ] **M1-04** Implement JSON error handler yang mempertahankan envelope.
- [ ] **M1-05** Implement structured logging dengan caller label, request id, latency, outcome; jangan log key/file content.
- [ ] **M1-06** Implement context propagation, timeout helper, safe cleanup, and shutdown drain.
- [ ] **M1-07** Implement interface provider dan fake implementations untuk test.

Acceptance M1: binary start dengan role face/speech/ocr/all; invalid setting menolak startup sesuai role; secret tidak muncul pada error/log.

## 5. M2 — HTTP, access, and admission

- [ ] **M2-01** Implement route mounting berdasarkan runtime role.
- [ ] **M2-02** Implement `X-API-Key` parsing dan constant-time comparison; output label caller only.
- [ ] **M2-03** Implement `GuardDep` ekuivalen: key check sebelum application rate limit.
- [ ] **M2-04** Implement fixed-window limiter per caller + tenant dan cleanup expired buckets.
- [ ] **M2-05** Implement bounded queue/semaphore dengan context cancellation dan `Retry-After`.
- [ ] **M2-06** Implement request-id generation/validation dan propagation.
- [ ] **M2-07** Implement multipart head admission untuk OCR/body limits sebelum body ditampung sebanyak mungkin sesuai server stack.
- [ ] **M2-08** Uji strict JSON unknown fields untuk Speech/OCR options.
- [ ] **M2-09** Pastikan CORS tidak dianggap sebagai authorization.

Acceptance M2: access/limits/disconnect tests parity; no-key default 503 jika keys kosong, 401 jika key salah, probes tetap terbuka.

## 6. M3 — Face and Liveness

- [ ] **M3-01** Port media validation: content signature, max bytes, pixel cap, filename safety, temp cleanup.
- [ ] **M3-02** Port Face provider interface dan OpenCV YuNet/SFace adapter melalui cgo/sidecar/approved native boundary.
- [ ] **M3-03** Putuskan binding strategy native model: cgo library, helper process, atau service adapter. Dokumentasikan trade-off.
- [ ] **M3-04** Port reference extraction/cohesion dan distinct `reference_faces_unusable` error.
- [ ] **M3-05** Port video sampler, max decoded frames, max seconds, sampling, frame pixel limits.
- [ ] **M3-06** Port top-K scoring, match ratio, inconclusive band, threshold override/floor.
- [ ] **M3-07** Port still scoring top-K references dan minimum reference matches.
- [ ] **M3-08** Port challenge HMAC format; pastikan token cross-runtime compatible selama periode dual-run.
- [ ] **M3-09** Port action pool, axis uniqueness, median baseline, ordered cursor.
- [ ] **M3-10** Port response DTO termasuk optional/omitted fields dan base64 best frame.
- [ ] **M3-11** Differential test Python vs Go untuk same bytes/model/version.
- [ ] **M3-12** Re-run LFW/operational calibration sebelum mengubah threshold.

Acceptance M3: keputusan dan `passed` identik untuk golden fixtures; tidak ada liveness pada image endpoint; native model tidak di-download oleh request.

## 7. M4 — Speech

- [ ] **M4-01** Port strict request/response DTO dan provider-agnostic voice alias.
- [ ] **M4-02** Port bounded audio upload/temp file dan content/container validation.
- [ ] **M4-03** Integrasikan faster-whisper melalui approved Go binding/helper process; verifikasi model manifest/offline mode.
- [ ] **M4-04** Port language allow-list, default language, silent audio null-language behavior.
- [ ] **M4-05** Port segment response dan timing.
- [ ] **M4-06** Integrasikan Edge TTS adapter atau provider sidecar; pertahankan MP3, timeout, max output bytes.
- [ ] **M4-07** Port alias validation/rate/volume normalization.
- [ ] **M4-08** Port `/voices`, `/capabilities`, `/ready` tanpa provider call yang tidak perlu.
- [ ] **M4-09** Port speech telemetry satu event per request.
- [ ] **M4-10** Test disconnect pada sebelum/during/after native call.

Acceptance M4: transcript/segment dan TTS headers/body parity; provider error 502 vs local unavailable 503 tetap dibedakan.

## 8. M5 — OCR raw and isolation

- [ ] **M5-01** Port document signature/detection dan bounded upload.
- [ ] **M5-02** Integrasikan Pillow/OpenCV atau helper untuk PNG decode, orientation, deskew, layout.
- [ ] **M5-03** Integrasikan Tesseract child process dengan argv, env, timeout, kill, reap, TSV parse.
- [ ] **M5-04** Port PDFium worker protocol sebagai child process; jangan jalankan PDFium untrusted di process API utama.
- [ ] **M5-05** Port PDF page/native text/OCR/hybrid selection.
- [ ] **M5-06** Port normalized boxes, line/word output, confidence null semantics.
- [ ] **M5-07** Port OcrGate, single-slot mode, queue/deadline, response byte limit.
- [ ] **M5-08** Port `/ocr/ready` probe lock dan stable readiness reasons.
- [ ] **M5-09** Port stale workdir sweep dan per-request cleanup.
- [ ] **M5-10** Differential test 19-document OCR corpus dan PDF isolation lifecycle.

Acceptance M5: no partial response on page failure/deadline; no zombie process; readiness tidak membocorkan path/raw error.

## 9. M6 — OCR field extraction

- [ ] **M6-01** Port schema parser dengan fixed vocabulary, alias/description limits, depth/array limits.
- [ ] **M6-02** Port DocumentModel: segments, rows, labels, tables, boxes, page references.
- [ ] **M6-03** Port lexicon matching dan semantic ranking adapter.
- [ ] **M6-04** Port scalar/enum/date/datetime/number/money/boolean normalization.
- [ ] **M6-05** Port table/array extraction, headers, continuation, nested records.
- [ ] **M6-06** Port derive operations dan reference-date requirement.
- [ ] **M6-07** Port reread verification, glyph check, candidate/status result.
- [ ] **M6-08** Pastikan `verify.py` tetap menjadi satu-satunya gate nilai.
- [ ] **M6-09** Port `data` exact requested shape dan `meta.field_results` provenance.
- [ ] **M6-10** Jalankan frozen old corpus, independent corpus, dan independent third corpus sebagai evaluasi, bukan untuk mengubah truth setelah melihat hasil.

Acceptance M6: tidak ada field value yang tidak dapat dikutip dari page text; unresolved value null; schema/options invalid dibedakan; output byte limit berlaku.

## 10. M7 — Deployment, observability, Windows

- [ ] **M7-01** Port systemd unit semantics: role ditetapkan di command line, env file tidak boleh mengubah role.
- [ ] **M7-02** Port nginx route/body/rate/concurrency config dan 404 fallback.
- [ ] **M7-03** Implement readiness/health dashboards dan alerting.
- [ ] **M7-04** Implement graceful shutdown dengan timeout sesuai workload terpanjang.
- [ ] **M7-05** Audit file permissions, `PrivateTmp`, read-only filesystem, model/data directories.
- [ ] **M7-06** Port Windows control panel state machine, supervisor, service wrapper, log view, secrets store, network check.
- [ ] **M7-07** Reproduce Windows frozen package build and smoke tests.
- [ ] **M7-08** Document offline provisioning for Face/STT/OCR/semantic assets.

## 11. M8 — Validation gates

- [ ] **M8-01** Contract diff: OpenAPI JSON canonical diff.
- [ ] **M8-02** Golden response diff untuk semua endpoint.
- [ ] **M8-03** Error matrix diff untuk every stable code/status/header.
- [ ] **M8-04** Security test: auth, timing-safe comparison, debug warning, route exposure.
- [ ] **M8-05** Resource/load test: queue full, concurrency, memory plateau, process count, retry headers.
- [ ] **M8-06** Disconnect test: queued cancellation, safe-point cancellation, native call completion.
- [ ] **M8-07** Offline egress test untuk model runtime.
- [ ] **M8-08** Linux validation Ubuntu 24.04 x86_64.
- [ ] **M8-09** Windows package smoke and upgrade/rollback test.
- [ ] **M8-10** Re-run static analysis, dependency/license scan, dan SBOM.

## 12. M9 — Cutover

- [ ] **M9-01** Deploy Go side-by-side pada host/port berbeda.
- [ ] **M9-02** Mirror safe/non-sensitive requests atau replay fixtures; jangan menggandakan side effect karena service stateless.
- [ ] **M9-03** Compare decision distributions and latency by endpoint/runtime.
- [ ] **M9-04** Canary per tenant/workspace melalui nginx.
- [ ] **M9-05** Define rollback satu perubahan config/routing.
- [ ] **M9-06** Switch default route setelah acceptance sign-off.
- [ ] **M9-07** Keep Python rollback window dan model/artifact compatibility.
- [ ] **M9-08** Update README/runbook and archive Python baseline.

## 13. Ownership matrix

| Track | Owner profile | Output |
|---|---|---|
| Contract/config | Backend platform | OpenAPI, DTO, settings parity |
| Face/native | ML/native engineer | Provider adapter, score parity |
| Speech | Media/ML engineer | STT/TTS adapter, offline model/readiness |
| OCR/fields | Document/ML engineer | Process isolation, field truth gate |
| Security/ops | SRE/security | nginx/systemd, secrets, load, egress |
| Windows | Desktop/release engineer | Control panel/package parity |

