# Architecture

## 1. Ringkasan

Service adalah FastAPI application factory yang memasang router berdasarkan `FSA_RUNTIME_ROLE`. Implementasi Python saat ini menggabungkan empat lapisan utama:

```text
Client Laravel / Probe
        |
   nginx / ingress
        |
  runtime process (face | speech | ocr)
        |
  FastAPI routes + GuardDep + admission
        |
  domain service / bounded concurrency
        |
  native/model adapter
```

Production topology yang dimaksud:

```text
                         +--------------------+
Laravel ---------------->| nginx/TLS          |
                         | sender/workspace   |
                         | limits + routing   |
                         +---------+----------+
                                   |
        +--------------------------+--------------------------+
        |                          |                          |
  127.0.0.1:8001             127.0.0.1:8002             127.0.0.1:8003
  Face runtime                Speech runtime             OCR runtime
  Face + Liveness             STT + TTS                  OCR + Fields
```

Runtime bersifat stateless; tidak memerlukan sticky session dan dapat diskalakan horizontal selama secret/config/model contract sama.

## 2. Runtime roles

| Role | Router/model yang dipasang | Production use |
|---|---|---|
| `face` | Face, Liveness, health, demo internal | Ya |
| `speech` | Speech, health contract | Ya |
| `ocr` | OCR, health contract, OCR readiness | Ya |
| `all` | Semua workload | Development/test only |

Role bukan sekadar feature flag. Ia mencegah import/load library native yang tidak diperlukan. Hal ini penting karena OpenCV dan PyAV membawa FFmpeg masing-masing, sedangkan Face, Speech, dan OCR memiliki kebutuhan resource serta failure domain yang berbeda.

## 3. Application composition

### Entry point

- `app.main:app` mengekspos application instance.
- `create_app()` membaca settings, mengatur logging, CORS, exception handler, middleware admission/request-id, dan router.
- `lifespan()` melakukan validasi awal, readiness logging, warm-up opsional, dan pembuangan stale OCR workdir.
- Dependency singleton dibangun melalui cache/thread-safe builder agar engine dan limiter tidak dibuat dua kali pada concurrent first request.

### Router boundaries

- `app/api/routes/verify.py`: `/face/verify`, `/face/verify-image`.
- `app/api/routes/liveness.py`: `/liveness/challenge`, `/liveness/verify`.
- `app/api/routes/speech.py`: STT, TTS, voices, capabilities, readiness.
- `app/api/routes/ocr.py`: raw OCR dan `/ocr/ready`.
- `app/api/routes/ocr_fields.py`: field extraction dan capabilities.
- `app/api/routes/health.py`: health contract.

### Cross-cutting dependencies

- `GuardDep`: API key dulu, kemudian rate limit. Route baru yang memakai CPU harus memakai dependency ini.
- `SettingsDep`: satu sumber seluruh angka/batas.
- `until_disconnect` / `check_abandoned`: polling disconnect dan safe-point cancellation.
- `bounded_slot`: semaphore + antrean terbatas + timeout; full service = 503 `busy` dengan `Retry-After`.
- `AppError` handler: format error JSON konsisten.
- Request-id middleware: terutama OCR, memastikan header/body/log membawa correlation id yang sama.

## 4. Face architecture

```text
multipart references + video/image
        -> media validation / bounded read
        -> VerificationService
        -> bounded inference slot
        -> FrameSampler (video) / image decoder
        -> FaceEngine provider
        -> reference cohesion + similarity scoring
        -> optional LivenessAnalyzer
        -> VerificationResponse
```

### Provider boundary

`FaceEngine` adalah protocol. Provider aktif:

1. `OpenCvFaceEngine`: YuNet detector + SFace recognizer, model ONNX lokal, embedding 128-d normalized, cosine similarity.
2. `InsightFaceEngine`: provider legacy `buffalo_l`, hanya bila dipilih eksplisit.

Provider tidak boleh fallback otomatis karena embedding/threshold kedua provider tidak comparable.

### Scoring

- Reference photo dianalisis dan dicek cohesion.
- Pada frame multi-face, wajah paling mirip reference yang dipakai.
- Video memakai top-K frame, frame match ratio, minimum frame count, dan inconclusive band.
- Still memakai top-K reference dan minimum reference matches.
- `FlooredVerificationService`/face guard menjaga threshold minimum terkalibrasi agar override deployment tidak turun di bawah floor.

### Liveness

- Challenge token berisi `challenge_id`, actions, issue/expiry, dan HMAC.
- Baseline pose dihitung relatif terhadap median klip sendiri.
- Action pool tidak boleh menggabungkan dua action pada satu sumbu.
- Analyzer menjalankan cursor monotonik sehingga action harus dilakukan berurutan.
- YuNet hanya menyediakan lima keypoint; action mata/mulut membutuhkan provider/landmark yang tersedia. Konfigurasi invalid ditolak saat startup.

## 5. Speech architecture

```text
multipart audio -> validate bytes/container -> temp file
                -> SpeechToTextService
                -> bounded slot (decode + inference)
                -> faster-whisper adapter
                -> transcript + optional segments

JSON text -> strict request validation -> TextToSpeechService
          -> alias resolution -> bounded slot + timeout
          -> Edge adapter stream -> bounded MP3 bytes
```

Provider interfaces:

- `SpeechToTextEngine`: load, readiness/problem, transcribe.
- `TextToSpeechEngine`: stream/chunk provider output.
- `providers/faster_whisper.py` dan `providers/edge.py`: adapter-only code.

Kontrak publik tidak mengenal provider voice id. `provider`/`model` hanya untuk operator di capabilities.

STT melakukan decode dengan PyAV, membatasi durasi, memeriksa audio stream, lalu memanggil model di worker thread. TTS mengumpulkan stream hingga selesai, memeriksa output size, timeout, dan disconnect sebelum response binary dikirim.

## 6. OCR architecture

### Raw OCR

```text
request head admission
        -> multipart form + request id
        -> OcrGate (semaphore + bounded queue)
        -> private workdir
        -> detect PNG/PDF
        -> Pillow/OpenCV image path OR isolated PDFium worker
        -> native text / Tesseract child / hybrid merge
        -> layout normalization + normalized boxes
        -> response serialization + byte limit
        -> cleanup workdir
```

### Process isolation

- Tesseract dipanggil sebagai child process; stdout/stderr, timeout, kill, dan reap dikontrol oleh service.
- PDFium berjalan melalui `pdf_isolated.py` dan `pdf_worker.py` dengan protocol JSON/binary frame, rlimit, process group kill, dan memory/frame limits.
- Satu lock proses menjaga akses PDFium bila diperlukan.
- Opsi `ocr_pdf_isolation=off` hanya untuk dev/test.

### OCR field extraction

```text
raw document
  -> DocumentModel (pages, rows, labels, boxes, tables)
  -> parse_schema (fixed vocabulary + bounded descriptor)
  -> label lexicon match
  -> optional semantic ranking
  -> type/pattern/table/derive matching
  -> reread/glyph verification
  -> verify.py gate
  -> normalized data + per-field provenance
```

`verify.py` adalah trust boundary: semua nilai dikutip ulang dari page text. Semantic model tidak boleh menjadi sumber nilai. `null` lebih aman daripada guess.

## 7. Concurrency and lifecycle

### Face

- `anyio.Semaphore` membatasi inference.
- Request menunggu slot hingga `inference_queue_timeout_seconds`.
- Inference/decoding dijalankan melalui `anyio.to_thread.run_sync`.

### Speech

- STT satu limiter untuk decode dan model call.
- TTS limiter dan timeout terpisah.
- `max_concurrent`, queue timeout, output/audio limit adalah config.

### OCR

- Raw OCR memiliki `OcrGate` sendiri.
- Field extraction memiliki gate dan deadline sendiri.
- `ocr_single_slot` dapat memaksa raw read dan field matching berbagi satu slot untuk host kecil.
- Jangan memindahkan release/yield keluar dari lifetime session karena field extraction bisa menunggu slot yang sama.

### Disconnect

Client disconnect hanya membatalkan pekerjaan yang belum masuk native call atau pada safe point. ONNX, CTranslate2, OpenCV decode, Tesseract/PDFium call yang sedang berjalan tidak dipaksa berhenti secara unsafe. Hasil sesudah disconnect dibuang dan slot dibebaskan tepat satu kali.

## 8. Security architecture

1. Nginx membatasi sender berdasarkan alamat dan workspace berdasarkan `X-API-Key|X-Tenant`.
2. Application memeriksa API key memakai HMAC compare dan mengembalikan label caller.
3. Rate limiter aplikasi fixed-window per caller/workspace, in-memory per process.
4. Multipart parsing dapat terjadi sebelum dependency auth; reverse proxy wajib membatasi body dan sender.
5. Nginx wajib membatasi `client_max_body_size`, sender concurrency, dan expose hanya route yang ditentukan.
6. Production path `/`, `/demo`, `/docs`, `/redoc`, `/openapi.json` harus 404.

## 9. Configuration architecture

`Settings` adalah sumber konfigurasi tunggal, dengan prefix `FSA_`. Kelompok utama:

- Core: app name/version, debug, prefix, CORS, log level, runtime role.
- Access: API keys, rate limit.
- Face: provider, model dir/license ack, detector, inference, image/video limits, thresholds.
- Liveness: secret, TTL, action count/pool, detection deltas.
- STT/TTS: provider, model, device/compute, language/voice, size/time/concurrency.
- OCR: engine, languages, upload/render/page/response limits, queue/deadline, PDF isolation, semantic, verification, glyph, low-resource profile.

Role-aware validation hanya memblokir setting untuk workload yang sedang dilayani. Setting workload lain boleh ada di file env bersama tanpa memaksa runtime memuat library/model tersebut.

## 10. Deployment architecture

- Face systemd: port 8001, `FSA_RUNTIME_ROLE=face`, dapat memakai worker >1.
- Speech systemd: port 8002, working directory terpisah, `HF_HUB_OFFLINE=1`, model tidak download saat request.
- OCR systemd: port 8003, state/temp directory privat, timeout stop lebih panjang karena field extraction.
- Nginx: TLS, upstream routing, per-sender zone, per-workspace zone, body limit, read timeout.
- Windows: control panel dan supervisor mengelola engine host; build menghasilkan paket executable/frozen sesuai `packaging/windows`.

## 11. Go target architecture

Rekomendasi pembagian package, bukan perubahan kontrak:

```text
cmd/fsa/main.go
internal/config
internal/httpapi
internal/auth
internal/admission
internal/face
internal/liveness
internal/speech
internal/ocr
internal/fields
internal/process
internal/observability
internal/platform/windows
```

Prinsip:

- Gunakan interface Go untuk model/provider/child process agar fake engine tetap mudah dites.
- Pisahkan `httpapi` DTO dari domain types; JSON tags harus eksplisit.
- Hindari goroutine leak: setiap request memiliki context, child process memiliki process group, semua semaphore release memakai defer.
- Pertahankan `int`/`float`/`null`/omitted-field semantics secara eksplisit.
- Jangan mengganti process isolation dengan goroutine untuk PDFium/Tesseract.
- Jalankan satu binary dengan `--role` atau env role, tetapi worker production tetap dipisah process seperti baseline.
- Pertahankan `/health` contract lama walaupun runtime bukan Face.

## 12. Risiko arsitektur

| Risiko | Dampak | Mitigasi migrasi |
|---|---|---|
| OpenCV/PyAV native behavior berbeda | Score/codec berbeda | Differential fixtures + pin versi/native libs |
| Float/rounding Go berbeda | Decision borderline berubah | Golden scores, toleransi hanya pada field non-decision |
| Multipart parser berbeda | Auth/upload behavior berubah | Contract test sebelum handler dan nginx test |
| Child process cleanup tidak lengkap | Zombie/process leak | Integration test kill, timeout, disconnect |
| Field extraction terlalu dirombak | Nilai terkarang/false positive | Port logic bertahap dan golden corpus frozen |
| Voice provider berubah | TTS 403/latency | Adapter contract + provider smoke test |
| Worker count mengubah rate limit | Effective limit berubah | Nginx tetap source enforcement production |

