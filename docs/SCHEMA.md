# Schema and API Contract

Dokumen ini adalah panduan kontrak untuk implementasi Go. Field yang tidak disebutkan secara eksplisit tidak boleh ditambahkan ke response publik tanpa keputusan kompatibilitas.

## 1. Konvensi umum

- Base path default: `/api/v1`.
- Request JSON atau multipart sesuai endpoint; response JSON kecuali TTS.
- Timestamp challenge: Unix seconds (`int`).
- Durasi/waktu: seconds (`float`), processing time: milliseconds (`int`).
- Skor cosine: `-1..1`; `score_percent` adalah mapping `0..100`.
- Boolean `passed` adalah field utama untuk gate bisnis.
- Field optional yang tidak berlaku harus `null` atau tidak diserialisasi sesuai schema baseline; jangan menggantinya dengan `0`, `[]`, atau string kosong.
- Error body selalu:

```json
{
  "error": {
    "code": "stable_machine_code",
    "message": "human-readable message",
    "details": {}
  }
}
```

## 2. Headers

| Header | Arah | Aturan |
|---|---|---|
| `X-API-Key` | request | Wajib untuk route guarded. Nilai tidak pernah dilog. |
| `X-Tenant` | request | Dipakai nginx/application sebagai bagian scope rate limit; bukan identity authorization. |
| `Retry-After` | response | Ada pada `429 rate_limited` dan `503 busy`. |
| `X-Request-ID` | response/request | Terutama OCR; input yang valid dapat dipertahankan, jika tidak dibuat baru. |
| `X-Voice` | response TTS | Alias voice publik yang digunakan, bukan provider identifier. |
| `Content-Disposition` | response TTS | `inline; filename="speech.mp3"`. |

## 3. Authentication and route access

| Route group | Guard |
|---|---|
| `/face/*` | `X-API-Key` + rate limit |
| `/liveness/*` | `X-API-Key` + rate limit |
| `/speech/transcribe`, `/speech/synthesize`, `/speech/voices`, `/speech/capabilities` | `X-API-Key` + rate limit |
| `/ocr/extract`, `/ocr/extract-fields`, field capabilities | `X-API-Key` + rate limit |
| `/health`, `/ocr/ready`, `/speech/ready` | Terbuka untuk probe |

No configured usable API key menghasilkan `503 api_keys_not_configured`, bukan `401`. Missing/unknown key menghasilkan `401 unauthorized`.

## 4. Error catalogue

| HTTP | Code | Area | Makna |
|---:|---|---|---|
| 400 | challenge/token code | Face/Liveness | Token invalid, expired, atau kosong ketika field dikirim. |
| 401 | `unauthorized` | Semua guarded | Key hilang/tidak dikenal. |
| 413 | `payload_too_large` | Semua upload | Detail `limit` menyebut upload/image/pdf/rendered/response/audio/output. |
| 415 | `unsupported_media_type` | Media | Bukan format yang didukung. |
| 422 | `invalid_upload` | Face/media | Jumlah file, bytes, decode, atau parameter upload invalid. |
| 422 | `no_face_detected` | Face | Capture/video tidak memiliki wajah yang dapat digunakan. |
| 422 | `reference_faces_unusable` | Face | Foto enrolment tidak dapat digunakan. |
| 422 | `video_decode_failed` | Face | Video tidak dapat didecode. |
| 422 | `invalid_request` | Speech/OCR | Parameter di luar contract. |
| 422 | `audio_decode_failed` | STT | Audio tidak bisa dibuka/decode. |
| 422 | `no_audio_stream` | STT | Container valid tetapi tidak memiliki audio stream. |
| 422 | `audio_too_long` | STT | Durasi melewati batas. |
| 422 | `language_not_supported` | STT | Language tidak di-allow-list. |
| 422 | `voice_not_available` | TTS | Alias voice tidak tersedia. |
| 422 | `document_decode_failed` | OCR | Signature benar tetapi decoder gagal. |
| 422 | `pdf_password_protected` | OCR | PDF membutuhkan password. |
| 422 | `invalid_schema` | Field | Schema field melanggar vocabulary/batas. |
| 422 | `invalid_options` | Field | Options/date/order/number style invalid. |
| 429 | `rate_limited` | Guard | Fixed-window caller rate limit terlampaui. |
| 499 | `client_disconnected` | Long request | Client disconnect pada safe point. |
| 500 | `ocr_engine_failed` | OCR | Engine berjalan tetapi gagal menghasilkan bacaan. |
| 502 | `speech_provider_failed` | TTS | Provider eksternal gagal. |
| 503 | `busy` | Semua workload bounded | Slot/queue penuh; sertakan retry. |
| 503 | `engine_unavailable` | Face | Engine Face tidak siap. |
| 503 | `speech_engine_unavailable` | Speech | Engine Speech tidak siap. |
| 503 | `ocr_engine_unavailable` | OCR | OCR engine/library tidak siap. |
| 503 | `ocr_language_data_missing` | OCR | Tesseract language data tidak tersedia. |
| 503 | `stt_disabled` / `tts_disabled` / `ocr_disabled` | Feature flag | Feature tidak diaktifkan pada runtime. |
| 504 | `speech_provider_timeout` | TTS | Provider melewati timeout. |
| 504 | processing deadline | OCR | Deadline request terlampaui. |

## 5. Face schemas

### `POST /face/verify`

Multipart fields:

| Field | Type | Default/aturan |
|---|---|---|
| `images` | repeated file | Tepat 5 pada default. |
| `video` | file | MP4/WebM/QuickTime/Matroska/AVI/3GPP sesuai allow-list. |
| `challenge_token` | string? | Bila ada, `passed` wajib Face dan Liveness. Empty field dianggap error. |
| `match_threshold` | float? | Override per request, range `-1..1`. |
| `min_match_ratio` | float? | Override per request, range `0..1`. |
| `include_best_frame` | bool | Default false. |

`VerificationResponse`:

```text
passed: bool
match: bool
decision: "match" | "no_match" | "inconclusive"
score: float
score_percent: float
confidence: float
thresholds: { match_threshold, frame_match_threshold, min_match_ratio, inconclusive_band }
reference: ReferenceReport
video: VideoReport
liveness: LivenessReport | null
warnings: string[]
model: string
processing_ms: int
```

`ReferenceReport` menyimpan `submitted`, `accepted`, `rejected`, `cohesion`, `consistent`, dan array `images`. Tiap `ReferenceImageReport` berisi `index`, filename, detection, bbox, cohesion similarity, video/capture similarity, dan `skip_reason`.

`VideoReport` berisi metadata video, jumlah frame sampled/face/matched, `match_ratio`, `best_frame`, dan array `FrameReport`. `FrameReport` memiliki `frame_index`, timestamp, face/detection/bbox, similarity, matched, best reference, dan optional base64 JPEG.

### `POST /face/verify-image`

Multipart fields:

| Field | Type | Aturan |
|---|---|---|
| `images` | repeated file | Foto referensi, default tepat 5. |
| `image` | file | Capture foto. |
| `match_threshold` | float? | Override range `-1..1`. |
| `include_capture` | bool | Default false. |

`ImageVerificationResponse` memakai field utama yang sama (`passed`, `match`, `decision`, `score`, `score_percent`, `confidence`, `reference`, `warnings`, `model`, `processing_ms`) dan mengganti `video` dengan `capture` serta `thresholds: ImageThresholds`. Tidak ada `liveness`.

`ImageThresholds`:

```text
match_threshold: float
reference_match_threshold: float
min_reference_matches: int
top_k_references: int
inconclusive_band: float
```

`CaptureReport` berisi `face_detected`, `faces_found`, `detection_score`, `bbox`, `face_pixels`, `similarity`, `matched`, `best_reference_index`, `matched_references`, dan optional `image_base64`.

## 6. Liveness schemas

### Challenge request/response

`POST /liveness/challenge` menerima `{ "action_count": 1..6 }` optional.

`ChallengeResponse`:

```text
challenge_id: string
token: string
actions: [{ action: string, instruction: string }]
issued_at: int
expires_at: int
ttl_seconds: int
```

`challenge_id` yang dipakai untuk replay protection harus diambil dari payload token yang diterbitkan service.

### Liveness response

```text
live: bool
challenge_id: string | null
actions: ActionResult[]
frames_sampled: int
frames_with_face: int
movement_score: float
warnings: string[]
processing_ms: int
```

`ActionResult` berisi action/instruction, `performed`, optional detection time/frame, measured/baseline, dan reason (`not_detected`, `not_enough_frames`, `landmarks_unavailable`).

## 7. Speech schemas

### Transcription

Multipart:

- `audio`: file; tipe ditentukan dari decoding.
- `language`: optional ISO 639 code.
- `include_segments`: bool, default false.

Response:

```text
text: string
language: string | null
language_probability: float | null
duration_seconds: float
segments: [{ start: float, end: float, text: string }]
processing_ms: int
```

Audio silence/noise tidak boleh mengklaim language secara palsu; language dapat menjadi `null`.

### Synthesis

Request strict (`extra=forbid`):

```json
{
  "text": "Teks yang dibaca",
  "voice": "id_male",
  "rate": "+0%",
  "volume": "+0%"
}
```

`voice`, `rate`, dan `volume` optional. Rate/volume memakai sign + 1–3 digit + `%`, range `-100..100`.

Response body adalah MP3 bytes dengan `Content-Type: audio/mpeg`, header `X-Voice` berisi alias, dan `Content-Disposition` inline.

### Voices/capabilities/readiness

- `VoiceReport`: `id`, `label`, BCP-47 `language`, `gender` (`male|female|neutral`).
- `VoicesResponse`: `default_voice`, `voices[]`.
- `SpeechCapabilitiesResponse`: `stt` dan `tts`, termasuk enabled/provider/model/limits/voice ids.
- `SpeechReadiness`: `status` (`ready|not_ready`), dan `stt`/`tts` `FeatureReadiness` dengan reason stabil.

## 8. OCR schemas

### Raw OCR request

Multipart:

- `file`: PNG/PDF.
- `languages`: comma atau `+` separated, default configured.
- `detail`: `page|line|word`, default `line`.
- `mode`: `auto|native|ocr`, PDF only; PNG selalu OCR.
- `page_from`, `page_to`: 1-based inclusive.

Response envelope:

```text
success: bool
request_id: string
data: PageOut[]
meta: MetaOut
```

`PageOut`:

```text
page: int
method: "native" | "ocr" | "hybrid"
status: "completed" | "no_text"
text: string
confidence: float | null
lines: LineOut[]
warnings: string[]
rotation_applied: int
```

`LineOut` memiliki index/text/confidence/bounding_box dan optional `words[]`; `WordOut` memiliki index/text/confidence/bounding_box. Box selalu `{x,y,width,height}` dalam pecahan 0..1, origin top-left.

`MetaOut` memiliki schema version, file type, total/processed pages, range, languages, detail/mode, processing time, engine/version, dan status.

### OCR readiness

```text
status: "ready" | "not_ready"
engine: string
engine_version: string | null
reason: stable readiness code | null
```

Reason tidak boleh membocorkan path atau raw library error.

## 9. Field extraction schemas

### Request

Multipart:

- `file`: PNG/PDF.
- `schema`: JSON string schema dinamis terbatas.
- `options`: JSON string; evidence, semantic, date_order, number_style, reference_date.
- `languages`, `page_from`, `page_to` seperti raw OCR.

Contoh schema scalar:

```json
{
  "name": "string",
  "age": "int",
  "birth_date": {"type": "date", "aliases": ["tanggal lahir"]},
  "items": [{
    "description": "string",
    "quantity": "decimal",
    "total": "money"
  }]
}
```

Schema bukan JSON Schema bebas. Nama, alias, description, pattern, derive operation, depth, array item, dan dependency dibatasi vocabulary serta limit konfigurasi.

### Response

```text
success: bool
request_id: string
data: object
meta: FieldsMeta
```

`data` hanya berisi field yang diminta dengan shape yang sama. `meta.field_results[path]` berisi:

```text
status: extracted | derived | not_found | ambiguous | conflict | invalid | low_confidence
review_required: bool
reason: string | null
page: int | null
source_text: string | null
ocr_confidence: float | null
match_score: float | null
confidence: null
normalization: string[] | null
source_fields: string[] | null
reference_date: string | null
basis: string | null
bounding_box: BoxOut | null
evidence_refs: RefOut[] | null
candidates: CandidateOut[] | null
```

`confidence` sengaja selalu `null`; jangan mengisinya dengan OCR confidence, label score, atau probabilitas yang belum dikalibrasi.

`FieldsMeta` memiliki status `completed|partial|no_match|review_required`, counters, review flag, field results, document, semantic, coverage, verification, timing, dan processing time.

## 10. Configuration schema groups

Go implementation harus memetakan seluruh setting `FSA_*` yang dipakai baseline. Kelompok minimumnya:

| Prefix | Isi |
|---|---|
| `FSA_APP_`, `FSA_DEBUG`, `FSA_API_`, `FSA_CORS_`, `FSA_LOG_` | Core/API |
| `FSA_RUNTIME_ROLE` | Role process |
| `FSA_FACE_`, `FSA_MODEL_`, `FSA_MIN_`, `FSA_MAX_`, `FSA_FRAME_`, `FSA_VIDEO_` | Face/media/scoring |
| `FSA_CHALLENGE_`, `FSA_LIVENESS_` | Challenge/liveness |
| `FSA_STT_` | Speech-to-text |
| `FSA_TTS_` | Text-to-speech |
| `FSA_OCR_` | OCR/raw/field/isolation/profile |

`FSA_API_KEYS` format adalah `label:key`, comma-separated. Label masuk log, key tidak.

## 11. Go type mapping

| Python concept | Go recommendation |
|---|---|
| Pydantic required field | Non-pointer field + explicit validation |
| Optional nullable field | Pointer atau custom nullable type; preserve `null` |
| `response_model_exclude_unset` | `omitempty` hanya bila baseline memang menghilangkan field; jangan global |
| `Literal`/Enum | Named string type + validator |
| `UploadFile` | Streaming multipart part copied to bounded temp/file buffer |
| `AppError` | Typed error `{Code, Status, Message, Details, Headers}` |
| `Semaphore` | Context-aware weighted semaphore + bounded queue |
| `Path` temp file | `os.CreateTemp`/private workdir + deferred cleanup |

