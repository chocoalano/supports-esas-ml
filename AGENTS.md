# AGENTS.md — Overview Service

Laporan kondisi repo ini untuk agen yang baru masuk. Isinya: apa service ini, bentuk
arsitekturnya, kondisi nyata yang terukur saat laporan dibuat, dan batasan yang **bukan** bug
tapi keputusan desain. Dokumentasi pengguna yang lengkap ada di `README.md` (bahasa
Indonesia) — file ini tidak menggantikannya, hanya memberi peta supaya tahu ke mana membaca.

Tanggal audit: 2026-09-30. Face/Liveness: commit dasar `f1f002f` di `main`. Modul Speech:
branch `feature/speech-module` (belum di-merge). Keputusan arsitektur Speech yang mengikat
ada di `SPEECH_MODULE_PLAN.md` §R — baca sebelum mengubah apa pun di sekitar Speech.

---

## 1. Service ini apa

**Face Similarity API** — service HTTP yang mengukur kemiripan wajah, ditulis dengan FastAPI.
Satu kalimat: kirim 5 foto referensi + satu video (atau satu foto), dapat skor kemiripan
beserta putusan `match` / `no_match` / `inconclusive`, plus opsional pemeriksaan liveness.

Sifat yang menentukan hampir semua keputusan desain di dalamnya:

- **Stateless total.** Tidak ada database, antrean, cache persisten, atau file yang bertahan.
  Upload video ditulis ke `tempfile` lalu dihapus di `finally`. Yang perlu di-backup dari
  deployment hanya `.env`.
- **Tertutup secara default.** Setiap endpoint kecuali `/health` menuntut header `X-API-Key`.
  Tanpa `FSA_API_KEYS` terisi, service menjawab **503** untuk semuanya (bukan 401 — karena itu
  kesalahan operator, bukan pemanggil). Pengecualiannya hanya kalau `FSA_DEBUG=true`, dan itu
  ditulis sebagai warning saat boot.
- **CPU-bound.** Semua inference lewat `anyio.to_thread.run_sync` dan dibatasi
  `anyio.Semaphore`, jadi event loop tetap responsif. Biaya nyata ±154ms per frame di atas
  overhead tetap ±5,6s (CPU, `buffalo_l`) — angka ini terdokumentasi di komentar
  `app/core/config.py` dekat `liveness_max_sampled_frames`.

Peran dalam sistem yang lebih besar: **dipanggil oleh aplikasi Laravel**, bukan oleh browser.
Integrasinya ada di `../tenancy-app` sebagai `App\Support\Hrms\FaceApiClient`, dipakai untuk
verifikasi wajah pada absensi (`attendance_face_verifications`). Lihat `README.md:477`.

Model (bawaan): **OpenCV YuNet + SFace** (`FSA_FACE_PROVIDER=opencv_sface`), embedding 128-d
ternormalisasi, cosine similarity, dari dua berkas ONNX lokal yang dipin SHA-256
(`app/services/face_models.py`, `scripts/provision_face_models.py`); tidak diunduh oleh request, bobot
tidak ada di repo. **Lisensi komersial bobotnya TIDAK TERVERIFIKASI**: pasangan ini tidak dimuat sebelum
`FSA_FACE_MODEL_LICENSE_ACK` diisi (mencatat risiko, bukan lisensi). Provider lama **`buffalo_l`** (InsightFace,
512-d, non-komersial) hanya bila dipilih eksplisit; tanpa fallback otomatis, embedding keduanya tidak sebanding.
Rincian, kalibrasi LFW, batas, dan serah terima ke pemanggil: `README.md` ("Face engine").

### Modul Speech

Speech-to-text (faster-whisper) dan text-to-speech (Edge, MP3) di balik Protocol yang tidak
bergantung penyedia. **Satu codebase, dua runtime**: `FSA_RUNTIME_ROLE` = `face` (default,
perilaku lama tidak berubah) | `speech` | `all` (dev/test saja). Runtime Speech adalah proses
sendiri demi isolasi kegagalan, scaling/deployment independen, dan karena PyAV dan OpenCV
masing-masing membawa FFmpeg sendiri. Semua ukuran (model, device, compute type, konkurensi,
thread, worker) adalah **konfigurasi deployment**, bukan asumsi kode — aplikasi tidak pernah
memilih berdasarkan hardware. Pemanggil hanya mengenal alias voice, tidak pernah identifier
penyedia. Tidak ada model yang diunduh oleh request (`HF_HUB_OFFLINE=1` di produksi, model
diprovision dengan `scripts/provision_stt_model.py`).

### Modul OCR

Ekstraksi teks dokumen: `POST /ocr/extract` menerima satu PNG atau PDF (multipart) dan mengembalikan
array halaman berisi teks, baris, posisi (pecahan halaman), dan confidence dari mesin. Role ketiga,
`FSA_RUNTIME_ROLE=ocr` (juga ikut di `all`). Mesin: **Tesseract sebagai proses anak** (bukan binding)
supaya bisa di-kill dan di-reap; PDF: **pypdfium2/PDFium** dengan satu lock proses (PDFium tidak
thread-safe); gambar: Pillow + OpenCV. Kapasitas sendiri (`OcrGate`: semaphore + antrean terbatas),
tidak memakai limiter Face/Speech. Stateless: satu direktori kerja privat per request, dihapus di
`finally`. Detail lengkap, kontrak, dan batas ada di `README.md` ("Modul OCR"). `/ocr/extract` hanya
membaca dokumen; interpretasi dan validasi isinya urusan pemanggil.

**Ekstraksi field** (`POST /ocr/extract-fields`, di runtime OCR yang sama, paket
`app/services/ocr/fields/`): menerima dokumen + skema dinamis dari klien dan mengembalikan tepat
field yang diminta, tiap nilai dengan teks sumbernya. Aturan yang **tidak boleh dilemahkan**:

1. *Setiap nilai adalah teks halaman.* `verify.py` menormalisasi ulang nilai dari teks yang dikutip;
   mesin tidak pernah mengembalikan nilai yang tidak lolos. Model embedding hanya meranking label.
2. *Null lebih baik daripada tebakan* (`not_found`/`ambiguous`/`conflict`/`invalid`/`low_confidence`);
   tidak ada default, tidak ada jam sistem (derivasi butuh `as_of`/`reference_date`).
3. *Skema, alias, dan deskripsi tak dipercaya*: kosakata tetap di `schema.py`, `pattern` subset aman.
4. *PDFium di proses anak* (`pdf_isolated.py` + `pdf_worker.py`; `FSA_OCR_PDF_ISOLATION=process`).
5. Evaluasi: kriteria dan korpus **dibekukan sebelum dijalankan**; jangan mengubah kebenaran
   (`scripts/field_corpus.py`), kriteria (`scripts/verify_fields.py`), atau memilih dokumen setelah
   melihat hasil. Hasil jalan pertama tiap set adalah yang resmi; angka akhir dipandu pengembangan.

---

## 2. Endpoint

Semua di bawah prefix `FSA_API_PREFIX` (default `/api/v1`).

| Endpoint | Auth | Fungsi |
|---|---|---|
| `POST /face/verify` | ✅ | 5 foto + video → skor. Kalau disertai `challenge_token`, klip yang sama juga diperiksa liveness-nya dan `passed` menuntut keduanya. |
| `POST /face/verify-image` | ✅ | 5 foto + 1 foto capture → skor. **Tidak ada blok `liveness` sama sekali**, disengaja. |
| `POST /liveness/challenge` | ✅ | Terbitkan aksi acak bertanda tangan HMAC. |
| `POST /liveness/verify` | ✅ | Token + video → apakah aksinya dilakukan, berurutan. |
| `GET /health` | ❌ | Status + apakah model sudah termuat. Sengaja terbuka: yang memanggilnya load balancer/orchestrator, yang tidak punya API key. |
| `GET /demo`, `GET /` | ❌ | Halaman demo perekam webcam (`static/index.html`, 319 baris). **Harus diblokir di nginx untuk produksi** — checklist go-live di README menuntut endpoint ini menjawab 404. Hanya ada di role `face`/`all`. |
| `POST /speech/transcribe` | ✅ | Multipart `audio` (+ `language`, `include_segments`) → teks. Role `speech`/`all`. |
| `POST /speech/synthesize` | ✅ | JSON `text`, `voice` (alias), `rate`, `volume` → MP3 langsung di body. |
| `GET /speech/voices` | ✅ | Alias voice yang dikonfigurasi — tanpa panggilan jaringan. |
| `GET /speech/capabilities` | ✅ | Batas dan fitur aktif, dari konfigurasi saja. |
| `POST /ocr/extract` | ✅ | Multipart `file` (PNG/PDF) + `languages`, `detail`, `mode`, `page_from/to` → `{success, request_id, data: [halaman], meta}`. Role `ocr`/`all`. |
| `POST /ocr/extract-fields` | ✅ | Multipart `file` + `schema` (JSON string) + `options`, `languages`, `page_from/to` → `{success, request_id, data (hanya field diminta), meta (status, field_results, semantic, verification, timings)}`. Role `ocr`/`all`. |
| `GET /ocr/extract-fields/capabilities` | ✅ | Tipe, kata kunci, operasi derivasi, batas, dan status model semantik — dari konfigurasi saja. |
| `GET /ocr/ready` | ❌ | Siap membaca dokumen atau alasan tidak (`disabled`, `engine_not_installed`, `language_data_missing`, …). Terbuka seperti `/health`: probe tak punya kunci. |

Bentuk respons ada di `app/schemas/`. Field yang dimaksudkan untuk di-gate: **`passed`**.
`match` hanya bernilai true saat `decision is MATCH`; `passed` menambahkan syarat liveness.

---

## 3. Struktur kode

```
app/
  main.py                factory FastAPI, CORS, lifespan (validasi config + warm-up), route /demo
  api/
    deps.py              singleton engine/sampler/limiter via @lru_cache; GuardDep
    security.py          API key — satu-satunya kendali akses
    throttle.py          rate limit fixed-window, per proses
    routes/{verify,liveness,health}.py
  core/
    config.py            SEMUA setting (pydantic-settings, prefix FSA_)
    errors.py            AppError → JSON {error: {code, message, details}} (+ headers opsional)
    concurrency.py       bounded_slot: menunggu slot paling lama N detik, lalu 503 `busy`
    disconnect.py        until_disconnect + check_abandoned + pembungkus engine/sampler
    logging.py
  schemas/{verification,liveness}.py
  services/
    face_engine.py       Protocol FaceEngine + InsightFaceEngine (provider lama; import lazy)
    face_opencv.py       OpenCvFaceEngine: YuNet + SFace; face_models.py (pin SHA-256), face_guard.py (lantai ambang)
    video.py             Protocol FrameSampler + OpenCVFrameSampler
    media.py             baca upload berbatas ukuran, decode, temp file, encode JPEG
    challenge.py         token HMAC + ACTION_CATALOGUE + ACTION_AXES
    liveness.py          metrik yaw/pitch/mata/mulut + LivenessAnalyzer
    verification.py      pipeline & keputusan (689 baris — file terbesar)
    speech/
      audio.py           upload audio tanpa ekstensi + validasi berlapis (PyAV, lazy)
      stt.py / tts.py    Protocol engine + service (batas, timeout, semaphore, telemetry)
      telemetry.py       satu event per request speech; sink log, siap untuk sink metrik
      providers/         faster_whisper.py, edge.py, factory + pemeriksaan kesiapan saat boot
  api/routes/speech.py   4 route, semuanya di balik GuardDep
  api/routes/ocr.py      /ocr/extract (GuardDep) dan /ocr/ready (terbuka)
  schemas/ocr.py         form dan respons OCR (envelope success/request_id/data/meta)
  services/ocr/
    service.py           orkestrasi: parameter, upload ke direktori privat, per halaman native/ocr/hybrid, batas piksel, deadline
    tesseract.py         mesin = proses anak (argv list, env sendiri, di-kill + di-reap), parse TSV, OSD
    glyphs.py            bentuk karakter mirip (O/0, 1/I): kalibrasi dari contoh halaman, bukan ambang tetap
  api/admission.py       middleware ASGI OCR: 413/503 dari kepala permintaan, sebelum body ditampung
    engine.py factory.py Protocol OcrEngine + pabrik + `library_problem()`
    pdf.py               PDFium di balik satu lock proses; teks native + kotak, render, cat putih
    imaging.py layout.py decode PNG, kontras, rotasi, deskew + map_back; kata → baris/halaman
    gate.py lifecycle.py OcrGate (semaphore sendiri + antrean terbatas); Deadline.checkpoint()
    pdf_isolated.py      klien proses-anak untuk PDFium (antarmuka = PdfFile); kill grup proses + reap
    pdf_worker.py        proses anak: batas rlimit, stdout dialihkan, protokol JSON-per-baris + bingkai biner
    pdf_wire.py          kawat JSON antara service dan pekerja (hanya data)
    fields/              ekstraksi field: schema, document (segmen/baris/label/kemiringan), lexicon, semantic
                         (ONNX lazy), matcher, engine (keputusan + pembacaan ulang), tables, normalize,
                         derive, verify (satu-satunya pintu nilai), results, service
  api/routes/ocr_fields.py  /ocr/extract-fields dan /capabilities (GuardDep)
  schemas/ocr_fields.py     form/respons ekstraksi field
  core/concurrency.py    bounded_slot: tunggu slot paling lama N detik, lalu 503 `busy`
  core/disconnect.py     until_disconnect + check_abandoned + pembungkus engine/sampler Face
  schemas/speech.py      request ketat (extra="forbid"), respons
deploy/                  template systemd/nginx/env — contoh, tanpa sizing
scripts/                 provision_stt_model, smoke_{face,speech,deploy}, benchmark_stt,
                         build_stt_corpus, linux_validation.sh
static/index.html
tests/                   engine, sampler, dan mesin speech palsu + test HTTP
```

Tidak ada Dockerfile, tidak ada config CI (validasi Linux lewat `scripts/linux_validation.sh`).

### Titik masuk yang perlu diketahui

- **`GuardDep`** (`app/api/deps.py:88`) adalah keseluruhan kendali akses. Route baru tanpa
  dependency ini = pintu terbuka baru. Urutannya penting dan dibungkus satu dependency
  (`guard()`): key diperiksa dulu, baru rate limit — supaya pemanggil tak dikenal tidak bisa
  menghabiskan kuota pemanggil yang dikenal.
- **`Settings`** (`app/core/config.py`) adalah satu-satunya sumber angka. ±46 field, semuanya
  punya padanan di `.env.example`. Komentar di file ini berisi alasan tiap default, termasuk
  hasil pengukuran — baca sebelum mengubah angka apa pun.
- **Dua Protocol** (`FaceEngine`, `FrameSampler`) ada supaya test bisa mengganti model. Test
  suite **tidak butuh bobot ONNX**: `tests/conftest.py` membangun landmark 68 titik yang benar
  secara geometris per pose, jadi matematika produksi tetap yang diuji.
- **Speech**: `SpeechToTextEngine`/`TextToSpeechEngine` (Protocol) → factory di
  `app/services/speech/providers/__init__.py`. Penyedia baru = satu kelas + satu cabang factory.
  Mounting per role ada di `create_app()` (`app/main.py`); fitur dimatikan lewat
  `require_stt`/`require_tts` di `deps.py` yang dideklarasikan **sebelum** engine, sehingga
  engine tidak pernah dibangun untuk fitur yang mati. Validasi setting Speech
  (`speech_config_problems`) hanya berjalan bila role melayani Speech.

---

## 4. Logika keputusan

### Video (`/face/verify`)

```
skor  = mean dari top-K frame terbaik,  K = min(len, max(3, ceil(0.3 × jumlah_frame)))
match = skor >= 0.38  AND  match_ratio >= 0.6
```

- Per frame, kalau ada beberapa wajah, yang dipilih adalah **yang paling mirip referensi**,
  bukan yang terbesar — supaya orang lewat di belakang tidak menjatuhkan skor. Liveness diukur
  pada wajah yang sama itu, supaya orang lain tidak bisa melakukan aksinya mewakili.
- `inconclusive` bila: frame berwajah < 3, atau |skor − threshold| ≤ 0.03, atau skor lolos tapi
  rasio frame kurang.

### Foto (`/face/verify-image`)

Satu still tidak punya frame untuk dirata-rata, jadi ketahanannya diambil dari sisi lain:

```
skor  = mean dari 3 similarity referensi terbaik (FSA_IMAGE_TOP_K_REFERENCES)
match = skor >= 0.38  AND  matched_references >= 3 (FSA_MIN_REFERENCE_MATCHES)
```

Syarat kedua bukan hiasan. Komentar di `config.py` menyimpan kasus yang memaksanya: pada
ambang 2, similarity `[0.62, 0.60, 0.05, 0.05, 0.05]` menghasilkan skor 0.42 dengan dua match
— dua foto orang yang salah di satu set enrolment cukup untuk lolos sebagai pemiliknya.

### Liveness

Semua diukur **relatif terhadap pose netral orang itu sendiri**, yaitu median seluruh klip —
bukan sudut absolut. Konsekuensinya diringkas di `ACTION_AXES` (`app/services/challenge.py`):
satu challenge **tidak boleh** menarik dua aksi pada sumbu yang sama. `look_up` + `look_down`
membuat median jatuh di tengah kedua ekstrem, kedua ekskursi terbelah dua, dan rekaman yang
benar ditolak. Karena itu `action_count` di-clamp ke jumlah sumbu berbeda dalam pool, bukan ke
ukuran pool.

Urutan aksi ditegakkan dengan cursor yang hanya maju (`LivenessAnalyzer.analyze`).

### Error yang punya kode terpisah dengan alasan

`ReferenceFacesUnusableError` vs `NoFaceDetectedError` — keduanya 422, tapi kodenya berbeda
karena pemanggil harus bisa membedakan "foto enrolment Anda tidak terbaca" dari "wajah Anda
tidak terlihat sekarang". Dulu keduanya `no_face_detected`, dan karyawan dengan satu foto
enrolment rusak disuruh mendekat ke kamera — instruksi yang mustahil dipenuhi.

---

## 5. Kondisi terukur

| Yang diperiksa | Hasil |
|---|---|
| `pytest` (branch Speech) | **1654 passed, 0 failed, 0 skipped** (206 Face/Liveness + 326 Speech + 1122 OCR, 654 di antaranya ekstraksi field), satu kali di commit `56eac9d` pada 2026-11-20, ±10 menit saat host sibuk (beban 4–6 dari 8 inti; ringkasan akhir ditekan `addopts = "-q"` ganda, jadi dihitung dari log: 1654 titik, tak ada `F`/`E`/`s`). Termasuk tes yang membuka uvicorn dan socket sungguhan; `test_ocr_fields_lifecycle.py::test_a_client_that_hangs_up_between_pages…` berbasis waktu dan **gagal berulang di `HEAD` lama maupun baru saat beban host ≥7** (lulus saat tenang) |
| Penggantian mesin Face (YuNet + SFace) | `pytest` penuh, satu kali, 2026-11-20: **1763 terkumpul, 1760 lulus, 3 gagal**, 336 dtk, beban host 14. Ketiga yang gagal adalah tes live berbasis waktu (`test_ocr_fields_lifecycle`, `test_ocr_lifecycle`, `test_speech_disconnect`; `started == 0`/panggilan kurang) pada kode yang **tidak** diubah; satu di antaranya dijalankan A/B berselang-seling: **gagal 5/5 di `HEAD` dan 5/5 di tree ini** pada beban 8–13, jadi bukan regresi, tetapi **belum pernah lulus bersih di host sibuk** — jalankan ulang di host tenang sebelum menyebutnya lulus. Tes Face baru: 109 (termasuk 22 dengan bobot nyata via `FSA_TEST_FACE_MODEL_DIR`) |
| Kalibrasi/akurasi Face (`scripts/evaluate_face_lfw.py`, LFW, aturan beku, jalan pertama) | SFace: pair 10-fold **99,33% ± 0,14%**; tingkat sistem pada split `test` (166 identitas): false accept **0,0317%** (batas atas 95% 0,038%), genuine diterima 99,41%; default `0.35/0.35/0.02`, lantai `0.285`. `buffalo_l` pada fold 0: lebih akurat (d′ 8,25 vs 5,61). **LFW, bukan karyawan, tanpa video**: aturan klip dan liveness tidak terkalibrasi. Bukan bagian suite |
| Sumber daya Face (`scripts/profile_face.py`, macOS, 1 thread/1 slot) | SFace idle 157 MiB, puncak 180 MiB, +0,3 MiB/60 request, `verify-image` p50 139 ms; `buffalo_l` idle 648 MiB, puncak 681 MiB (latensinya tidak sebanding: bertabrakan dengan beban host). Burst 12: 4×200 + 8×503 `Retry-After`. Linux 1 vCPU/1 GB **tidak diverifikasi** |
| Offline Face (`scripts/verify_face_offline.py`) | sandbox macOS, kontrol negatif terbukti, 8 skenario lulus, **0 percobaan eksternal tercatat**; Linux belum |
| Kontrak setelah penggantian Face | OpenAPI role `face`, `speech`, `ocr` identik byte-per-byte dengan `HEAD`; berkas terlindungi §B.3 diff kosong; `ruff check .` dan `pip check` bersih |
| OCR asli | Tesseract 5.5.4 + `tessdata_fast` 4.1.0 (ind, eng, osd; hash disematkan di `scripts/provision_ocr_languages.py`) dan pypdfium2 5.15.2 / PDFium 159, diverifikasi 2026-11-19 lewat route asli terhadap 19 dokumen sintetis (`scripts/verify_ocr.py`): 18 lulus; satu dokumen bersih **gagal** kriteria angka-persis karena "III" terbaca "111" (CER-nya 1,12%). Bukan bagian suite. Linux dan nginx belum dijalankan |
| Ekstraksi field asli | Tesseract + `multilingual-e5-small` int8 asli, 4 set × 20–30 dokumen sintetis (`scripts/verify_fields.py`, kriteria dan korpus dibekukan lebih dulu). Jalan pertama tiap set: lihat README ("Hasil evaluasi") — **dua set gagal recall, satu gagal presisi**; kode akhir: nilai kritis diterima 100% persis (n=111–114 per set), halusinasi 0, tetapi presisi `dev` 98,65% dan recall `heldout` 94,0% di bawah target. Angka akhir dipandu pengembangan. **Evaluasi independen (40 dokumen baru, ditulis tanpa akses ke engine, dibekukan lalu dijalankan sekali) GAGAL:** presisi 68,3%, recall teks jelas 51,7%, nilai kritis persis 81,2%, 37 field tak terduga, 9 nilai terkarang diterima (skema/tipe 100%); penyebab utama dan angka lengkap di README ("Evaluasi independen"). Bukan bagian suite |
| Pembeda karakter mirip (`glyphs.py`) | `scripts/verify_glyphs.py`: kode acak penuh `O/0/I/l/1` di halaman 5 baris, Tesseract asli, font sistem macOS. Set buta-5 (25 wajah font yang tak pernah diukur sebelum kode dibekukan), jalan pertama: kesehatan bukti **100,00%** (829/829 bersih, 806/806 terdegradasi), 0 bacaan benar dirusak; sebelumnya buta-1/3/4 **gagal** (97,9%/98,7%/99,1%) dan memaksa aturan ambang tetap, aturan bendera, dan kelas `I/l` diganti. Cakupan: ±13% salah-baca diperbaiki, ±2% ditahan, ±85% tidak terdeteksi. Pada korpus field: 1 nilai diperbaiki, 0 regresi. Hanya teks yang digambar, bukan pindaian nyata. Bukan bagian suite |
| Profil `low_resource` (server 1 vCPU/1 GB) | `scripts/profile_ocr.py` (pohon proses uvicorn+Tesseract+pekerja PDF, `phys_footprint` macOS), default vs low berselang-seling, **dari direktori tanpa `.env`**: tiga bersamaan 509–516 → **252–262 MiB**, antrean penuh 3×200 + 7×503 dengan `Retry-After`, PDF pindaian 249–261 MiB, idle 50,8 MiB, tanpa pertumbuhan/yatim. Model semantik: idle 484 MiB, puncak 594–759 MiB (tidak muat 512 MiB). Face ±834 MiB, STT ±822 MiB termuat: tiga layanan tidak muat di 1 GB. **Linux 1 vCPU/1 GB tidak diverifikasi** (host macOS; `CONSTRAINED_LINUX_RUNTIME_NOT_VERIFIED`). Bukan bagian suite |
| Evaluasi independen kedua (`field_corpus_independent2.py`, beku, jalan pertama, low_resource, semantik mati) | **GAGAL**: presisi 77,6%, recall teks jelas 53,3%, nilai kritis persis 93,2%, 22 item tak terduga, 25 nilai terkarang (10 di antaranya tanda hubung `-`, diperbaiki sesudahnya), asosiasi baris tabel 16,4%, cakupan deteksi glyph 20%. Korpus regresi lama naik ke presisi 93,4% tetapi tidak menggeneralisasi. Bukan bagian suite |
| Evaluasi independen ketiga WP-3 (`field_corpus_independent3.py`, beku di `19555ac`, jalan pertama, low_resource, semantik mati) | **GAGAL**: presisi 53,0%, recall teks jelas 27,3% (24,9% bila 4 dokumen yang ditolak `422 unsupported_format` dihitung), nilai kritis persis 65,9% (n=273), tak terduga 44, terkarang 22, asosiasi baris tabel 9,0%. Korpus ditulis subagen dari keluarga model yang sama (independensi terbatas). **Pasca-hoc** (setelah melihat tata letaknya; **bukan resmi**): presisi 91,6%, recall 59,3%, kritis 96,9%, tak terduga 17, terkarang 8 — masih gagal semua gerbang. Detail dan penyebab: README ("Evaluasi independen ketiga") |
| Alat ukur (`verify_fields.py`) | Diperbaiki sebelum korpus ketiga dibekukan: `luar` bukan lagi cocok di dalam `Keluarga`; nilai suntikan yang diterima dihitung sekali. Kriteria tidak berubah (sha256 `13a6bd32…`). Kelemahan yang **tidak** diperbaiki karena membekukan penilai: dokumen yang ditolak 422 keluar dari penyebut — dilaporkan terpisah |
| Kontrak setelah WP-3 | OpenAPI role `face`, `speech`, `ocr` **identik byte-per-byte** dengan `9b0b3af`; `pip check` bersih; `ruff check .` bersih; berkas terlindungi tak berubah (diff kosong) |
| Profil sumber daya setelah WP-3 (macOS, bukan Linux) | `profile_ocr.py run --profile low_resource`: puncak 241–259 MiB (sebelum WP-3: 243–264 MiB), idle 51 MiB, 3 bersamaan 248,6 MiB, antrean penuh 3×200 + 7×503, 0 proses yatim; pertumbuhan 40 permintaan berurutan +7,9 MiB menjadi dataran ±90 MiB. Biaya CPU pencocokan ±25 ms/dokumen (diukur terpisah; selisih CPU profil dengan run sebelumnya adalah beban host, bukan perubahan) |
| Model STT asli | `Systran/faster-whisper-small` (int8, CPU), `model.bin` sha256 `3e305921…`, dimuat offline 3,55 s; 15 berkas audio sintetis lewat route asli pada 2026-11-19. Bukan bagian suite (bobot 460 MB tidak masuk Git) — lihat catatan di §6 |
| `ruff check .` | **All checks passed** |
| `pip check` | bersih; menambah Speech tidak menggeser versi paket Face mana pun |
| Kontrak Face | OpenAPI role `face` **identik byte-per-byte** dengan `f1f002f`; skor `buffalo_l` nyata identik base vs branch, di kedua urutan import cv2/av |
| Python venv | 3.12.13 (rentang didukung: 3.10–3.12, batasan wheel onnxruntime+insightface) |
| Validasi Linux | **belum dijalankan** — `scripts/linux_validation.sh matrix` di Ubuntu 24.04 x86_64 |
| `.env` vs `.env.example` | Set key **identik** (dicek 2026-11-19; `.env` lokal, di-gitignore). Sempat tertinggal 26 key Speech — `FSA_RUNTIME_ROLE`, `FSA_STT_*`, `FSA_TTS_*` — karena `.env` dibuat sebelum modul Speech ada; kini diisi dengan nilai bawaan `.env.example`, jadi role tetap `face` dan STT/TTS mati |
| `.env` terisi | `FSA_API_KEYS` dan `FSA_CHALLENGE_SECRET` keduanya terisi. `.env` lokal **belum** memuat `FSA_FACE_*` dan masih menyebut `open_mouth` serta angka 0,38 secara eksplisit (tidak diubah: gitignored, berisi rahasia); angka eksplisit itu mengalahkan kalibrasi SFace dan `open_mouth` ditolak saat provider OpenCV dipilih eksplisit |

Versi terpasang, semuanya di dalam rentang `requirements.txt`: fastapi 0.141.1, uvicorn 0.52.4,
pydantic 2.13.5, numpy 2.2.6, opencv-python-headless 4.14.0.94, onnxruntime 1.29.0,
insightface 0.7.3; Speech: av 17.1.0, faster-whisper 1.2.1, ctranslate2 4.8.2, edge-tts 7.2.8.

### Selisih kecil yang ditemukan (tidak ada yang merusak)

1. ~~`README.md` menyebut "90 test"~~ — sudah diperbarui ke jumlah sekarang.
2. **`.env` lokal memakai `FSA_LIVENESS_MAX_SAMPLED_FRAMES=36`, `.env.example` 60.** Ini
   penyetelan sengaja — 36 frame ≈ 11,2s vs 60 frame ≈ 14,9s, dan aman karena pool aksi default
   tidak memuat `blink`. Alasannya terdokumentasi di `config.py`.
3. **`ApiKeyDep` (`app/api/security.py:89`) tidak dipakai di mana pun.** Route memakai
   `GuardDep`, yang benar karena itu menyertakan rate limit. Alias yang tersisa.
4. **Tidak ada CI**, dan repo ini tidak memakai GitHub Actions. `requirements-test.txt`
   (tanpa faster-whisper/edge-tts, dengan PyAV) adalah set ringan untuk suite.
5. **Cacat Face yang ditemukan di review diperbaiki di `main`, bukan di branch Speech.**
   `SPEECH_MODULE_PLAN.md` §B.3 melarang menyentuh `verification.py`, `media.py`,
   `security.py`, `throttle.py` dan kawan-kawannya dari pekerjaan Speech. Perbaikannya
   dikerjakan di branch `fix/face-hardening` (dari `main`) dan masuk ke sini lewat
   `git merge main`, bukan lewat commit di branch ini: batas piksel gambar, band
   `inconclusive` simetris, batas tunggu slot inference, nama file jahat, key non-ASCII,
   similarity `0.0`, memori rate limiter. Perbaikan Face berikutnya mengikuti jalur yang
   sama. `app/core/concurrency.py`, `ServiceBusyError`, dan dukungan header di `AppError`
   dipakai Face dan Speech; isinya identik di kedua sisi.
6. **`/health` di runtime `speech` melaporkan kontrak Face** (`model: buffalo_l`,
   `model_loaded: false`) — sengaja, `SPEECH_MODULE_PLAN.md` §R.2 butir 9 dan test
   `test_health_keeps_its_contract_on_the_speech_role`. Itu **bukan** sinyal kesiapan
   STT/TTS: untuk itu lihat log boot (`stt_provisioning_problem`) dan `/speech/capabilities`.
   nginx tidak mengarahkan `/api/v1/health` ke runtime Speech.
7. **Aplikasi sendiri menjawab `/docs`, `/redoc`, `/openapi.json`, `/` dan `/demo` tanpa
   key** — jadi kalimat "semua kecuali `/health` menuntut key" berlaku untuk API, bukan
   untuk halaman-halaman itu. Yang menutupnya adalah nginx (`location / { return 404; }`,
   `deploy/nginx/fsa.conf`); checklist go-live di README memeriksanya.

---

## 6. Batasan desain — jangan diperlakukan sebagai bug

Ini semua sudah diketahui, terdokumentasi di `README.md:871`, dan dipilih sadar:

- **Rate limit dihitung per proses, di memori.** Jalan dua worker uvicorn → limit efektif
  berlipat dua. Dinyatakan terbuka di docstring `app/api/throttle.py`. Untuk pembatasan yang
  sungguhan, tempatnya di reverse proxy — contoh nginx ada di README. Hitungannya per
  kunci **dan** `X-Tenant`, dan header itu dikirim pemanggil: batas per-kunci di atas semua
  workspace sengaja tidak ada di aplikasi (lihat komentar `deploy/nginx/fsa-zones.conf`).
- **Klien yang memutus koneksi menghentikan pekerjaan sejauh yang aman, bukan lebih.**
  Starlette tidak membatalkan handler saat klien pergi; `app/core/disconnect.py` memeriksanya
  sendiri. Request yang **mengantre** dibatalkan (hanya tahap ini yang dibatalkan dari luar:
  belum ada yang berjalan). Request yang **berjalan** dihentikan oleh pemeriksaannya sendiri di
  titik aman — di antara panggilan model (Face, lewat `CancellableFaceEngine`/`...Sampler` di
  `deps.py`), di antara chunk (TTS), dan sebelum panggilan model (STT) — karena pembatalan
  dikirim ke kode mana pun yang sedang menunggu, dan cleanup penyedia (menutup socket) terpotong
  di `await` pertamanya. Satu panggilan native (ONNX/CTranslate2/decode OpenCV) **tidak bisa
  diinterupsi**: ia selesai, hasilnya dibuang, slot dilepas sekali setelahnya. Ini bukan hard
  cancellation. Jangan mengubah `until_disconnect` agar membatalkan request yang sedang berjalan.
- **Audio tanpa ucapan tidak mengklaim bahasa.** Model mengembalikan bahasa bawaan (`en`, 0,39)
  untuk hening/derau; kode membuangnya (`language: null`) dan tidak memeriksanya pada allow-list.
  Keterbatasan model yang terukur dan **tidak** ditutup: klip ±0,5 detik bisa salah dideteksi
  ("Ya." → Inggris), dan satu klip hanya ditranskripsi dalam satu bahasa.
- **Body multipart diparse dan di-spool sebelum API key diperiksa.** FastAPI membaca form
  sebelum dependency apa pun jalan, jadi `GuardDep` tidak melindungi disk/CPU dari upload
  tanpa kunci (terbukti: parser berjalan sekali sebelum 401, di Face dan Speech). Batas yang
  sebenarnya ada di nginx: `client_max_body_size` (128m Face, 32m Speech) untuk ukuran satu body,
  dan zona **per-pengirim** `fsa_sender` + `limit_conn` (dikunci pada alamat klien,
  `deploy/nginx/fsa-zones.conf`) untuk jumlahnya. Zona per-workspace (`faceapi`/`speech`/`ocr`)
  dikunci pada header kiriman pemanggil, jadi **tidak** membatasi pengirim tanpa kunci — jangan
  menyebutnya sebagai batas itu. Jangan menjalankan aplikasi ini langsung ke jaringan tanpa
  reverse proxy. Menambah batas ukuran body di aplikasi ditimbang dan **tidak** dipilih.
- **Token challenge bisa dipakai ulang selama masih berlaku.** Tanda tangan HMAC membuktikan
  token itu asli, bukan bahwa belum pernah dipakai, dan service stateless tidak bisa tahu.
  Sekali-pakai adalah tanggung jawab pemanggil: klaim `challenge_id` **dari payload token**
  (bukan dari field terpisah kiriman klien) pada indeks unik, **sebelum** request dikirim.
- **`/face/verify-image` tidak melaporkan liveness apa pun.** Still tidak bisa membawa sinyal
  liveness — pose diukur antar-frame, foto punya satu. Ini penolakan eksplisit, bukan fitur yang
  belum ada. Siapa pun yang memanggilnya memiliki pertanyaan itu sendiri.
- **Liveness ini bukan anti-spoofing lengkap.** Menghadang foto diangkat dan video lama diputar
  ulang; tidak menghadang deepfake real-time.
- **`blink` paling tidak andal** (kedipan ±0,2s vs sampling ±10 fps) dan sengaja tidak masuk
  pool default.
- **`FSA_CORS_ORIGINS` bukan kendali akses.** CORS adalah aturan yang diterapkan browser pada
  dirinya sendiri; curl, klien mobile, dan skrip mengabaikannya. Pemanggil service ini adalah
  server.
- **Profil `low_resource` dikalahkan oleh setiap nilai eksplisit, termasuk `.env` yang disalin dari
  `.env.example`** (yang menuliskan semua `FSA_OCR_*`). Benchmark/evaluasi profil harus berjalan dari
  direktori tanpa `.env` (`profile_ocr.py` dan `verify_fields.py --profile` melakukannya) dan log boot
  menyebut setiap nilai yang menimpa profil. `FSA_OCR_MIN_RENDER_DPI` bawaannya tidak diisi (= DPI render):
  jangan memberinya default angka, itu membuat deployment lama yang menurunkan DPI gagal boot.
- **Satu slot untuk seluruh permintaan** (`FSA_OCR_SINGLE_SLOT`): sesi memegangnya sampai blok selesai dan
  layanan field tidak meminta slot kedua (bisa menunggu dirinya sendiri). Jangan memindahkan `yield` keluar dari
  `AsyncExitStack` di `OcrService.session`.
- **`cv2.setNumThreads` tidak berefek di macOS** (backend GCD); di Linux belum diverifikasi. Jangan menyimpulkan
  jumlah thread dari `getNumThreads()` di mesin pengembangan.
- **Baris-hanya-deskripsi di bawah rekaman tabel dibaca sebagai lanjutan** (ambigu secara geometri dengan
  rekaman berjumlah kosong; ada tesnya). Tanda hubung penuh (`-`, `--`, `—`) adalah `null`, bukan nilai dan
  bukan nol. Uji "kata berikutnya muat?" untuk mendeteksi lanjutan pernah ditambahkan dan dicabut: ia
  menurunkan presisi korpus regresi dari 91,8% ke 81,8%.
- **Pembeda karakter mirip (`app/services/ocr/glyphs.py`) tidak boleh diberi aturan ambang tetap.**
  Ambang lebar `0` vs `O` sehat 100% pada 10 font pengembangan dan 97,9% pada 16 font yang belum dilihat;
  aturan "bendera" salah pada huruf miring; kelas `I/l` tanpa salah satu anggotanya salah menggolongkan `I`
  berserif. Yang tersisa hanya nol bertanda dan kalibrasi dari contoh halaman itu sendiri, dengan `I` dan `l`
  satu kelas. Setiap perubahan aturan harus diukur ulang dengan `scripts/verify_glyphs.py` pada font yang
  belum pernah diukur (set `blind*` yang sudah dipakai bukan bukti lagi) dan tidak boleh merusak satu pun
  bacaan benar. Teks mentah `/ocr/extract` sengaja tidak diubah.
- **Lisensi bobot Face.** `buffalo_l` non-komersial (InsightFace). YuNet + SFace: hak komersial **tidak
  terverifikasi** (SFace tanpa berkas lisensi di repo asal dan tanpa pernyataan dataset latih untuk berkas
  persisnya; YuNet dilatih pada WIDER FACE, CC BY-NC-ND). Jangan mengisi `FSA_FACE_MODEL_LICENSE_ACK` di
  deployment komersial tanpa tinjauan, dan jangan menghapus gerbangnya.
- **Angka keputusan Face mengikuti provider** (`FACE_OPENCV_DEFAULTS` di `config.py`; asalnya
  `scripts/evaluate_face_lfw.py`, aturan beku, jalan pertama resmi). Jangan menyalin 0,38/0,03 milik `buffalo_l` ke
  SFace dan sebaliknya, dan jangan menurunkan `min_match_threshold` agar suatu tes lulus. Kalibrasi itu
  **LFW, bukan karyawan, tanpa video**: aturan klip dan liveness tidak terkalibrasi.
- **Provider OpenCV hanya punya 5 titik wajah**: `blink`/`open_mouth` ditolak saat boot, bukan dipendekkan diam-diam.
  Ruang tantangan lebih kecil (2 sumbu). Jangan menambahkan titik buatan.
- **Speech sinkron dan dibatasi.** Panjang audio dibatasi `FSA_STT_MAX_AUDIO_SECONDS` (kebijakan
  API, bukan hardware); bukan platform transkripsi jangka panjang.
- **Validasi audio: decoder yang berwenang.** Content-Type yang dideklarasikan hanya lapis
  kasar (dan sengaja menerima `video/webm`/`application/octet-stream`); nama file tidak pernah
  dibaca. Lihat `app/services/speech/audio.py`.
- **422 validasi skema memakai bentuk FastAPI `{"detail": [...]}`**, bukan envelope `error` —
  konsisten dengan endpoint Face; handler baru sengaja tidak ditambahkan.
- **Threshold per-request** (`match_threshold`, `min_match_ratio`) bisa dikirim pemanggil karena
  satu deployment melayani beberapa workspace dengan kamera dan pencahayaan berbeda. Hanya dua
  itu yang bisa ditimpa — frame threshold, jendela top-K, dan inconclusive band adalah properti
  cara skor dihitung, dan membiarkan pemanggil menggesernya sama dengan membiarkannya menggeser
  arti skor yang ia terima.

- **OCR bukan platform dokumen.** Hanya membaca: tidak menafsirkan, memvalidasi, atau menyimpan. Akurasi
  terukur hanya pada dokumen sintetis tercetak (`scripts/verify_ocr.py`); satu fixture bersih gagal
  kriteria angka-persis ("III" → "111"), dilaporkan apa adanya dan **tidak** diperbaiki dengan mengubah
  teks harapan atau ambang. Jangan menyatakan akurasi untuk dokumen produksi dari angka itu.
- **Yang bisa dihentikan keras: Tesseract dan (dengan isolasi) PDFium** — proses anak di-kill bersama
  grupnya saat deadline atau klien pergi. Decode/konversi gambar tetap panggilan native dalam proses:
  tidak bisa diinterupsi; deadline hanya efektif di antara halaman dan sebelum panggilan mesin. Dengan
  `FSA_OCR_PDF_ISOLATION=off` (hanya dev/tes) PDFium kembali dalam proses. Isolasi *mengurung* crash
  dan hang; ia tidak membuat PDFium aman, dan pekerja berjalan sebagai pengguna yang sama
  (batas memori `RLIMIT_AS` tidak ditegakkan macOS; Linux belum diverifikasi).
- **PDFium diserialisasi satu lock per proses** (pada pekerja, tiap dokumen punya prosesnya sendiri). Beberapa worker uvicorn = beberapa proses = beberapa
  PDFium; kapasitas `FSA_OCR_MAX_CONCURRENT` dihitung per worker. Jangan menghapus lock itu.
- **OCR dan Face berebut CPU di host yang sama** (terukur ±1,7× lebih lambat untuk Face). Isolasi CPU
  antar-proses adalah urusan deployment (`CPUQuota`), bukan aplikasi.
- **Gambar di halaman yang sudah punya teks native hanya dibaca bila menutup ≥ 15% halaman**, dan hanya
  kata ber-confidence ≥ 0,60 yang dipakai (`hybrid`). Itu pilihan untuk tidak menghasilkan "teks" dari foto.

---

## 7. Perintah

```bash
make install       # venv + runtime penuh (model ONNX diunduh saat request pertama)
make install-test  # cukup untuk menjalankan suite, tanpa ~300MB bobot ONNX
make run           # uvicorn --reload di 127.0.0.1:8001
make serve         # 2 worker, gaya produksi
make test          # pytest
make lint          # ruff check
make fmt           # ruff check --fix + format; berkas terlindungi/beku dikecualikan di pyproject

# Speech
scripts/provision_stt_model.py --env-file <speech.env>   # unduh + verifikasi offline
scripts/linux_validation.sh matrix|benchmark|staging      # gerbang Linux
scripts/benchmark_stt.py <korpus> --models base small     # karakteristik model di host ini
```

Port default **8001**, bukan 8000: 8000 dipakai Laravel pada pemasangan gabungan.

`Makefile` mengandung logika pencarian interpreter dan penyehatan venv yang tidak sepele —
mendeteksi `.venv` yang dipindah antar-direktori, membuang venv proyek lain dari PATH sebelum
mencari interpreter, dan menambal bug template `activate` pada build CPython tertentu. Setiap
blok punya komentar yang menjelaskan kegagalan apa yang dicegahnya. Jangan disederhanakan tanpa
membaca komentarnya.

---

## 8. Konvensi

- Bahasa: **komentar & docstring dalam bahasa Inggris**, dokumentasi pengguna (`README.md`,
  `Makefile`, instruksi liveness yang dilihat user) **dalam bahasa Indonesia**.
- Komentar di repo ini menjelaskan **mengapa**, sering dengan kasus kegagalan konkret yang
  memaksa keputusan itu. Perlakukan sebagai catatan keputusan, bukan noise. Kalau sebuah angka
  atau cabang terlihat aneh, komentar di atasnya biasanya menjelaskan alasannya.
- Ruff: `line-length = 100`, target `py310`, rules `E,F,I,UP,B,SIM`, `B008` di-ignore (FastAPI
  memakai callable sebagai default argumen dengan sengaja).
- `from __future__ import annotations` di setiap modul.
- Dependency berat (`cv2`, `insightface`, `onnxruntime`, `pypdfium2`, `PIL`) **diimpor lazy di dalam fungsi**,
  supaya aplikasi, skema OpenAPI, dan test bisa jalan tanpa model tersedia. Pertahankan pola
  ini.
- Error domain selalu turunan `AppError` dengan `code` + `status_code`, supaya bentuk JSON-nya
  konsisten.
- Log Speech: satu baris `speech.stt|speech.tts key=value` per request dari
  `app/services/speech/telemetry.py` — tidak pernah audio, transkrip, teks TTS, atau identifier
  voice penyedia. Error ke pemanggil memakai kode alasan (`details.reason`), detail library ke log.
- Request Speech ketat: field tidak dikenal → 422. Regex kontrak memakai `fullmatch` (`$` di
  Python cocok sebelum newline di akhir).
- Log menyebut **label** kunci API, bukan kuncinya. Perbandingan kunci memakai
  `hmac.compare_digest` atas **bytes** tanpa early exit — keduanya disengaja (timing leak, dan
  byte >127 pada header yang pernah membuat 500 alih-alih 401).


---

## 9. Ekstraksi field: apa yang perlu diketahui sebelum mengubahnya

- **`ruff format` tidak boleh menyentuh berkas terlindungi atau korpus beku — dan sekarang
  konfigurasinya yang menjaga, bukan ingatan.** Dua kali pekerjaan ini memformat ulang `verification.py`,
  `media.py`, dan lainnya tanpa sengaja dan harus dikembalikan dengan `git checkout`. Berkas §B.3,
  `scripts/field_corpus*.py`, dan berkas Face yang dirawat di `main` ada di `[tool.ruff.format] exclude`
  (`pyproject.toml`, dengan `force-exclude`), jadi `make fmt` dan `ruff format <berkas>` melewatinya;
  `tests/test_ops_scripts.py` gagal bila salah satunya kembali bisa diformat. Jangan menghapus baris dari
  daftar itu agar suatu berkas "rapi", dan tetap periksa `git diff --stat HEAD -- <berkas terlindungi>` kosong.
- **Mutasi dulu, percaya kemudian.** Aturan inti diuji dengan menonaktifkannya satu per satu dan
  memastikan suite gagal; beberapa mutan sengaja dibiarkan (pengaman berlapis) dan itu tercatat di laporan.
- **Tiga kegagalan generik yang ditemukan dari korpus nyata** (semua punya test): tabel tertukar
  kolomnya saat judul `Jumlah` diklaim dua field (kecocokan persis menang, yang seri diberikan ke
  tak satu pun), baris tabel terpecah pada pindaian miring (kemiringan halaman dikoreksi), dan header
  yang kehilangan satu judul di satu halaman dianggap tabel kedua (kolom sejajar = tabel yang sama).
  Sebelum menyetel angka (`BAND`, `ACCEPT`, `SEMANTIC_*`), jalankan `scripts/verify_fields.py --split dev`.
- **Geometri tabel (WP-3), dan apa yang masih ambigu.** Kolom adalah *sel judul*, bukan satu kata; kata
  ekstra di sel judul bergabung ke kolom hanya bila baris di bawahnya **tidak** memperlihatkan sel terpisah
  (`_settle_columns` — jangan menggabungkan dari header saja; tes lama `Item Description`/`Qty Harga` menjaga ini).
  Kemiringan dicari dari posisi sel (`document._fit_slope`, total tinggi baris minimum, ambang 8%); jangan
  memakai jumlah baris sebagai ukuran (datar di satu rentang kemiringan). Kolom penghitung (`No`/`Nomor`/`Urut`,
  ≥3 angka naik) memutus baris lanjutan vs. record; **tanpa penghitung, baris teks-saja yang sejajar di bawah
  record tetap ambigu** (lanjutan sel atau record dengan angka kosong) dan aturan lama (lanjutan di tabel
  bertipe) berlaku. Jangan "memperbaikinya" dengan ambang jarak: sudah dicoba dan menciptakan baris hantu.
  Judul parsial (`Batch No.` untuk `batch`) hanya dalam baris yang sudah punya satu judul yang jelas; satu sel
  header utuh; field memilih judul yang memuat *nama miliknya*. Provenansi sel (`tables._unproven`) adalah
  invarian pertahanan: ia tidak menembak pada korpus mana pun; jangan melonggarkannya agar suatu tes lulus.
- **Heuristik penerimaan bukan jaminan.** `instruction_in_text` adalah daftar frasa, bukan pertahanan injeksi
  lengkap; `not_a_phone_number` berpusat Indonesia (`+`, `(`, `0`, `62`); tanda hubung tunggal di field datar
  adalah `not_found/placeholder` (bukan `invalid`). Label bergaya `A - B` hanya dibelah bila `A` menamai field
  yang diminta (`doc.dash_labels`); jangan menjadikannya label umum — nilai seperti `Batam - Tanjung Pinang` hilang.
- **Alat ukur juga diuji.** `scripts/verify_fields.py` pernah menghitung `luar` di dalam `Keluarga` dan
  menghitung nilai suntikan dua kali; diperbaiki **sebelum** korpus ketiga dibekukan (`tests/test_verify_fields_scoring.py`).
  Kriteria (`CRITERIA`, sha256 `13a6bd32…`) tidak berubah. Korpus ketiga ditulis oleh subagen dari keluarga
  model yang sama dengan implementer (dilarang membaca mesin/tes/hasil): independensinya terbatas dan bukan
  penilai manusia.
- **Model semantik tidak boleh jadi satu-satunya alasan menerima sebuah nilai.** `ocr_semantic_accept_alone`
  mati; ukurannya kecil di held-out (+0,4 poin recall). Jangan mengubahnya menjadi sumber kebenaran.

## 10. Kebijakan permanen OCR: self-hosted, offline, nol biaya pihak ketiga

Dokumen lengkapnya di `README.md` ("Kebijakan OCR"). Yang harus diingat saat mengubah kode:

- **Tidak ada layanan eksternal pada jalur OCR, ada atau tidak ada kuota gratis.** Jangan menambahkan
  `requests`/`httpx`/SDK AI/`huggingface_hub` ke `app/services/ocr`, penyedia yang dapat dikonfigurasi
  lewat URL/kunci, atau fallback "bila lokal gagal". `tests/test_ocr_zero_dependency_guard.py` akan gagal.
- **Model tidak pernah diunduh oleh request.** Hanya skrip `provision_*` yang boleh menjangkau jaringan, dan
  hanya ke publisher artefak. Direktori model tanpa `model_manifest.json` atau dengan berkas yang tak cocok
  ditolak. Jangan menyimpan bobot di Git.
- **Lisensi kode bukan lisensi bobot.** Model semantik lolos MIT di kartu publisher tetapi memuat MS MARCO
  (syarat: riset non-komersial) pada data fine-tuning: *tidak diotorisasi untuk rilis komersial* sampai
  ditinjau. Face (`buffalo_l`) punya bobot non-komersial (blocker lisensi); Speech TTS bergantung layanan
  online Microsoft Edge (blocker kebijakan). Keduanya dilaporkan, **tidak** diubah dari pekerjaan OCR.
- **Bukti offline bukan konfigurasi.** `scripts/verify_offline.py` menjalankan runtime di dalam sandbox yang
  menolak jaringan keluar, dengan kontrol negatif. Perekam yang tidak pernah mencatat apa pun tidak
  membuktikan apa pun: tiap proses (server dan setiap pekerja PDF) menulis penanda pemasangan hook.
- **Rotasi halaman diverifikasi dengan membaca.** Deteksi orientasi pada halaman jarang-teks pernah memutar
  180° dan menghasilkan sampah; `_read_picture` membaca halaman asli bila hasil yang diputar buruk.

## 11. Control Panel Windows (`controlpanel/`, `packaging/windows/`, `tests_controlpanel/`)

Paket terpisah dari `app/`: **tidak mengimpor `app`**, ringan (psutil + PySide6), dirilis terpisah dari
engine. Memanggil engine sebagai proses anak (`controlpanel.api_host run --service <nama>`, di bundle:
`fsa-api.exe`) dan hanya berbicara lewat HTTP, berkas log, berkas state, dan berkas permintaan-stop.

- **Kebenaran status ada tiga sumber**: proses yang dicatat layanan sendiri (pid + waktu pembuatan, jadi pid
  yang didaur ulang tidak dikira milik kita), health check HTTP, dan niat panel (`wanted`) untuk membedakan
  crash dari stop. "Running" = hidup **dan** health 2xx. Hanya proses yang terbukti milik kita yang pernah
  di-signal/di-kill; yang menduduki port hanya dilaporkan.
- **Satu instance per layanan** lewat kunci berkas OS (`procs.InstanceLock`), dipegang host; sama untuk mode
  manual dan Windows Service, jadi keduanya tak bisa jalan bersamaan.
- **Kredensial**: dibuat di mesin ini, disimpan di `config/secrets/<nama>.env` (0600 / icacls), tidak pernah di
  `services.json`, XML WinSW, installer, UI (hanya label), atau log (`sanitize.py` + `SanitizingFilter` di host).
  `FSA_DEBUG` selalu dipaksa `false`; panel tidak pernah mematikan autentikasi.
- **Tambalan engine untuk Windows** (aditif, perilaku POSIX tak berubah): `tesseract._kill_group` (taskkill
  /T, karena tak ada `killpg`/`SIGKILL`), `pdf_worker._limits` (lewati rlimit). `pdf_isolated` memakai
  `selectors` pada pipa (hanya socket di Windows) sehingga di Windows `FSA_OCR_PDF_ISOLATION=off` dipaksa
  `launch.build_env`: **jangan** mengubahnya jadi `process` tanpa menulis ulang pembacaan pipa dan mengujinya di Windows.
- **Status bukti**: dijalankan nyata di macOS (runtime Face asli di bawah Supervisor: start, health, 401,
  duplikat ditolak, `kill -9` dipulihkan, batas restart, bentrok port, adopsi setelah panel ditutup, tak ada
  proses yatim, kunci tak bocor ke log). **Belum pernah dijalankan di Windows**: PyInstaller, Inno Setup, WinSW,
  elevasi UAC, `icacls`, `msvcrt.locking`, `CREATE_NO_WINDOW`, uvicorn multi-worker, penanganan sinyal.
  Jangan menyebut "READY" sebelum `.github/workflows/windows-build.yml` hijau dan VM Windows bersih menguji.
- Menjalankan: `QT_QPA_PLATFORM=offscreen` untuk tes GUI; `pytest tests_controlpanel -o addopts=""`
  (`-m "not integration"` melewati yang menjalankan engine sungguhan, ±10 dtk).
