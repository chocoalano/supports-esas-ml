# Face Similarity API

FastAPI starter kit untuk **mengukur kemiripan wajah** antara 5 foto referensi dan sebuah
video rekaman — atau satu foto — plus **liveness challenge** untuk memastikan yang direkam
adalah orang hidup di depan kamera. Stateless sepenuhnya: tidak ada database, tidak ada penyimpanan file, tidak
ada antrean. Satu request masuk → skor keluar, semua file sementara dihapus.

- Deteksi + embedding wajah: **OpenCV YuNet + SFace** (128-d, cosine) dari dua berkas ONNX lokal;
  `buffalo_l` hanya provider lama — lihat "Face engine".
- Video di-sample beberapa frame, tiap wajah dibandingkan ke seluruh foto referensi.
- Liveness: server memberi aksi acak yang ditandatangani HMAC — gerakan kepala (menoleh,
  mendongak, menunduk); buka mulut dan berkedip hanya dengan provider lama, karena YuNet hanya
  memberi 5 titik wajah — lalu memeriksa aksi itu benar dilakukan **dan berurutan**.
- Halaman demo dengan perekam webcam + pemandu aksi di `/demo`.
- **Tertutup secara default.** Setiap endpoint API kecuali dua probe kesiapan (`/health`, dan
  `/ocr/ready` di runtime OCR) menuntut header `X-API-Key`, dan tanpa `FSA_API_KEYS`
  terkonfigurasi servis menolak semuanya — lihat [Autentikasi](#autentikasi).
- **Modul OCR** (opsional, runtime terpisah): teks dan field dari PNG/PDF, sepenuhnya lokal —
  lihat [Modul OCR](#modul-ocr-pngpdf--teks).
- **Modul Speech** (opsional, runtime terpisah): speech-to-text dengan faster-whisper dan
  text-to-speech MP3, di balik kontrak yang tidak bergantung pada penyedianya — lihat
  [Modul Speech](#modul-speech-stt--tts).

**Jalan cepat**

| Mau apa | Ke mana |
|---|---|
| Menjalankan di laptop | [Instalasi](#instalasi) |
| Memanggilnya dari kode | [Autentikasi](#autentikasi) lalu [Endpoint](#endpoint) |
| Memasangnya dari Laravel | [Integrasi dari Laravel](#integrasi-dari-laravel) |
| Menaikkan ke server | [Deployment di server](#deployment-di-server) |
| Memperbarui server yang sudah berjalan | [Memperbarui deployment](#9-memperbarui-deployment-yang-sudah-berjalan) |
| Membaca dokumen (OCR) | [Modul OCR](#modul-ocr-pngpdf--teks) |
| Menyetel ketat/longgarnya | [Menyetel threshold](#menyetel-threshold) |
| Speech-to-text / text-to-speech | [Modul Speech](#modul-speech-stt--tts) |

---

## Cara kerja

```
5 foto  ──► decode ──► deteksi wajah ──► embedding (128-d SFace, ternormalisasi)
                                              │
                                    cohesion check (5 foto ini orang yang sama?)
                                              │
video   ──► sampling frame ──► deteksi wajah ──► embedding ──► cosine similarity
                                    │                              │
                           5 titik wajah (YuNet)           skor = mean top-K frame
                                    │                       + rasio frame cocok
                               yaw / pitch                         │
                                    │                     match / no_match / inconclusive
                          aksi tantangan terpenuhi?                │
                                    └──────────────┬───────────────┘
                                              passed

satu foto ──► deteksi wajah ──► embedding ──► skor = mean 3 referensi terbaik
(/face/verify-image)                          + ≥ 3 referensi setuju  ──► passed (tanpa liveness)
```

Diagram ini menggambarkan engine bawaan (YuNet + SFace). Dengan provider lama `insightface`
embedding-nya 512-d dan ada landmark 68 titik, sehingga mata dan mulut juga bisa diukur.

Detail keputusan kemiripan:

| Langkah | Aturan |
|---|---|
| Wajah per foto referensi | Wajah terbesar dipakai; foto tanpa wajah ditolak |
| Cohesion referensi | Rata-rata similarity antar foto; di bawah `0.35` → warning "bukan orang yang sama" |
| Wajah per frame video | Kalau ada beberapa wajah, dipilih yang **paling mirip** referensi (orang lewat tidak merusak skor) |
| Skor akhir | Rata-rata `top-K` frame terbaik (`K = max(3, 30% frame)`) — tahan terhadap frame blur/miring |
| `match` | `score >= 0.35` **dan** `match_ratio >= 0.6` |
| `inconclusive` | Frame berwajah < 3, atau skor terlalu dekat threshold (±0.02), atau skor lolos tapi rasio frame kurang |
| `no_match` | Selain di atas |

`0.35` dan `±0.02` adalah bawaan engine YuNet + SFace (kalibrasi LFW, lihat "Face engine");
provider lama `insightface` memakai `0.38` dan `±0.03` — skala skornya berbeda, jadi angkanya
tidak boleh dipindahkan dari satu ke yang lain. Untuk satu foto (`/face/verify-image`) aturannya
ada di bagian endpoint itu. Semua angka bisa diubah lewat `.env` (lihat `.env.example`).

---

## Instalasi

Butuh **Python 3.10, 3.11, atau 3.12** — batasan wheel `onnxruntime` (OCR) dan, bila dipakai, `insightface`,
dan 3.13+ belum termasuk. Versi mana pun dari ketiganya boleh; tidak ada yang wajib 3.11.

```bash
cd supports
cp .env.example .env

make install    # cari interpreter yang ada, buat .venv, pasang dependensi
make run        # http://127.0.0.1:8001
```

`make install` memilih sendiri `python3.12`, `python3.11`, atau `python3.10` — yang mana pun
lebih dulu ditemukan di PATH. Kalau interpreternya ada di tempat lain, sebutkan:
`make install PY=/usr/local/bin/python3.11`.

Belum punya satu pun dari ketiganya:

```bash
brew install python@3.12                                        # macOS
sudo apt install python3.12 python3.12-venv python3.12-dev      # Ubuntu 24.04
sudo apt install python3.11 python3.11-venv python3.11-dev      # Ubuntu 22.04
```

Tanpa `make` (isinya persis sama):

```bash
PY=$(command -v python3.12 || command -v python3.11 || command -v python3.10)
"$PY" -m venv .venv
source .venv/bin/activate
pip install --upgrade pip "cython<3.1" "numpy<2.3"   # hanya provider lama: insightface dibuild dari sdist
pip install -r requirements-dev.txt

uvicorn app.main:app --reload --port 8001
```

> **Jangan menyalin `.venv` dari folder atau mesin lain.** Sebuah venv menyimpan path
> absolutnya di dalam shebang setiap skrip konsol dan di dalam `activate`. Kalau ikut
> tersalin, `uvicorn` diam-diam menjalankan interpreter proyek lama dan
> `source .venv/bin/activate` memasang direktori yang tidak ada ke PATH — `python` lalu
> jatuh ke Python bawaan sistem (3.9 di macOS) dan paketnya "hilang". `make install`
> mendeteksi venv asing dan membuatnya ulang; kalau ragu, `make clean && make install`.

> **Venv proyek lain yang sedang aktif juga dilewati.** Sebuah venv menaruh `python3.x`
> miliknya paling depan di PATH, jadi `make install` yang dijalankan sementara venv proyek
> lain aktif akan membangun `.venv` di sini dari interpreter proyek itu. Direktorinya
> dibuang dari PATH sebelum pencarian, dan `make` memberi catatan bahwa venv itu aktif —
> tapi `deactivate` dulu tetap yang paling bersih.
>
> Kalau `PY` disebutkan sendiri, kutip path-nya bila mengandung spasi:
> `make install PY="/Users/nama/Application Support/python3.12"`. Path yang tidak bisa
> dijalankan ditolak dengan pesan yang menyebutkan path-nya, bukan `Error 126`.

Sebagian build CPython — Homebrew 3.12.13 salah satunya — menulis `activate` dengan
prompt terbungkus dua kali, sehingga terminal menampilkan `((.venv) )`. `--prompt` tidak
bisa menghindarinya, dan membangun ulang venv tidak mengubah apa pun karena sumbernya ada
di template Python itu sendiri. `make install` merapikannya sendiri lewat target
`normalise-prompt`, yang tidak melakukan apa-apa pada venv yang templatenya sudah benar.

Model Face (YuNet + SFace, ±39 MB) **tidak diunduh oleh request**: sediakan sekali dengan
`scripts/provision_face_models.py --dir <dir>` lalu isi `FSA_FACE_MODEL_DIR` (dan keputusan lisensi
di `FSA_FACE_MODEL_LICENSE_ACK`) — lihat "Face engine". Dengan `FSA_WARM_UP_ON_STARTUP=true`
(default) model dimuat saat startup. Provider lama `buffalo_l` (InsightFace, ±325 MB di
`~/.insightface`) hanya bila `FSA_FACE_PROVIDER=insightface` dan `requirements-legacy-insightface.txt`.

Buka:

- `http://127.0.0.1:8001/demo` — playground: pilih 5 foto, ambil tantangan, rekam sambil
  dipandu, lihat hasilnya. Isi kolom **Kunci API** di bagian atas halaman dengan salah satu
  nilai `FSA_API_KEYS`; tanpa itu servis menolak permintaannya.
- `http://127.0.0.1:8001/docs` — Swagger UI. Tombol *Try it out* juga perlu header
  `X-API-Key`.

---

## Autentikasi

Setiap endpoint API kecuali dua probe kesiapan — `/health`, dan `/ocr/ready` di runtime OCR —
menuntut header `X-API-Key` berisi salah satu nilai dari `FSA_API_KEYS`. (Halaman `/`, `/demo`,
`/docs`, `/redoc`, dan `/openapi.json` dijawab aplikasinya tanpa kunci; di produksi nginx yang
menutupnya.)

```bash
curl -H "X-API-Key: $FACE_API_KEY" …
```

`FSA_API_KEYS` berformat `label:kunci`, dipisah koma — labelnya muncul di log agar sebuah
permintaan bisa ditelusuri tanpa kuncinya sendiri pernah tertulis:

```dotenv
FSA_API_KEYS=tenancy-app:K7f…,kiosk:9Qa…
```

**Kosong berarti tertutup, bukan terbuka.** Tanpa kunci terkonfigurasi servis menjawab
`503 api_keys_not_configured` untuk semua permintaan, kecuali `FSA_DEBUG=true` yang
memang jalur pengembangan lokal dan diperingatkan saat boot. Servis ini menjalankan
pengenalan wajah atas apa pun yang dikirim padanya: port terbuka bukan sekadar GPU
gratis, melainkan cara siapa pun mencocokkan foto orang.

`FSA_CORS_ORIGINS` bukan penggantinya. CORS adalah aturan yang diterapkan *browser*
pada permintaannya sendiri; curl, klien mobile, dan skrip mengabaikannya sepenuhnya.

**Kosong juga berarti kunci yang tidak terpakai.** Entri tanpa kunci — `label:`
tanpa apa pun sesudahnya, koma nyasar — dibuang, bukan diterima sebagai kata sandi
kosong. Kalau setelah dibuang tidak ada kunci yang tersisa, servis menjawab
`503 api_keys_not_configured` seperti halnya kalau `FSA_API_KEYS` memang kosong,
dan menyebutkan label entri yang rusak di log saat boot.

Setiap kunci juga dibatasi `FSA_RATE_LIMIT_PER_MINUTE` permintaan per menit, dihitung
**di dalam satu proses**. Dua worker berarti dua hitungan dan batas efektif dua kali
lipat; untuk batas yang benar-benar global, pakai `limit_req` nginx — lihat bagian
deployment.

Hitungannya per kunci **dan** per header `X-Tenant`, kalau pemanggil mengirimnya.
Satu pemasangan aplikasi multi-tenant adalah satu kunci, jadi tanpa itu perusahaan
pertama yang absen pukul 08:00 menghabiskan jatah semua perusahaan lain dan mereka
dijawab "layanan verifikasi wajah tidak tersedia". Header ini bukan kendali akses
dan tidak diperlakukan sebagai kendali akses: nilai yang tidak dikenal hanya
mendapat ember hitungannya sendiri di dalam batas kuncinya.

---

## Endpoint

### `POST /api/v1/face/verify`

`multipart/form-data`:

| Field | Tipe | Keterangan |
|---|---|---|
| `images` | file × 5 | Foto referensi satu orang. JPEG/PNG/WebP/BMP, maks 8 MB/file. |
| `video` | file | Video rekaman orang yang dicek. mp4/webm/mov/mkv/avi, maks 64 MB dan 60 detik. |
| `challenge_token` | string (opsional) | Token dari `/liveness/challenge`. Kalau diisi, video yang sama sekaligus dicek liveness-nya. |
| `match_threshold` | float (opsional) | Ambang kemiripan untuk permintaan ini saja, `-1`..`1`. Ambang per-frame ikut bergeser bersamanya. |
| `min_match_ratio` | float (opsional) | Porsi frame berwajah yang harus cocok, `0`..`1`. |
| `include_best_frame` | bool (opsional) | Kembalikan frame yang skornya diukur, sebagai JPEG base64 di `video.best_frame.image_base64`. |

`include_best_frame` ada untuk pemanggil yang menyimpan sebuah foto di samping
catatan kehadiran. Foto yang layak disimpan adalah frame yang **benar-benar
dinilai**, bukan potret yang dipilih sendiri oleh klien sebelum merekam — yang
tidak pernah dibandingkan dengan apa pun, lalu diarsipkan di sebelah sebuah
perbandingan. Frame itu dikecilkan lebih dulu (`FSA_BEST_FRAME_MAX_SIDE`) karena
ia ikut di dalam respons JSON.

Dua field terakhir ada karena satu pemasangan servis ini melayani beberapa workspace, dan
kamera gudang pada malam hari tidak menuntut angka yang sama dengan lobi kantor. Yang tahu
permintaan ini milik workspace mana adalah pemanggilnya, bukan servis ini — jadi angkanya
ikut di permintaan, bukan dikonfigurasi per tenant di sini. `thresholds` pada respons selalu
melaporkan angka yang benar-benar dipakai.

Hanya dua ambang penentu putusan itu yang bisa ditimpa. Ambang per-frame, jendela top-K, dan
pita `inconclusive` adalah properti *cara* skor dihitung; membiarkan pemanggil menggesernya
sama dengan membiarkannya menggeser arti skor yang ia terima.

```bash
curl -s -X POST http://127.0.0.1:8001/api/v1/face/verify \
  -H "X-API-Key: $FSA_KEY" \
  -F "images=@ref1.jpg" -F "images=@ref2.jpg" -F "images=@ref3.jpg" \
  -F "images=@ref4.jpg" -F "images=@ref5.jpg" \
  -F "video=@rekaman.webm" | jq
```

Respons (dipangkas):

```json
{
  "passed": true,
  "match": true,
  "decision": "match",
  "score": 0.6412,
  "score_percent": 64.12,
  "confidence": 0.9705,
  "thresholds": {
    "match_threshold": 0.35,
    "frame_match_threshold": 0.35,
    "min_match_ratio": 0.6,
    "inconclusive_band": 0.02
  },
  "reference": {
    "submitted": 5,
    "accepted": 5,
    "rejected": 0,
    "cohesion": 0.7218,
    "consistent": true,
    "images": [
      {
        "index": 0,
        "filename": "ref1.jpg",
        "face_detected": true,
        "detection_score": 0.892,
        "bbox": { "x": 214, "y": 96, "width": 180, "height": 232 },
        "similarity_to_group": 0.7411,
        "best_video_similarity": 0.6688,
        "mean_video_similarity": 0.5312,
        "skip_reason": null
      }
    ]
  },
  "video": {
    "duration_seconds": 5.03,
    "fps": 30.0,
    "total_frames": 151,
    "frames_sampled": 24,
    "frames_with_face": 22,
    "frames_matched": 20,
    "match_ratio": 0.9091,
    "best_frame": {
      "frame_index": 60,
      "timestamp_seconds": 2.0,
      "face_detected": true,
      "detection_score": 0.901,
      "bbox": { "x": 402, "y": 128, "width": 214, "height": 268 },
      "similarity": 0.6688,
      "matched": true,
      "best_reference_index": 0
    },
    "frames": ["… satu entri per frame yang di-sample …"]
  },
  "liveness": null,
  "warnings": [],
  "model": "yunet-2023mar+sface-2021dec",
  "processing_ms": 1874
}
```

Field penting:

- `passed` — **satu-satunya field yang perlu dijadikan gerbang**: wajah cocok DAN (kalau
  token dikirim) aksi liveness terpenuhi.
- `score` — cosine similarity (−1..1). Ini angka mentah yang sebaiknya kamu simpan/audit.
- `score_percent` — `score` dipetakan ke 0–100 untuk ditampilkan ke user. **Bukan** probabilitas.
- `confidence` — 0..1, seberapa yakin terhadap `decision` (jarak skor dari threshold).
- `warnings` — hal yang perlu ditindak: foto referensi tidak konsisten, wajah jarang terlihat,
  ada orang lain di frame, liveness gagal, dsb.

### `POST /api/v1/face/verify-image`

Lima foto referensi dan **satu foto** capture: kemiripan saja. Inilah endpoint Face yang dipakai
aplikasi Laravel (lihat [Integrasi dari Laravel](#integrasi-dari-laravel)).

**Endpoint ini tidak mengatakan apa pun tentang liveness.** Tidak ada blok `liveness` di
responsnya, dan itu penolakan yang disengaja, bukan fitur yang belum ada: pose diukur antar-frame
dan sebuah foto hanya punya satu. `passed` di sini berarti "wajah di foto ini cocok dengan himpunan
referensi" — bukan "orangnya ada di depan kamera". Siapa pun yang memanggilnya memiliki pertanyaan
kehadiran itu sendiri dan harus menjawabnya dengan cara lain.

`multipart/form-data`:

| Field | Tipe | Keterangan |
|---|---|---|
| `images` | file × 5 | Foto referensi satu orang. Tepat 5 (`FSA_MIN/MAX_REFERENCE_IMAGES`); JPEG/PNG/WebP/BMP (`FSA_ALLOWED_IMAGE_TYPES`), maks 8 MB/file dan 100 MP. |
| `image` | file | Foto capture orang yang dicek. Batas yang sama dengan foto referensi. |
| `match_threshold` | float (opsional) | Ambang kemiripan untuk permintaan ini saja, `-1`..`1`. Ambang per-referensi ikut bergeser bersamanya. Di bawah `FSA_MIN_MATCH_THRESHOLD` (bawaan SFace: `0.285`) permintaan **tidak ditolak**: ia dinilai pada lantai itu, dan `thresholds` melaporkan angka yang dipakai. |
| `include_capture` | bool (opsional, bawaan `false`) | Kembalikan capture yang skornya diukur, sebagai JPEG base64 di `capture.image_base64`, dikecilkan ke `FSA_BEST_FRAME_MAX_SIDE` (640). |

`min_match_ratio` **tidak ada** di sini: itu porsi *frame* yang harus cocok, dan sebuah foto hanya
satu frame. Padanannya adalah jumlah foto referensi yang harus setuju, `FSA_MIN_REFERENCE_MATCHES`
— properti cara skor dihitung, bukan sesuatu yang digeser pemanggil per permintaan. Field form yang
tidak dikenal diabaikan.

Aturan keputusan:

```
skor  = rata-rata dari 3 similarity referensi terbaik    (FSA_IMAGE_TOP_K_REFERENCES)
match = skor >= match_threshold  DAN  matched_references >= 3   (FSA_MIN_REFERENCE_MATCHES)
```

`inconclusive` bila skor berada dalam pita `inconclusive_band` di sekitar ambang, atau skor lolos
tetapi referensi yang setuju kurang dari tiga. Kalau capture memuat beberapa wajah, yang dinilai
adalah wajah yang **paling mirip referensi** (bukan yang terbesar), `capture.faces_found`
menyebut jumlahnya, dan `warnings` memuat peringatannya — pemanggil yang mengukur gestur di
perangkat pada wajah *terbesar* sebaiknya memperlakukan `faces_found > 1` sebagai bukan cocok.

```bash
curl -s -X POST http://127.0.0.1:8001/api/v1/face/verify-image \
  -H "X-API-Key: $FSA_KEY" -H "X-Tenant: acme" \
  -F "images=@ref1.jpg" -F "images=@ref2.jpg" -F "images=@ref3.jpg" \
  -F "images=@ref4.jpg" -F "images=@ref5.jpg" \
  -F "image=@capture.jpg" -F "include_capture=true" | jq
```

Respons (dipangkas):

```json
{
  "passed": true,
  "match": true,
  "decision": "match",
  "score": 0.6412,
  "score_percent": 64.12,
  "confidence": 0.9705,
  "thresholds": {
    "match_threshold": 0.35,
    "reference_match_threshold": 0.35,
    "min_reference_matches": 3,
    "top_k_references": 3,
    "inconclusive_band": 0.02
  },
  "reference": {
    "submitted": 5,
    "accepted": 5,
    "rejected": 0,
    "cohesion": 0.7218,
    "consistent": true,
    "images": [
      {
        "index": 0,
        "filename": "ref1.jpg",
        "face_detected": true,
        "detection_score": 0.9312,
        "bbox": { "x": 214, "y": 96, "width": 180, "height": 232 },
        "similarity_to_group": 0.7411,
        "best_video_similarity": null,
        "mean_video_similarity": null,
        "capture_similarity": 0.6688,
        "skip_reason": null
      }
    ]
  },
  "capture": {
    "face_detected": true,
    "faces_found": 1,
    "detection_score": 0.9471,
    "bbox": { "x": 402, "y": 128, "width": 214, "height": 268 },
    "face_pixels": 214,
    "similarity": 0.6688,
    "matched": true,
    "best_reference_index": 0,
    "matched_references": 5,
    "image_base64": "/9j/4AAQSkZJRgABAQ…"
  },
  "warnings": [],
  "model": "yunet-2023mar+sface-2021dec",
  "processing_ms": 141
}
```

Field penting:

- `passed` / `match` — keduanya `true` hanya bila `decision` adalah `match`. Tidak ada syarat
  liveness di dalamnya (lihat di atas).
- `score` — cosine similarity mentah (−1..1); simpan angka ini. **Skalanya milik model**: skor
  SFace dan skor `buffalo_l` tidak sebanding, jadi simpan `model` bersamanya.
- `score_percent` — `max(0, score) × 100`. Bukan probabilitas, dan **bukan** `(score + 1) / 2`:
  pemanggil yang menghitung persentasenya sendiri dengan rumus lain mendapat angka lain untuk skor
  yang sama.
- `confidence` — 0..1, seberapa jauh skor dari ambang (logistik); bukan ukuran kemiripan.
- `reference.images[].capture_similarity` — kemiripan capture dengan tiap foto referensi. Dua
  field `*_video_similarity` selalu `null` di endpoint ini.
- `reference.images[].skip_reason` — `no_face_detected` (foto itu tidak dipakai) atau
  `multiple_faces_largest_used`.
- `capture.face_pixels` — sisi terpendek kotak wajah; angka kecil adalah alasan orang yang benar
  mendapat skor buruk (berdiri terlalu jauh).
- `capture.matched_references` — berapa foto referensi yang lolos ambang sendiri-sendiri.

Error yang khas untuk endpoint ini (bentuk dan daftar lengkapnya di [Format error](#format-error)):

| Status | `code` | Arti bagi pemanggil |
|---|---|---|
| 422 | `reference_faces_unusable` | **Enrolment-nya** yang bermasalah: kurang dari 5 foto referensi memuat wajah yang terbaca. `details.images` menyebut foto mana. Orangnya tidak bisa memperbaiki ini dengan mengulang capture — perlu pendaftaran ulang. |
| 422 | `no_face_detected` | **Capture-nya** yang bermasalah: tidak ada wajah yang terbaca di foto yang baru diambil. Minta mendekat/lebih terang, lalu ulangi. |
| 422 | `invalid_upload` | Jumlah foto referensi bukan 5, berkas kosong, atau bukan gambar. |
| 415 | `unsupported_media_type` | Content-Type salah satu berkas di luar `FSA_ALLOWED_IMAGE_TYPES`. |
| 413 | `payload_too_large` | Salah satu berkas melewati batas ukuran atau piksel. |
| 503 | `engine_unavailable` | Engine tidak bisa dimuat; `details.reason` menyebut sebabnya (`model_license_unverified`, `model_dir_not_set`, `detector_file_missing`, …). |
| 503 | `busy` | Semua slot inference terpakai selama `FSA_INFERENCE_QUEUE_TIMEOUT_SECONDS`; ada header `Retry-After`. |

Untuk tiga kode upload (`invalid_upload`, `unsupported_media_type`, `payload_too_large`) servis
memakai **kode yang sama** entah yang bermasalah foto referensi atau capture; hanya `message`
(bahasa Inggris, mis. `Reference image #3 …` atau `Capture …`) yang membedakannya. Pemanggil yang
menerjemahkan kode-kode itu menjadi "ambil ulang foto Anda" akan salah setiap kali penyebabnya
foto enrolment.

### `POST /api/v1/liveness/challenge`

Body JSON opsional: `{"action_count": 2}`.

```json
{
  "challenge_id": "V1v8kQ2r9m1s7pQ0dA",
  "token": "eyJhY3QiOlsidHVybl9sZWZ0IiwibG9va191cCJdLCJj….q9C2m…",
  "actions": [
    { "action": "turn_left", "instruction": "Tolehkan kepala ke kiri Anda, tahan sebentar, lalu kembali menghadap kamera." },
    { "action": "look_up", "instruction": "…" }
  ],
  "issued_at": 1786432011,
  "expires_at": 1786432131,
  "ttl_seconds": 120
}
```

Tidak ada apa pun yang disimpan: daftar aksi, `challenge_id`, dan waktu kedaluwarsa
ditandatangani HMAC-SHA256 ke dalam `token`. Server cukup memverifikasi tanda tangannya
ketika token itu kembali.

Aksi yang tersedia bergantung pada provider. Engine bawaan (YuNet, 5 titik wajah):
`turn_left`, `turn_right`, `look_up`, `look_down`. Provider lama `insightface` (68 titik)
menambah `open_mouth` dan `blink`; dengan engine bawaan kedua aksi itu tidak bisa diukur, dan
pool (`FSA_CHALLENGE_ACTIONS`) yang memuatnya membuat engine menolak dimuat. Teks `instruction`
datang dari server, jadi klien cukup menampilkannya.

Satu tantangan **tidak pernah** memuat dua aksi yang menggerakkan poros yang sama —
`turn_left`/`turn_right` berbagi poros yaw, `look_up`/`look_down` berbagi pitch. Pose
istirahat yang dijadikan pembanding disimpulkan dari median seluruh klip, bukan
diterima sebagai masukan terpisah; klip yang berisi kedua ujung satu poros membuat
median itu jatuh di antara keduanya, sehingga setiap aksi diukur terhadap aksi lain
alih-alih terhadap titik diam orangnya. Keduanya lalu gagal mencapai ambang dan
rekamannya ditolak dengan menyebut aksi yang justru diperagakan dengan benar.

Karena itu `action_count` dibatasi pada **jumlah poros** dalam pool, bukan jumlah
aksinya: pool bawaan berisi empat aksi pada dua poros (yaw dan pitch), sehingga permintaan tiga
aksi dijawab dua. (Provider lama: lima aksi pada tiga poros.)

### `POST /api/v1/liveness/verify`

`multipart/form-data` dengan `token` (dari endpoint di atas) dan `video`.

```bash
curl -s -X POST http://127.0.0.1:8001/api/v1/liveness/verify \
  -H "X-API-Key: $FSA_KEY" \
  -F "token=$TOKEN" -F "video=@rekaman.webm" | jq
```

```json
{
  "live": true,
  "challenge_id": "V1v8kQ2r9m1s7pQ0dA",
  "actions": [
    {
      "action": "turn_left",
      "instruction": "Tolehkan kepala ke kiri Anda, …",
      "performed": true,
      "detected_at_seconds": 1.83,
      "frame_index": 55,
      "measured": 0.4123,
      "baseline": 0.0187,
      "reason": null
    },
    {
      "action": "look_up",
      "instruction": "…",
      "performed": true,
      "detected_at_seconds": 4.4,
      "frame_index": 132,
      "measured": 0.3105,
      "baseline": 0.0221,
      "reason": null
    }
  ],
  "frames_sampled": 60,
  "frames_with_face": 58,
  "movement_score": 0.2841,
  "warnings": [],
  "processing_ms": 3120
}
```

Cara pengukurannya — semua **relatif terhadap pose netral orang itu sendiri** (median
sepanjang klip), bukan sudut absolut, karena bentuk wajah dan posisi kamera terlalu bervariasi:

| Aksi | Yang diukur |
|---|---|
| `turn_left` / `turn_right` | Pergeseran horizontal ujung hidung terhadap garis mata, dibagi jarak antar mata |
| `look_up` / `look_down` | Pergeseran vertikal ujung hidung terhadap garis mata |
| `open_mouth` *(hanya provider `insightface`)* | Bukaan bibir dalam dibagi lebar mulut (MAR) |
| `blink` *(hanya provider `insightface`)* | Eye aspect ratio (EAR) turun ke `0.7×` baseline |

`reason` saat gagal: `not_detected` (aksi tidak terlihat), `not_enough_frames` (wajah terlalu
jarang terdeteksi), `landmarks_unavailable` (aksi mata/mulut diminta tetapi 68 titik tidak ada:
engine bawaan, atau provider lama dengan `FSA_ENABLE_LANDMARKS=false`).

`movement_score` mendekati 0 berarti wajah nyaris tidak bergerak sepanjang klip — persis
seperti foto yang diangkat ke depan kamera.

**Urutan diperiksa.** Pencarian aksi ke-2 dimulai dari frame setelah aksi ke-1 ditemukan,
jadi merekam aksi yang benar dengan urutan terbalik tetap gagal.

**Liveness diukur pada wajah yang dicocokkan.** Kalau `/face/verify` dipakai dengan token,
metrik pose diambil dari wajah yang paling mirip foto referensi — bukan wajah terbesar —
sehingga orang lain di frame tidak bisa "mengerjakan" tantangan untuk orang yang diverifikasi.

### `GET /api/v1/health`

Endpoint tanpa kunci (bersama `/ocr/ready` di runtime OCR). Probe kesiapan dipanggil oleh load balancer dan
orkestrator yang tidak membawa kredensial, dan yang diungkapnya — hidup, dan apakah
modelnya selesai dimuat — sudah diketahui pemanggilnya dari kenyataan bahwa servisnya
menjawab sama sekali.

```bash
curl -s http://127.0.0.1:8001/api/v1/health | jq
```

```json
{ "status": "ok", "version": "0.1.0", "model": "yunet-2023mar+sface-2021dec", "model_loaded": true }
```

`model_loaded: false` berarti worker masih memuat model atau gagal memuatnya — bedanya ada
di log, dan `scripts/check_deploy_env.py` menyebut sebab-sebab konfigurasinya tanpa menjalankan
servis. Tiga hal yang mudah disalahpahami:

- **Statusnya 200 selama prosesnya hidup**, juga ketika engine tidak akan pernah bisa dimuat
  (model belum diprovision, lisensi belum diputuskan). Probe yang hanya melihat kode status
  tidak membedakannya; lihat `model_loaded`.
- **`model_loaded` berlaku per worker.** Dengan dua worker, dua permintaan berurutan bisa
  menjawab berbeda sampai keduanya selesai memuat.
- **`model` menyebut engine yang dikonfigurasi**, bukan yang termuat: `yunet-2023mar+sface-2021dec`
  untuk engine bawaan, nama pack (`buffalo_l`) untuk provider lama. Runtime Speech dan OCR juga
  menjawab `/health` dengan kontrak yang sama (`model_loaded: false`, mereka tidak memuat model
  Face); itu bukan tanda kesiapan STT/TTS atau OCR — untuk OCR pakai `/ocr/ready`.

### Format error

Semua error domain memakai bentuk yang sama:

```json
{ "error": { "code": "no_face_detected", "message": "…", "details": {} } }
```

| Status | `code` | Penyebab |
|---|---|---|
| 401 | `unauthorized` | `X-API-Key` tidak ada atau tidak dikenal |
| 429 | `rate_limited` | Kunci ini melewati `FSA_RATE_LIMIT_PER_MINUTE` |
| 503 | `api_keys_not_configured` | `FSA_API_KEYS` kosong — atau tidak ada entri yang berisi kunci — dan `FSA_DEBUG` mati |
| 400 | `invalid_challenge` | Token liveness rusak / tanda tangan tidak cocok |
| 400 | `challenge_expired` | Token liveness kedaluwarsa |
| 422 | `invalid_upload` | Jumlah foto salah, file kosong, bukan gambar |
| 422 | `reference_faces_unusable` | Foto **referensi** yang berwajah kurang dari minimum — enrolment-nya yang perlu diperbaiki, bukan capture. `details` memuat `accepted`, `required`, dan laporan per foto |
| 422 | `no_face_detected` | Tidak ada wajah yang terbaca pada **capture** (`/face/verify-image`) atau klip — orangnya bisa mengulang |
| 422 | `video_decode_failed` | Video tidak bisa dibuka / terlalu panjang (diperiksa juga setelah decode, karena WebM dari MediaRecorder sering tidak mencantumkan durasi) |
| 413 | `payload_too_large` | Foto atau video melewati batas ukuran; untuk foto juga batas piksel (`FSA_IMAGE_MAX_PIXELS`, dihitung dari header sebelum gambar didecode — `details` memuat `width`, `height`, `max_pixels`) |
| 415 | `unsupported_media_type` | Content-type tidak diizinkan |
| 503 | `engine_unavailable` | Engine tidak bisa dimuat. `details.reason`: `model_license_unverified`, `challenge_actions_need_landmarks`, `model_dir_not_set`, `model_dir_missing`, `detector_file_missing`, `recognizer_hash_mismatch`, … — `scripts/check_deploy_env.py` menyebut semuanya sekaligus sebelum servis dijalankan |
| 499 | `client_disconnected` | Klien memutus koneksi; tidak ada yang membaca jawabannya |
| 503 | `busy` | Tidak ada slot inference yang kosong dalam `FSA_INFERENCE_QUEUE_TIMEOUT_SECONDS`; header `Retry-After` dan `details.retry_after_seconds` menyebut kapan mencoba lagi. Ini bukan `429`: yang penuh service-nya, bukan pemanggil yang terlalu sering meminta |

---

## Konfigurasi

Semua env var berprefix `FSA_`, daftar lengkap ada di `.env.example`. Yang paling sering diubah:

| Var | Default | Fungsi |
|---|---|---|
| `FSA_API_KEYS` | — | **Wajib di produksi.** Kosong berarti servis menolak semua permintaan dengan 503 |
| `FSA_RATE_LIMIT_PER_MINUTE` | `60` | Permintaan per kunci per menit, dihitung per proses; `0` mematikannya |
| `FSA_FACE_PROVIDER` | `opencv_sface` | `opencv_sface` (YuNet + SFace) atau `insightface` (lama). Tanpa fallback otomatis |
| `FSA_FACE_MODEL_DIR` / `FSA_FACE_MODEL_LICENSE_ACK` | kosong | Direktori model (dipin SHA-256) dan gerbang lisensi: kosong = 503 `model_license_unverified` |
| `FSA_MATCH_THRESHOLD` | provider: `0.35` (SFace) / `0.38` (lama) | Ambang keputusan match; bawaan SFace hasil kalibrasi LFW, nilai eksplisit mengalahkannya |
| `FSA_MIN_MATCH_THRESHOLD` | provider: `0.285` / kosong | Batas bawah ambang yang boleh diminta per-request |
| `FSA_MIN_MATCH_RATIO` | `0.6` | Porsi frame yang harus cocok |
| `FSA_MAX_SAMPLED_FRAMES` | `24` | Frame yang dianalisis — naikkan untuk akurasi, turunkan untuk kecepatan |
| `FSA_BEST_FRAME_MAX_SIDE` | `640` | Sisi terpanjang frame yang dikembalikan lewat `include_best_frame` |
| `FSA_FACE_ENGINE_THREADS` | `0` | Thread OpenCV untuk Face (`0` = bawaan pustaka; isi `1` di 1 vCPU) |
| `FSA_MODEL_PACK`, `FSA_CTX_ID` | `buffalo_l`, `-1` | **Hanya provider `insightface`** |
| `FSA_MAX_CONCURRENT_INFERENCES` | `2` | Batas request berat yang jalan bersamaan |
| `FSA_INFERENCE_QUEUE_TIMEOUT_SECONDS` | `20` | Lama maksimum menunggu slot di atas; lewat itu `503 busy`. Jaga di bawah timeout pemanggil (Laravel 45 detik). `0` = tanpa batas |
| `FSA_IMAGE_MAX_PIXELS` | `100000000` | Foto yang header-nya menyatakan lebih dari ini ditolak `413` sebelum didecode. `0` mematikan |
| `FSA_CHALLENGE_SECRET` | — | **Wajib diisi di produksi**, sama di semua worker |
| `FSA_CHALLENGE_TTL_SECONDS` | `120` | Umur token; makin pendek makin sempit peluang replay |
| `FSA_CHALLENGE_ACTIONS` | 4 gerakan kepala (SFace) / 5 aksi (lama) | Kolam aksi yang diundi |
| `FSA_LIVENESS_MAX_SAMPLED_FRAMES` | `60` | Frame untuk liveness; `blink` butuh angka tinggi |
| `FSA_LIVENESS_YAW_DELTA` | `0.30` | Seberapa jauh kepala harus menoleh |

### Menyetel threshold

Bawaan SFace (`0.35`, band `0.02`, lantai `0.285`) hasil kalibrasi LFW — lihat "Face engine" untuk
cara dan batasnya; `0.38` milik skala `buffalo_l`. Ambang yang benar bergantung
pada populasi dan kualitas kamera kamu. Cara menyetelnya: kumpulkan pasangan yang kamu tahu
jawabannya, panggil endpoint, catat `score`, lalu pilih ambang sesuai toleransi
false-accept vs false-reject. Endpoint ini mengembalikan skor mentah justru supaya kalibrasi
seperti ini bisa dilakukan tanpa mengubah kode.

Panduan kasar `score` **pada skala `buffalo_l`**: `> 0.6` sangat mirip · `0.4–0.6` mirip ·
`0.3–0.4` abu-abu · `< 0.3` beda orang. Untuk SFace jangan memakai panduan ini: pada LFW rerata
skor pasangan asli 0,659 dan tingkat terima 0,37 — lihat tabel kalibrasi di "Face engine", lalu
ukur pada tangkapan Anda sendiri.

Untuk liveness, kalau banyak orang gagal padahal menoleh dengan benar, turunkan
`FSA_LIVENESS_YAW_DELTA` ke `0.22`; kalau video foto-diangkat malah lolos, naikkan.

---

## Integrasi dari Laravel

Sudah terpasang di `../tenancy-app`, dan kodenya ada di satu tempat:
`App\Support\Hrms\Attendance\FaceApiClient`. Bagian ini menggambarkan apa yang **benar-benar
dilakukan** pemanggil itu (dibaca dari kodenya pada 2026-11-25; repositori ini tidak mengubahnya).

**Yang dipanggil hanya dua endpoint:** `POST /face/verify-image` dan `GET /health`. Alurnya:

1. **Tantangan milik Laravel, gestur diukur di perangkat.** Laravel menerbitkan tantangannya
   sendiri (`CaptureChallenge`, ditandatangani dengan kuncinya sendiri) dan aplikasi di ponsel
   mengukur gesturnya (ML Kit), lalu mengirim **satu foto** beserta pernyataan bahwa gestur
   dilakukan. Servis ini tidak terlibat di langkah ini.
2. **Sekali pakainya tantangan.** `challenge_id` — dibaca dari token yang ditandatangani, bukan
   dari field kiriman klien — adalah kolom unik pada `attendance_face_verifications`, dan
   barisnya ditulis **sebelum** servis dipanggil. Itulah yang membuat dua permintaan berbalapan
   pada satu token tidak bisa lolos berdua.
3. **Satu panggilan ke `/face/verify-image`**: lima foto referensi dari disk tenant + foto capture,
   `include_capture=true`, dan `match_threshold` hanya bila `FACE_API_MATCH_THRESHOLD` diisi (satu
   nilai per pemasangan). Header `X-API-Key` dan `X-Tenant` (id tenant). Timeout **45 detik**,
   connect 10 detik — di atas `FSA_INFERENCE_QUEUE_TIMEOUT_SECONDS` (20), sehingga `503 busy`
   sampai selagi pemanggil masih mendengarkan.
4. **Putusan akhir milik Laravel.** Ia membaca `decision`, `score`, `confidence`, `warnings`,
   `model`, `processing_ms`, `capture.image_base64`, `capture.faces_found`,
   `capture.matched_references`, dan `reference.cohesion` — dan menghitung `passed`-nya sendiri:
   cocok **dan** gestur lengkap **dan** hanya satu wajah di foto. `passed` milik servis tidak dipakai.

```php
// Garis besar App\Support\Hrms\Attendance\FaceApiClient::verifyImage()
$request = Http::acceptJson()
    ->timeout(45)->connectTimeout(10)
    ->withHeader('X-API-Key', config('services.face_api.key'))
    ->withHeader('X-Tenant', tenant('id'))
    ->asMultipart();

foreach ($referencePaths as $path) {            // lima, di-stream dari disk tenant
    $request = $request->attach('images', $disk->readStream($path), basename($path));
}

$result = $request
    ->attach('image', $disk->readStream($capturePath), basename($capturePath))
    ->post("{$base}/api/v1/face/verify-image", array_filter([
        'match_threshold' => config('services.face_api.match_threshold'),   // null = bawaan servis
        'include_capture' => 'true',
    ]))
    ->json();

// $result['decision'] === 'match' saja belum cukup bagi pemanggil: ia masih menuntut gestur
// lengkap dan satu wajah, dan skor di bawah garis auto-accept-nya masuk antrean review.
```

Cara pemanggil memetakan error: `reference_faces_unusable` → 409 "hubungi HR untuk pendaftaran
ulang"; `no_face_detected` → "dekatkan wajah, coba lagi"; `invalid_upload` /
`unsupported_media_type` / `payload_too_large` → "ambil ulang foto"; 401/403/429 dan semua 5xx →
"layanan verifikasi wajah tidak tersedia". Header `Retry-After` pada `503 busy` tidak dibaca.

Akibat yang perlu diketahui di sisi sini:

- **`/face/verify`, `/liveness/challenge`, dan `/liveness/verify` tidak punya pemanggil** di
  tenancy-app. Ketiganya tetap tersedia dan teruji, untuk pemanggil lain atau bila alurnya kelak
  kembali ke video.
- **Kehadiran orangnya tidak dibuktikan oleh servis ini** pada alur itu. `/face/verify-image`
  hanya menjawab kemiripan; gesturnya diukur di perangkat dan tiba di Laravel sebagai klaim yang
  — menurut komentar di kode pemanggil sendiri — tidak bisa diverifikasi server. Batas liveness
  servis ini (5 titik wajah, tidak terkalibrasi) tidak berpengaruh pada alur tersebut.

Tiga hal tetap milik pemanggil dan tidak bisa diambil alih servis yang stateless:

1. **Foto referensi.** Servis ini tidak menyimpan siapa pun; fotonya ada di disk tenant.
2. **Sekali pakainya tantangan** (butir 2 di atas). Berlaku juga bagi pemanggil yang memakai
   `/liveness/challenge` milik servis ini: klaim `challenge_id` dari payload token, pada indeks
   unik, sebelum permintaan dikirim.
3. **Apa yang dilakukan pada `inconclusive`.** Antrekan ke manusia; jangan tolak otomatis.

Pemanggil lain yang ingin alur video + liveness sisi server:

```php
// 1. Ambil tantangan, tampilkan `actions[].instruction` ke pengguna.
$challenge = Http::withHeader('X-API-Key', $key)
    ->post("{$base}/api/v1/liveness/challenge", ['action_count' => 2])->throw()->json();

// 2. Klaim challenge_id-nya lebih dulu — indeks unik, bukan pengecekan.
// 3. Kirim rekamannya bersama token:
$result = Http::withHeader('X-API-Key', $key)->timeout(190)->asMultipart()
    ->attach('images', fopen($ref, 'r'), basename($ref))   // × 5
    ->attach('video', fopen($videoPath, 'r'), 'recording.mp4')
    ->post("{$base}/api/v1/face/verify", ['challenge_token' => $challenge['token']])
    ->throw()->json();

if ($result['passed']) { /* wajah cocok DAN aksi liveness terpenuhi */ }
```

Timeout pemanggil untuk jalur video harus di atas `proxy_read_timeout` nginx Face (180 detik).

---

## Face engine: YuNet + SFace (OpenCV), pengganti `buffalo_l`

Mesin Face bawaan sekarang **OpenCV YuNet (deteksi + 5 titik wajah) + SFace (embedding 128-d)**,
dijalankan lewat `cv2.FaceDetectorYN` / `cv2.FaceRecognizerSF` dari dua berkas ONNX lokal.
InsightFace `buffalo_l` tetap ada **hanya** sebagai provider lama (`FSA_FACE_PROVIDER=insightface`,
`pip install -r requirements-legacy-insightface.txt`); tidak ada fallback otomatis dari yang satu
ke yang lain, dan embedding keduanya **tidak boleh dibandingkan** (dimensi dan skala skor berbeda).

Kontrak API tidak berubah: OpenAPI role `face`, `speech`, dan `ocr` identik byte-per-byte dengan
commit sebelum perubahan. Yang berubah hanya isi field `model` pada respons
(`yunet-2023mar+sface-2021dec`), angka bawaan keputusan, dan pool aksi liveness.

### Status lisensi komersial: **TIDAK TERVERIFIKASI** (`FACE_COMMERCIAL_LICENSE_VERIFIED` = FAIL)

| Berkas | Sumber | Lisensi yang tertulis | Yang tidak dapat dipastikan |
|---|---|---|---|
| `face_detection_yunet_2023mar.onnx` | OpenCV Zoo, revisi `48b10fa5…` | kode BSD-3-Clause, direktori zoo MIT | dilatih pada WIDER FACE, yang halaman datasetnya menyatakan CC BY-NC-ND |
| `face_recognition_sface_2021dec.onnx` | OpenCV Zoo, revisi `48b10fa5…` | direktori zoo Apache-2.0 | repositori asal (`zhongyy/SFace`) **tidak punya berkas lisensi**; makalahnya melatih pada CASIA-WebFace, VGGFace2, dan MS-Celeb-1M; **tidak ada sumber yang menyebut dataset mana yang menghasilkan berkas ini** (pertanyaan terbuka di `opencv/opencv_zoo#313` dan `#318`, belum dijawab) |

Lisensi kode bukan lisensi bobot. Karena itu pasangan ini **tidak dimuat** sampai operator mengisi
`FSA_FACE_MODEL_LICENSE_ACK` dengan kalimat tetap dari `app/services/face_models.py`
(`LICENSE_ACK`). Kosong → `503 engine_unavailable`, `details.reason = model_license_unverified`.
Mengisinya **mencatat keputusan menerima risiko; itu bukan lisensi.** Jangan diisi di deployment
komersial sebelum ada pernyataan dari pemilik bobot atau tinjauan hukum. Blocker persisnya:
*tidak ada pernyataan primer yang menutup hak pakai komersial untuk berkas model persis ini.*
`buffalo_l` punya blocker yang sama (bobot non-komersial), jadi penggantian ini memindahkan
masalah dari "dilarang dengan jelas" ke "tidak dapat dipastikan", bukan menghapusnya.

### Menyediakan model (sekali, dengan jaringan) dan menjalankan (tanpa jaringan)

```bash
.venv/bin/python scripts/provision_face_models.py --dir /opt/face-api/models/face --check-load
# .env
FSA_FACE_PROVIDER=opencv_sface
FSA_FACE_MODEL_DIR=/opt/face-api/models/face
FSA_FACE_MODEL_LICENSE_ACK=<kalimat tetap; lihat peringatan di atas>
FSA_FACE_ENGINE_THREADS=1      # server 1 vCPU
```

Skrip itu satu-satunya kode yang menjangkau jaringan: ia mengunduh dari revisi OpenCV Zoo yang
dipin (commit, bukan cabang), memeriksa SHA-256 dan ukuran, menulis atomik, lalu mencatat
`model_manifest.json`. Saat berjalan, kedua berkas dicocokkan lagi dengan pin **sebelum** OpenCV
membukanya; direktori kosong, terpotong, atau tertukar → 503 dengan alasan
(`detector_file_missing`, `recognizer_hash_mismatch`, …). Request tidak pernah mengunduh apa pun.

| Berkas | SHA-256 | Ukuran |
|---|---|---|
| `face_detection_yunet_2023mar.onnx` | `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4` | 232.589 B |
| `face_recognition_sface_2021dec.onnx` | `0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79` | 38.696.353 B |

Bukti offline (`scripts/verify_face_offline.py`, macOS `sandbox-exec` yang menolak semua koneksi
keluar selain localhost, dengan audit hook): kontrol negatif terbukti (tanpa sandbox 5/5 tujuan
terjangkau, dengan sandbox 5/5 diblokir); 8 skenario lulus di dalam sandbox (model termuat dari
berkas lokal, pemilik cocok, orang lain tidak, klip diverifikasi, challenge terbit, dan tiga cara
"tidak punya model" ditolak dengan alasan); **0 percobaan jaringan eksternal tercatat**. Kode native
(OpenCV DNN) ditolak sandbox tetapi tidak tercatat oleh hook Python. Linux (`unshare -rn`) belum dijalankan.

### Kalibrasi pada LFW — dan apa yang tidak dibuktikannya

`scripts/evaluate_face_lfw.py`; aturan dibekukan di docstring sebelum jalan pertama (hash skrip
yang menjalankannya tercatat di hasilnya: `e7b3a95e…`), dan **jalan pertama adalah yang resmi**.
Batas atas 95% di bawah (Clopper-Pearson) dihitung dengan `scipy`, yang **tidak** ada di
`requirements.txt`: ia ikut terpasang hanya lewat rantai dependensi provider lama. Tanpa `scipy`
skrip tidak gagal — ia diam-diam memakai pendekatan normal dan angkanya sedikit berbeda — jadi
untuk mengulang angka yang dipublikasikan, pasang `scipy` lebih dulu. Skripnya sendiri tidak diubah.
Data: LFW (13.233 foto, 5.749 orang; arsip dicocokkan dengan checksum yang dipin scikit-learn),
tidak ada data produksi.

| Ukuran | Hasil |
|---|---|
| Wajah ditemukan | 13.232 dari 13.233 foto |
| Protokol pair resmi (10 fold) | akurasi **99,33% ± 0,14%**, EER 0,82% pada 0,300 |
| FAR per foto, semua pasangan lintas-identitas (87,3 juta) | 0,108% @0,363 · 0,058% @0,38 · 0,0276% @0,40 · 0,0044% @0,45 |
| Tingkat sistem (5 referensi, mean top-3, ≥3 referensi setuju, band simetris) | aturan pilih pada split `dev` (145 identitas): level terima A = 0,37, band 0,02 (minimum), `match_threshold` 0,35, lantai 0,285 |
| **Held-out `test` (166 identitas, 249.000 percobaan impostor)** | **false accept 0,0317%** (79; batas atas 95% 0,038%), genuine diterima 99,41%, `inconclusive` 0,45%, ditolak 0,14% |
| Lantai 0,285 pada `test` | false accept 0,47% (target ≤1%) |
| Angka lama (0,38 / 0,03) pada SFace, `test` | false accept 0,0072%, genuine diterima 99,00% — **lebih ketat**; operator boleh memilihnya lewat env |

Degradasi pada fold 0 (600 pair, satu referensi): blur, JPEG kualitas 15, dan penggelapan menurunkan
rerata skor genuine dari 0,659 ke 0,60–0,64 dengan 97–98% genuine tetap di atas level terima dan
**0 dari 300 impostor** di atas level terima pada semua kondisi. Gambar yang diperkecil ke 0,4×
hanya terdeteksi wajahnya pada 31,3% — itu batas deteksi (`FSA_MIN_FACE_PIXELS`), berakhir
`no_face_detected`, tidak pernah lolos diam-diam.

Perbandingan dengan `buffalo_l` pada 600 pair yang sama (fold 0): `buffalo_l` **lebih akurat**
(d′ 8,25 vs 5,61; akurasi terbaik 99,83% vs 99,50%). SFace dipilih karena lebih kecil dan lisensinya
lebih terang untuk diperiksa, bukan karena lebih akurat. LFW bisa tumpang-tindih dengan data latih
`buffalo_l`; 600 pair hanya angka kasar.

**Batas yang jujur.** LFW adalah foto pers tokoh publik, bukan karyawan: usia, kamera, pencahayaan,
dan komposisi demografi berbeda, dan sisi genuine-nya optimistis (foto referensi dan probe dari
sumber yang mirip). Tidak ada data video, jadi **aturan klip** (`min_match_ratio`, top-K frame,
`frame_match_threshold` pada klip) dan semua ukuran liveness **tidak dikalibrasi**. Interval
kepercayaan menganggap percobaan independen padahal berbagi himpunan referensi, jadi optimistis.
Ini kalibrasi pengembangan (`FACE_THRESHOLD_CALIBRATED` = NOT_VERIFIED untuk produksi): ulangi pada
tangkapan deployment sendiri sebelum dipercaya. Lantai `FSA_MIN_MATCH_THRESHOLD` menjaga agar
`match_threshold` per-request tidak bisa lebih longgar dari 0,285; respons melaporkan ambang yang
dipakai.

### Liveness: apa yang berubah (penurunan kekuatan, dicatat)

YuNet hanya memberi **5 titik**, bukan 68. Aksi yang dihitung dari titik mata dan mulut
(`blink`, `open_mouth`) tidak dapat diukur — `landmarks_unavailable` — jadi provider ini menolak
pool yang memuatnya saat boot (bukan memendekkannya diam-diam) dan pool bawaan menjadi
`turn_left, turn_right, look_up, look_down`. Ruang tantangan menyusut dari tiga sumbu ke dua
(pasangan aksi berbeda sumbu: 16 → 8). Gerakan kepala dari 5 titik diuji: terdeteksi berurutan;
klip wajah diam (foto diangkat) ditolak dengan peringatan "seperti foto"; titik 0 selalu mata kiri
gambar, cermin membalik tanda yaw dan menjaga pitch (foto nyata). **Tidak ada rekaman gerakan
kepala nyata di repositori**, jadi akurasi liveness dan anti-spoofing (`FACE_ANTI_SPOOFING_VERIFIED`)
**tidak terverifikasi**. YuNet bukan detektor liveness. Aturan lama tetap: `/face/verify-image`
tidak melaporkan liveness; bukan pertahanan terhadap deepfake real-time.

### Embedding, migrasi, dan serah terima ke aplikasi pemanggil

Service ini **tidak menyimpan embedding** (stateless): aplikasi pemanggil menyimpan foto referensi
dan mengirimnya lagi tiap request; embedding dihitung ulang dengan mesin yang sedang aktif. Maka
tidak ada data embedding lama yang bisa dibandingkan keliru di sisi service, dan tidak ada migrasi
data yang destruktif.

Daftar di bawah adalah **pekerjaan di repositori Laravel (`tenancy-app`), yang tidak diubah oleh
repositori ini**. Statusnya diperiksa terhadap kode tenancy-app pada 2026-11-25, baca-saja.

| # | Yang perlu ditinjau pemanggil | Keadaan di tenancy-app |
|---|---|---|
| 1 | Kolom `model` per verifikasi berganti nilai; skor lama dan baru tidak sebanding | `model` tersimpan otomatis. **Tidak ada** yang memisahkan baris dua engine (lihat butir 8) |
| 2 | Foto referensi yang tidak terbaca YuNet menjawab `reference_faces_unusable`: karyawan itu perlu foto ulang; tidak ada re-enrollment massal | Ditangani: dipetakan ke 409 `face_references_unusable` |
| 3 | `match_threshold` yang disetel untuk skala `buffalo_l` (mis. 0,38) tetap dihormati (lebih ketat dari 0,35) tetapi harus ditinjau; di bawah 0,285 dinaikkan ke lantai | Satu nilai per pemasangan (`FACE_API_MATCH_THRESHOLD`), bukan per workspace; kosong = bawaan servis |
| 4 | Challenge servis tak lagi memuat `open_mouth`/`blink` | Tidak berlaku: pemanggil memakai tantangannya sendiri dan tidak memanggil `/liveness/*` |
| 5 | Jangan menjalankan dua versi mesin pada satu deployment sambil membandingkan skor lintas-mesin | Tidak ada yang perlu dikerjakan |

**Tiga hal yang masih terbuka di sisi pemanggil** — ditemukan saat pemeriksaan itu, belum
dikerjakan, dan harus diputuskan **sebelum atau bersamaan** dengan perpindahan engine:

6. **Garis auto-accept Laravel berada pada skala skor `buffalo_l`.**
   `hrms.face.auto_accept_score_percent` (bawaan 80) menentukan kecocokan mana yang langsung
   mencatat absensi dan mana yang masuk antrean review manusia (`202 face_pending_review`). Persen
   itu dihitung Laravel sendiri dengan `(score + 1) / 2 × 100` — **bukan** `score_percent` milik
   servis (`max(0, score) × 100`), walau komentar di kodenya mengatakan sama — jadi 80% berarti
   cosine **0,60**. Garis itu dipasang ketika skor berasal dari `buffalo_l`. Pada SFace rerata
   skor pasangan asli di LFW adalah 0,659, turun ke 0,60–0,64 pada blur atau gelap: sebagian
   kecocokan yang benar — berapa banyak belum diukur — akan jatuh di bawah garis dan menunggu
   peninjau. Menurunkan garisnya
   mengubah kompromi keamanan yang sudah disepakati. Angkanya perlu **dikalibrasi ulang pada
   tangkapan nyata deployment**; dokumen ini sengaja tidak menyarankan angka.
7. **Enrolment menerima tipe gambar yang ditolak servis, dan penolakannya disalahkan ke capture.**
   Form enrolment (`FaceReferenceForm`, `->image()`) menerima tipe gambar apa pun; servis hanya
   menerima `FSA_ALLOWED_IMAGE_TYPES` (JPEG, PNG, WebP, BMP). Foto referensi GIF/AVIF/TIFF
   membuat **setiap** absensi orang itu dijawab `415 unsupported_media_type` — kode yang sama
   untuk foto referensi maupun capture — dan pemanggil menerjemahkannya menjadi "Foto tidak dapat
   dibaca. Coba ambil ulang." Karyawan disuruh mengulang foto yang bukan penyebabnya: persis
   keadaan yang hendak diakhiri `reference_faces_unusable`. Perbaikannya di pemanggil: batasi tipe
   saat enrolment, dan jangan memetakan 415/413/`invalid_upload` ke "ambil ulang" tanpa melihat
   apakah `message` menyebut `Reference image`.
8. **Nilai tersimpan yang mengandaikan satu model.** `user_face_references.cohesion` disalin dari
   servis sekali (saat masih kosong) dan hanya dikosongkan bila fotonya diganti, jadi setelah
   perpindahan tabel admin menampilkan cohesion `buffalo_l` di samping skor SFace. Antrean review
   memuat baris dari kedua engine tanpa pemisah, padahal `score` keduanya tidak sebanding. Yang
   perlu: kosongkan `cohesion` saat engine berganti, dan tampilkan/saring `model` di antrean.

### Sumber daya (macOS, host tenang; bukan Linux 1 vCPU/1 GB)

`scripts/profile_face.py`, satu engine per proses, seluruh pohon proses, 1 slot, `FSA_FACE_ENGINE_THREADS=1`:

| | YuNet + SFace | `buffalo_l` |
|---|---|---|
| Memori idle sesudah warm-up | **157 MiB** | 648 MiB |
| Puncak seluruh profil | **180 MiB** | 681 MiB |
| Pertumbuhan, 60 request berurutan | +0,3 MiB | +0,9 MiB |
| `verify-image` (5 referensi + 1 capture) | p50 139 ms, p95 203 ms, 0,145 CPU-detik | tidak sebanding\* |
| `verify` klip 36 frame | p50 0,67 dtk, 0,65 CPU-detik | tidak sebanding\* |
| Burst 12 request, 1 slot, antrean 0,5 dtk | 4×200 + 8×`503 busy`, semua dengan `Retry-After` | 1×200 + 11×503, semua dengan `Retry-After` |

\* Profil `buffalo_l` bertabrakan dengan lonjakan beban host dari proses lain (load 1,6 → 18), jadi
latensi dan CPU-detiknya tidak dipakai sebagai pembanding; hanya memori yang stabil. `buffalo_l`
tidak punya setelan thread, jadi diukur dengan bawaan pustaka. Target ≤512 MiB untuk pohon proses
Face: **tercapai pada macOS (180 MiB)**; `FACE_LOW_RESOURCE_VERIFIED` tetap NOT_VERIFIED karena
Linux 1 vCPU/1 GB tidak dijalankan.

### Rencana deprecasi `buffalo_l`

1. (perubahan ini) default pindah ke `opencv_sface`; provider lama hanya lewat
   `requirements-legacy-insightface.txt` dan `FSA_FACE_PROVIDER=insightface` eksplisit.
2. Jalankan paralel di staging dengan tangkapan nyata deployment dan kalibrasi ulang ambang.
3. Setelah itu, dengan otorisasi (berkas `face_engine.py` terlindungi), hapus `InsightFaceEngine`,
   `requirements-legacy-insightface.txt`, dan bagian provider lama di `.env.example`.
Sampai langkah 3, pesan galat `InsightFaceEngine` yang menyuruh `pip install -r requirements.txt`
sudah tidak tepat (harus `requirements-legacy-insightface.txt`); berkasnya tidak diubah.

---

## Modul Speech (STT + TTS)

Speech-to-text (rekaman → teks) dan text-to-speech (teks → MP3) dengan kontrak API yang
tidak bergantung pada penyedia mesinnya. Stateless seperti Face: upload audio hidup selama
satu request lalu dihapus, dan MP3 hasil sintesis dikembalikan langsung — tidak ada yang
disimpan, tidak ada URL, tidak ada sesi.

### Arsitektur: satu codebase, dua runtime

```
                          Laravel
                             │
                             ▼
                   Reverse proxy / load balancer
                             │
             ┌───────────────┴────────────────┐
             ▼                                ▼
        FACE RUNTIME                     SPEECH RUNTIME  (1..N instance)
   FSA_RUNTIME_ROLE=face            FSA_RUNTIME_ROLE=speech
   /face/*  /liveness/*             /speech/*
        │                                │
   InsightFace (ONNX)              ┌─────┴─────┐
                                   ▼           ▼
                            SpeechToTextEngine  TextToSpeechEngine
                                   │           │
                            FasterWhisperEngine  EdgeTtsEngine
```

`FSA_RUNTIME_ROLE` menentukan router mana yang dipasang proses itu:

| Nilai | Yang dilayani | Dipakai untuk |
|---|---|---|
| `face` (default) | `/face/*`, `/liveness/*`, `/demo` | Runtime Face. Perilaku deployment lama tidak berubah sama sekali |
| `speech` | `/speech/*` | Runtime Speech |
| `all` | semuanya dalam satu proses | **Development dan test saja** |

Nilai lain membuat aplikasi gagal start. `/api/v1/health` ada di semua role dengan kontrak
yang sama. Di role `speech` itu berarti ia melaporkan field Face (`model`, `model_loaded`)
yang di sana tidak dimuat — jadi `model_loaded: false` di runtime Speech adalah hal biasa,
**bukan** tanda STT/TTS belum siap. Kesiapan Speech terlihat di log boot dan di
`/api/v1/speech/capabilities` (butuh key), dan nginx tidak mengarahkan `/health` ke Speech.

Speech berjalan sebagai proses tersendiri **bukan karena ukuran server**, tapi karena:
kegagalan yang terisolasi (OOM atau crash di Speech tidak menjatuhkan absensi), scaling dan
deployment yang independen, semaphore dan batas laju yang tidak dibagi, log yang terpisah,
dan isolasi native library — PyAV dan OpenCV sama-sama membawa FFmpeg sendiri, dan di
produksi keduanya tidak pernah berada di satu proses. Request Face yang salah rute ke
runtime Speech dijawab 404, bukan membuat model wajah termuat di sana.

Kedua runtime bisa berjalan di satu mesin, di dua mesin, atau dengan beberapa instance Speech
di belakang load balancer — tanpa perubahan kode dan tanpa perubahan kontrak bagi Laravel.

### Endpoint

Semuanya di bawah `FSA_API_PREFIX` dan menuntut `X-API-Key` seperti endpoint Face —
termasuk dua endpoint `GET`.

#### `POST /api/v1/speech/transcribe`

`multipart/form-data`:

| Field | Wajib | Keterangan |
|---|---|---|
| `audio` | ✅ | Rekaman: wav, mp3, aac, m4a/mp4, ogg/opus, flac, webm |
| `language` | – | Kode ISO 639, mis. `id`. Kosong → `FSA_STT_DEFAULT_LANGUAGE`, atau deteksi otomatis |
| `include_segments` | – | `true` untuk ikut mengembalikan potongan bertimestamp |

```bash
curl -s -X POST https://face-api.example.com/api/v1/speech/transcribe \
  -H "X-API-Key: $SPEECH_KEY" \
  -F audio=@rekaman.webm -F language=id -F include_segments=true
```

```json
{
  "text": "Selamat pagi, absensi Anda sudah tercatat.",
  "language": "id",
  "language_probability": null,
  "duration_seconds": 3.72,
  "segments": [{"start": 0.0, "end": 3.5, "text": "Selamat pagi, absensi Anda sudah tercatat."}],
  "processing_ms": 2104
}
```

`language_probability` hanya terisi bila bahasanya dideteksi, bukan diminta.
`duration_seconds` diukur dengan men-decode audionya, bukan dibaca dari metadata.

**Audio tanpa ucapan** (hening, derau, suara terlalu pelan) dijawab `200` dengan `text: ""`,
`language: null` dan `language_probability: null`. Model tetap mengembalikan sebuah bahasa untuk
input seperti itu — terukur pada `faster-whisper small`: `en` dengan probabilitas 0,39, sama
persis setiap kali — tetapi itu nilai bawaan, bukan deteksi, jadi tidak diteruskan (dan tidak
diperiksa terhadap `FSA_STT_ALLOWED_LANGUAGES`). Bahasa yang **diminta** pemanggil tidak
diubah. Keterbatasan model yang terukur dan tidak ditutupi kode: klip sangat pendek (±0,5
detik) bisa salah dideteksi bahasanya — set `language` atau `FSA_STT_DEFAULT_LANGUAGE`
bila bahasanya sudah diketahui — dan satu klip hanya ditranskripsi dalam satu bahasa
(bagian berbahasa lain dalam klip yang sama dilewati).

#### `POST /api/v1/speech/synthesize`

```bash
curl -s -X POST https://face-api.example.com/api/v1/speech/synthesize \
  -H "X-API-Key: $SPEECH_KEY" -H "Content-Type: application/json" \
  -d '{"text": "Absensi Anda sudah tercatat.", "voice": "default", "rate": "+0%", "volume": "+0%"}' \
  -o suara.mp3
```

| Field | Wajib | Keterangan |
|---|---|---|
| `text` | ✅ | Maksimal `FSA_TTS_MAX_TEXT_CHARS` karakter setelah di-trim |
| `voice` | – | Alias dari `/speech/voices`. Kosong → `FSA_TTS_DEFAULT_VOICE` |
| `rate`, `volume` | – | Tanda + 1–3 digit + `%`, rentang `-100%` … `+100%` |

Respons sukses selalu `200`, `Content-Type: audio/mpeg`, `Content-Length` yang benar, dan
body MP3 utuh. Header `X-Speech-Voice` berisi **alias** yang dipakai. Tidak ada field
`format`: keluarannya selalu MP3. Seluruh audio sudah ada di tangan servis sebelum `200`
dikirim, jadi kegagalan provider selalu berupa error JSON, tidak pernah MP3 terpotong.

#### `GET /api/v1/speech/voices`

Daftar alias yang dikonfigurasi (`FSA_TTS_VOICE_ALIASES`), bukan katalog penyedia — tidak ada
panggilan jaringan, jadi endpoint ini tidak bisa gagal karena penyedia.

```json
{
  "default_voice": "default",
  "voices": [
    {"id": "default", "label": "Bahasa Indonesia - Default", "language": "id-ID", "gender": "male"},
    {"id": "id_male", "label": "Bahasa Indonesia - Pria", "language": "id-ID", "gender": "male"},
    {"id": "id_female", "label": "Bahasa Indonesia - Wanita", "language": "id-ID", "gender": "female"}
  ]
}
```

#### `GET /api/v1/speech/capabilities`

Batas dan fitur yang aktif, dibaca dari konfigurasi saja — tidak memuat model, tidak
memanggil jaringan. Field `provider` dan `model` ada untuk operator; **klien tidak boleh
bercabang berdasarkan keduanya**, karena nilainya berubah ketika mesinnya diganti sementara
kontraknya tidak.

### Request yang ketat

Field yang tidak dikenal ditolak `422`, baik di JSON maupun multipart: `{"format": "wav"}`
atau `include_segment=true` (salah ketik) tidak diam-diam diabaikan. 422 dari validasi skema
memakai bentuk bawaan FastAPI `{"detail": [...]}`, sama seperti endpoint Face; error domain
memakai `{"error": {"code", "message", "details"}}`.

### Validasi audio

Berlapis, dan hanya decoder yang menjadi otoritas:

| Lapis | Menolak | Otoritas? |
|---|---|---|
| Ukuran byte, saat upload ditulis ke disk | `413 payload_too_large` | Ya, mutlak |
| `Content-Type` yang dideklarasikan (bila ada) | `415 unsupported_media_type` | Tidak — bisa tidak dikirim |
| Tanda tangan container (byte awal) | `422 invalid_upload` | Tidak — hanya penolakan dini |
| Decoder PyAV + allow-list demuxer audio | `422 audio_decode_failed` | Ya |
| Ada stream audio | `422 no_audio_stream` | Ya |
| Durasi hasil decode, berhenti begitu lewat batas | `422 audio_too_long` | Ya |

Nama file dari pemanggil tidak pernah menentukan apa pun — file sementara ditulis tanpa
ekstensi. `Content-Type` default yang diterima termasuk `video/webm` dan
`application/octet-stream`, karena itulah yang dikirim klien HTTP berdasarkan ekstensi
(Guzzle di balik `Http::attach()` Laravel mengirim `.webm` sebagai `video/webm`); lapis itu
bukan batas keamanan.

### Voice alias

Pemanggil hanya mengenal alias (`default`, `id_male`, `id_female`, …). Identifier milik
penyedia — misalnya `id-ID-ArdiNeural` — tidak pernah muncul di request, respons, header,
maupun error, dan dikirim sebagai `voice` pun ditolak `422 voice_not_available`. Pindah
penyedia berarti mengubah `FSA_TTS_VOICE_ALIASES`, bukan Laravel atau aplikasi mobile.

```dotenv
FSA_TTS_DEFAULT_VOICE=default
FSA_TTS_VOICE_ALIASES=[{"id":"default","provider_voice":"id-ID-ArdiNeural","label":"Bahasa Indonesia - Default","language":"id-ID","gender":"male"},{"id":"id_female","provider_voice":"id-ID-GadisNeural","label":"Bahasa Indonesia - Wanita","language":"id-ID","gender":"female"}]
```

JSON satu baris, bukan CSV: tiap alias punya lima field dan salah satunya teks bebas.

### Konfigurasi Speech

Semua setting Speech hanya divalidasi bila role melayani Speech — salah ketik di sini tidak
pernah bisa menghentikan runtime Face. Di runtime Speech, nilai yang tidak valid membuat
proses gagal start dengan pesan yang menyebut nama env var-nya (tanpa pernah mencetak nilai
setting lain seperti kunci API).

| Var | Default | Fungsi |
|---|---|---|
| `FSA_RUNTIME_ROLE` | `face` | `face` \| `speech` \| `all` |
| `FSA_STT_ENABLED` / `FSA_TTS_ENABLED` | `false` | Fitur mati → `503 stt_disabled` / `tts_disabled` |
| **Mesin STT** | | |
| `FSA_STT_PROVIDER` | `faster_whisper` | Implementasi `SpeechToTextEngine` |
| `FSA_STT_MODEL` | `small` | Nama model (`tiny`, `base`, `small`, `medium`, `large-v3`, …, atau repo `org/model`), **atau path absolut** direktori model yang sudah diprovision |
| `FSA_STT_MODEL_ROOT` | cache HuggingFace | Direktori persisten tempat model disimpan |
| `FSA_STT_DEVICE` | `cpu` | `cpu`, `cuda`, `auto` |
| `FSA_STT_COMPUTE_TYPE` | `int8` | Sesuai kemampuan device: `int8`, `int8_float32`, `float32` (CPU); `float16`, `int8_float16` (GPU) |
| `FSA_STT_BEAM_SIZE` / `FSA_STT_VAD_FILTER` | `1` / `true` | Parameter decoding, tidak diekspos ke pemanggil |
| **Kapasitas STT per worker** | | |
| `FSA_STT_MAX_CONCURRENT` | `1` | Transkripsi yang berjalan paralel; mesin dibuat dengan jumlah worker yang sama |
| `FSA_STT_QUEUE_TIMEOUT_SECONDS` | `60` | Lama maksimum menunggu slot itu; lewat itu `503 busy`. Harus di bawah gateway (nginx 120 detik, Laravel 130 detik). `0` = tanpa batas |
| `FSA_STT_CPU_THREADS` | `0` | Thread per transkripsi (`0` = default library) |
| `FSA_STT_WARM_UP_ON_STARTUP` | `false` | Muat model saat start, bukan saat transkripsi pertama |
| **Kebijakan API STT** | | |
| `FSA_STT_MAX_AUDIO_BYTES` | `26214400` | Batas ukuran upload |
| `FSA_STT_MAX_AUDIO_SECONDS` | `300` | Batas durasi, diukur dengan decode |
| `FSA_STT_DEFAULT_LANGUAGE` | — | Kosong = deteksi. Whisper sering mengira bahasa Indonesia sebagai Melayu |
| `FSA_STT_ALLOWED_LANGUAGES` | — | Kosong = semua; berlaku untuk bahasa yang diminta dan yang terdeteksi |
| `FSA_STT_ALLOWED_AUDIO_TYPES` | 20 tipe | Content-Type yang boleh dideklarasikan |
| **TTS** | | |
| `FSA_TTS_PROVIDER` | `edge` | Implementasi `TextToSpeechEngine` |
| `FSA_TTS_DEFAULT_VOICE` / `FSA_TTS_VOICE_ALIASES` | `default` / 3 alias | Lihat [Voice alias](#voice-alias) |
| `FSA_TTS_DEFAULT_RATE` / `FSA_TTS_DEFAULT_VOLUME` | `+0%` | |
| `FSA_TTS_MAX_TEXT_CHARS` | `3000` | Teks lebih panjang → `413` |
| `FSA_TTS_MAX_OUTPUT_BYTES` | `10485760` | Output penyedia di atas ini → `502 tts_output_too_large` |
| `FSA_TTS_TIMEOUT_SECONDS` | `30` | Batas waktu satu sintesis → `504` |
| `FSA_TTS_MAX_CONCURRENT` | `4` | Sintesis paralel per worker |
| `FSA_TTS_QUEUE_TIMEOUT_SECONDS` | `20` | Lama maksimum menunggu slot itu; lewat itu `503 busy`. Terpisah dari `FSA_TTS_TIMEOUT_SECONDS`, yang membatasi penyedia setelah slot didapat. `0` = tanpa batas |

Semaphore Face, STT, dan TTS adalah tiga objek terpisah; `FSA_MAX_CONCURRENT_INFERENCES`
tetap hanya milik Face.

### Menyediakan model (provisioning)

Model **tidak pernah diunduh oleh request**. Runtime Speech produksi berjalan dengan
`HF_HUB_OFFLINE=1`; model yang belum ada di disk membuat transkripsi langsung ditolak
`503 speech_engine_unavailable` dengan `details.reason = model_not_provisioned` (dalam
puluhan milidetik, tanpa menunggu timeout jaringan), dan log saat start sudah menyebut apa
yang kurang.

**Cara 1 — berdasarkan nama.** Langkah deployment yang boleh mengakses internet:

```bash
sudo -u faceapi /opt/face-api/venv/bin/python scripts/provision_stt_model.py \
    --env-file /opt/face-api/speech.env
```

Skrip membaca `FSA_STT_MODEL` dan `FSA_STT_MODEL_ROOT` dari file env yang sama dengan
service, mengunduh ke root itu, lalu — di proses terpisah dengan `HF_HUB_OFFLINE=1` —
menjalankan pemeriksaan start milik service, memuat model lewat engine service, dan
mentranskripsi satu detik audio. Exit 0 berarti service akan menemukan dan memuat model ini
secara offline. Keluarannya mencatat path dan SHA-256 `model.bin`.

**Cara 2 — artefak yang sudah diprovision.** Setel `FSA_STT_MODEL` ke path absolut direktori
model CTranslate2 (berisi `model.bin`, `config.json`, `tokenizer.json`, `vocabulary.*`) lalu
verifikasi dengan `--verify-only`. Opsional, sebagai optimasi deployment: model yang
**dikonversi ke int8 lebih dulu** memuat lebih cepat dan memakai memori jauh lebih sedikit
setelah load dibanding model float16 yang dikonversi ulang setiap start, dengan transkrip
yang identik. Konversi dilakukan sekali **di luar server** (butuh `transformers` + `torch`,
yang tidak termasuk dependency produksi):

```bash
pip install "ctranslate2==4.8.2" "transformers[torch]"
ct2-transformers-converter --model openai/whisper-small --quantization int8 \
    --output_dir whisper-small-int8 --copy_files tokenizer.json preprocessor_config.json
# salin direktori itu ke server, lalu: FSA_STT_MODEL=/opt/face-api/models/stt/whisper-small-int8
```

Simpan model di direktori persisten yang dinamai `FSA_STT_MODEL_ROOT` — bukan `/tmp`, bukan
direktori home sementara. Pemeriksaan saat start juga memastikan `FSA_STT_DEVICE` dan
`FSA_STT_COMPUTE_TYPE` tersedia di host itu, jadi `cuda` di mesin tanpa GPU tertulis di log
start, bukan baru ketahuan sebagai 503.

### Scaling

Semua scaling lewat konfigurasi; aplikasi tidak pernah memilih sendiri berdasarkan hardware.

- **Vertikal.** Tambah CPU: naikkan `FSA_STT_MAX_CONCURRENT` dan/atau `FSA_STT_CPU_THREADS`
  (thread per worker = keduanya dikalikan). GPU: `FSA_STT_DEVICE=cuda` +
  `FSA_STT_COMPUTE_TYPE=float16`. Model lain: `FSA_STT_MODEL`. Jumlah proses: `WEB_CONCURRENCY`
  (variabel uvicorn); tiap proses memuat model sendiri dan punya semaphore serta penghitung
  batas laju sendiri.
- **Horizontal.** Runtime Speech stateless — tanpa database, tanpa sesi, tanpa file yang
  bertahan — sehingga beberapa instance bisa berdiri di belakang load balancer tanpa sticky
  session. Tambah baris `server` di `upstream fsa_speech`.
- **Penyedia lain.** STT dan TTS masing-masing adalah Protocol (`SpeechToTextEngine`,
  `TextToSpeechEngine`) dengan satu factory di `app/services/speech/providers/`. Penyedia baru
  (OpenAI, Azure, Google, ElevenLabs, model lokal lain) = satu kelas + satu cabang factory +
  nilai baru di `FSA_STT_PROVIDER`/`FSA_TTS_PROVIDER`. Endpoint, skema, validasi, dan batas
  tidak berubah.

`FSA_RATE_LIMIT_PER_MINUTE` dihitung per proses, seperti di Face; batas yang berlaku lintas
worker dan instance tempatnya di reverse proxy (zona `speech` di `deploy/nginx`).

### Observability

Tiap request Speech menghasilkan **tepat satu** baris log terstruktur (`key=value`) — sukses,
ditolak, gagal, maupun ditinggal pemanggil (`cancelled`, status 499):

```
speech.stt outcome=ok status=200 caller=laravel provider=faster_whisper model=small device=cpu compute_type=int8 in_flight=1 upload_bytes=308172 container=wav audio_seconds=9.629 language=id segments=2 wait_ms=0 validate_ms=5 transcribe_ms=4646 total_ms=4653
speech.tts outcome=ok status=200 caller=laravel provider=edge in_flight=1 voice=default text_chars=42 output_bytes=22320 wait_ms=0 synthesize_ms=1100 total_ms=1100
speech.stt outcome=audio_too_long status=422 caller=laravel ... audio_seconds=- transcribe_ms=- total_ms=41
```

`wait_ms` adalah waktu antre menunggu slot (`FSA_STT_MAX_CONCURRENT`) — angka pertama yang
dilihat saat request mulai lambat. Isi audio, transkrip, dan teks TTS **tidak pernah** ditulis;
TTS hanya mencatat panjangnya, dan voice hanya aliasnya. Error sisi server (5xx) ditulis pada
level WARNING/ERROR, penolakan (4xx) pada INFO.

Event dibuat di service layer (`app/services/speech/telemetry.py`), dan tujuannya adalah
sebuah Protocol: sink metrik (misalnya Prometheus: `stt_requests_total`,
`stt_duration_seconds`, `stt_audio_seconds`, `stt_active_requests`, `tts_requests_total`,
`speech_errors_total`) cukup ditambahkan sebagai implementasi kedua lewat
`get_speech_telemetry`, tanpa menyentuh route maupun provider.

### Karakteristik model

Diukur dengan `scripts/benchmark_stt.py` pada 19 klip suara manusia berbahasa Indonesia (12
menit: pria, wanita, bising ringan, campuran istilah Inggris, 30–300 detik) dari FLEURS dan
LibriVox Indonesia, `int8`, **1 thread, Apple M2**. Akurasi berlaku di host mana pun (model dan
compute type yang sama menghasilkan teks yang sama); latensi dan memori milik host ini —
jalankan skripnya di host target untuk angka host itu.

| Model | WER / CER | Memori setelah load | Puncak memori proses | Latensi ≈ tetap + per detik audio | 300 s audio |
|---|---|---|---|---|---|
| `tiny` | 0,55 / 0,19 | 268 MB | 526 MB | 0,3 s + 0,050 s | 17 s |
| `base` | 0,39 / 0,13 | 374 MB | 573 MB | 0,0 s + 0,115 s | 39 s |
| `small` | **0,24 / 0,08** | 759 MB | 799 MB | 2,2 s + 0,230 s | 73 s |
| `small`, artefak int8 | 0,24 / 0,08 (identik) | 349 MB | 692 MB | 2,0 s + 0,259 s | 83 s |

Catatan kualitas dari membaca transkripnya: `tiny` tidak layak pakai; `base` menghilangkan
bagian ucapan pada audio panjang (216 dari 272 kata pada klip 180 s) dan salah membaca angka;
`small` menangkap angka dan sebagian besar istilah Inggris dengan benar. Korpusnya ucapan yang
dibaca, bukan percakapan — kualitas pada percakapan nyata perlu diukur dengan rekaman
percakapan.

### Deployment

Template di `deploy/` — contoh, bukan keputusan sizing:

| Berkas | Isi |
|---|---|
| `deploy/systemd/fsa-face.service` | Unit Face yang sama dengan [systemd](#4-systemd) di atas, ditambah role yang dipatok |
| `deploy/systemd/fsa-speech.service` | Runtime Speech: working directory dan env file sendiri (tidak pernah membaca `.env` Face), `HF_HUB_OFFLINE=1`, tanpa jumlah worker atau batas resource |
| `deploy/systemd/fsa-speech.service.d/limits.conf.example` | **Opsional**: contoh `MemoryMax`, `CPUWeight`, `OOMScoreAdjust` — diisi berdasarkan pengukuran di host itu |
| `deploy/env/speech.env.example` | Setting runtime Speech, dikelompokkan: mesin, kapasitas, kebijakan API |
| `deploy/nginx/fsa-zones.conf` | Satu zona `limit_req` per runtime (Face, Speech, dan OCR tidak pernah berbagi jatah), dihitung per kunci dan per workspace; zona per-pengirim (`fsa_sender`, per alamat klien) yang berlaku untuk setiap permintaan, dengan atau tanpa kunci; batas agregat per kunci sebagai contoh opsional; upstream |
| `deploy/nginx/fsa.conf` | Rute ke ketiga runtime; `/speech/` dengan `client_max_body_size 32m` dan `proxy_read_timeout 120s`; selain rute API → 404 |

Urutannya: pasang dependency (`requirements.txt`), provision model, isi `speech.env`, pasang
unit dan konfigurasi nginx, lalu jalankan `scripts/smoke_deploy.py` terhadap deployment itu —
ia memeriksa isolasi rute ketiga runtime (Face, Speech, OCR; `--skip-ocr` bila OCR tidak
dipasang), bahwa nginx menjawab 404 untuk setiap halaman tanpa kunci (`/`, `/demo`, `/docs`,
`/redoc`, `/openapi.json`), kontrak `/health`, kesiapan OCR (`/ocr/ready`) dan satu dokumen yang
benar-benar dibaca, setiap kasus STT/TTS, pemisahan jatah batas laju, dan (dengan `--systemd`,
di host uji) role yang benar-benar diterima proses tiap unit (dibaca dari `/proc/<pid>/environ`,
bukan dari berkas unit), stop/kill/restart Speech sambil Face dipanggil, serta `strace` yang
membuktikan transkripsi tidak membuka koneksi keluar. **Skrip ini belum pernah dijalankan
terhadap deployment Linux nyata.**

**Foto untuk smoke test Face.** Pemeriksaan Face mengirim foto wajah sungguhan, dan repositori ini
sengaja tidak menyimpan foto orang. Sediakan sendiri dua berkas dalam satu direktori dan sebutkan
lewat `FSA_SMOKE_IMAGES`:

| Berkas | Isi |
|---|---|
| `Tom_Hanks_54745.png` (atau `.jpg`) | potret satu orang — dialah yang "terdaftar" |
| `t1.jpg` (atau `.png`) | foto berisi orang lain — wajah penyamar dipotong dari sini |

```bash
sudo FSA_SMOKE_IMAGES=/root/smoke-foto /opt/face-api/venv/bin/python scripts/smoke_deploy.py \
    --url https://face-api.example.com --face-key "$FACE_KEY" --speech-key "$SPEECH_KEY" \
    --audio klip.wav --systemd --output smoke.json
```

Namanya mengikuti dua contoh bawaan paket `insightface`, tempat keduanya dulu diambil. Paket itu
milik provider lama dan tidak lagi ikut `requirements.txt`; bila kebetulan terpasang dan
`FSA_SMOKE_IMAGES` tidak diisi, contohnya tetap dipakai dari sana. Tanpa keduanya skrip berhenti
seketika dan menyebut berkas yang kurang — berlaku juga untuk `scripts/smoke_face.py`,
`profile_face.py`, `verify_face_offline.py`, dan `benchmark_ocr.py --with-face`.

`scripts/linux_validation.sh` menjalankan gerbang kompatibilitas di Linux: per versi Python,
install penuh, perbandingan versi paket dengan install Face-only commit dasar, test (juga pada
install ringan `requirements-test.txt`), smoke nyata Face dengan engine bawaan, Speech, dan mesin
OCR; mode `staging` memasang ketiga unit dan nginx di VM buangan lalu menjalankan
`smoke_deploy.py`. Smoke Face butuh `FSA_FACE_MODEL_DIR`, `FSA_FACE_MODEL_LICENSE_ACK` (dari
operator; skrip tidak pernah mengisinya) dan `FSA_SMOKE_IMAGES` — tanpa itu ia ditandai `SKIPPED`,
bukan lulus. Provider lama hanya diperiksa dengan `LEGACY_INSIGHTFACE=1`. **Skrip ini ditulis
ulang setelah engine Face diganti dan belum pernah dijalankan di Linux.**

### Integrasi Speech dari Laravel

```php
use Illuminate\Support\Facades\Http;

$base = config('services.speech_api.url');
$speech = Http::withHeader('X-API-Key', config('services.speech_api.key'))
    ->timeout(130);   // sedikit di atas proxy_read_timeout nginx (120 s)

// Speech-to-text
$result = $speech->asMultipart()
    ->attach('audio', fopen($path, 'r'), basename($path))
    ->post("{$base}/api/v1/speech/transcribe", ['language' => 'id'])
    ->throw()
    ->json();

$text = $result['text'];

// Text-to-speech: body respons adalah MP3-nya. Menyimpannya urusan Laravel.
$response = $speech->post("{$base}/api/v1/speech/synthesize", [
    'text' => 'Absensi Anda sudah tercatat.',
    'voice' => 'default',
]);

if ($response->successful()) {
    Storage::disk('local')->put("tts/{$id}.mp3", $response->body());
} else {
    $code = $response->json('error.code');   // bercabang pada kode, bukan pada pesan
}
```

Yang perlu dibedakan pemanggil: `502 speech_provider_failed`, `504 speech_provider_timeout`
(penyedia TTS bermasalah — boleh dicoba lagi), `503 speech_engine_unavailable`,
`stt_disabled`, `tts_disabled` (masalah konfigurasi server), `429` (kurangi laju), dan `422`
(permintaannya yang salah — jangan diulang tanpa diubah).

### Kode error Speech

| Status | `code` | Kapan |
|---|---|---|
| 413 | `payload_too_large` | Audio di atas `FSA_STT_MAX_AUDIO_BYTES`, atau teks di atas `FSA_TTS_MAX_TEXT_CHARS` |
| 415 | `unsupported_media_type` | Content-Type yang dideklarasikan tidak diizinkan |
| 422 | `invalid_upload` | Upload kosong, atau byte awalnya bukan container audio |
| 422 | `audio_decode_failed` | Decoder tidak bisa membacanya sebagai audio |
| 422 | `no_audio_stream` | Container sah tanpa audio (mis. MP4 video saja) |
| 422 | `audio_too_long` | Lebih panjang dari `FSA_STT_MAX_AUDIO_SECONDS` |
| 422 | `language_not_supported` | Di luar `FSA_STT_ALLOWED_LANGUAGES`, atau tidak didukung model |
| 422 | `invalid_request` | Teks kosong, `rate`/`volume`/`language` tidak sesuai kontrak |
| 422 | `voice_not_available` | Bukan alias yang dikonfigurasi |
| 502 | `speech_provider_failed` | Penyedia TTS gagal, mengirim 0 byte, atau bukan MP3 |
| 502 | `tts_output_too_large` | Output penyedia di atas `FSA_TTS_MAX_OUTPUT_BYTES` |
| 503 | `stt_disabled` / `tts_disabled` | Fitur dimatikan |
| 503 | `busy` | Tidak ada slot STT/TTS yang kosong dalam `FSA_STT_QUEUE_TIMEOUT_SECONDS` / `FSA_TTS_QUEUE_TIMEOUT_SECONDS`; ada `Retry-After` dan `details.retry_after_seconds`. Aman diulang nanti |
| 503 | `speech_engine_unavailable` | `details.reason`: `model_not_provisioned`, `engine_not_installed`, `engine_failed_to_load`, `decoder_not_installed` |
| 504 | `speech_provider_timeout` | Penyedia TTS melewati `FSA_TTS_TIMEOUT_SECONDS` |

Detail teknis (library, device, path) hanya ada di log, tidak di respons.

### Troubleshooting

| Gejala | Penyebab & perbaikan |
|---|---|
| `404` di `/speech/*` | Proses berjalan dengan role `face`, atau request mendarat di runtime Face. Cek `FSA_RUNTIME_ROLE` dan rute reverse proxy |
| `503` `model_not_provisioned` | Model belum ada di `FSA_STT_MODEL_ROOT`. Jalankan `scripts/provision_stt_model.py`; request berikutnya langsung berhasil, tanpa restart |
| `503` `engine_failed_to_load` | Kombinasi device/compute type tidak didukung host itu (mis. `cuda` tanpa GPU, `float16` di CPU). Log start menyebut setting mana |
| Log start `Invalid speech configuration: …` | Setting Speech tidak valid; pesan menyebut env var-nya |
| `415` untuk file yang sah | Klien mengirim Content-Type yang tidak ada di `FSA_STT_ALLOWED_AUDIO_TYPES` — tambahkan, atau jangan kirim header itu |
| `422 audio_decode_failed` untuk rekaman dari aplikasi | File terpotong/rusak saat upload; cek `upload_bytes` di log |
| Transkripsi lambat | Lihat `wait_ms` (antre slot) vs `transcribe_ms` (mesin) di log; lalu atur kapasitas lewat konfigurasi |
| `504 speech_provider_timeout` berulang | Penyedia TTS lambat/tidak terjangkau dari server; cek jaringan keluar |

---

## Modul OCR (PNG/PDF → teks)

Service ekstraksi teks dokumen yang berdiri sendiri: kirim satu file PNG atau PDF lewat HTTP
POST, terima array halaman berisi teks, baris, posisi, dan confidence dari mesin OCR. Ia hanya
membaca dokumen. Ia **tidak** menafsirkan isinya (tidak ada persetujuan, validasi legalitas,
pembuatan data karyawan, atau posting transaksi) dan **tidak** menulis ke database mana pun:
itu urusan aplikasi pemanggil.

### Format dan cara membaca

| Input | Perlakuan |
|---|---|
| PNG | Satu halaman, selalu OCR. Transparansi diratakan ke latar putih; diputar tegak (0/90/180/270°) bila mesin yakin; diluruskan bila miring sampai ±10°. |
| PDF dengan teks digital | Teks bawaan PDF diambil apa adanya (`method: native`). Tidak melewati OCR. |
| PDF hasil scan | Halaman dirender pada `FSA_OCR_RENDER_DPI` lalu di-OCR (`method: ocr`). |
| PDF campuran | Diputuskan **per halaman**; halaman 1 bisa `native` dan halaman 2 `ocr`. |
| Halaman dengan teks digital **dan** gambar berisi teks | Teks bawaan dicat putih dari hasil render, sisanya di-OCR, lalu digabung (`method: hybrid`). Hanya kata dengan confidence ≥ 0,60 yang dipakai, supaya foto tidak menghasilkan "teks" derau. |
| Jenis lain (JPEG, GIF, WebP, …) | Ditolak `415`. Yang menentukan jenis file adalah byte awalnya, bukan nama file atau Content-Type. |

`mode=auto` (default) memilih per halaman: teks bawaan dianggap memadai bila punya setidaknya
`FSA_OCR_NATIVE_MIN_CHARS` (20) karakter terlihat. **Satu karakter bukan "lapisan teks"**: nomor
halaman pada hasil scan adalah teks, dan halamannya tetap gambar. `mode=native` tidak pernah
berubah diam-diam menjadi OCR (halaman tanpa teks bawaan dijawab `no_text` dengan peringatan),
dan `mode=ocr` tidak pernah mempercayai teks bawaan.

### Arsitektur dan isolasi

Role runtime ketiga, `FSA_RUNTIME_ROLE=ocr`, di samping `face` dan `speech` (dan `all`, hanya
untuk development/test). Proses OCR hanya memasang `/api/v1/ocr/*` dan `/api/v1/health`; tidak
memuat model Face, Liveness, STT, atau TTS, dan runtime Face/Speech tidak memuat pustaka PDF
maupun gambar. Semua itu dibuktikan lewat `sys.modules` di proses terpisah
(`tests/test_ocr_isolation.py`).

- **Kapasitas sendiri.** Semaphore dan antrean OCR (`OcrGate`) milik OCR; tidak memakai
  `get_inference_limiter()` Face maupun limiter STT/TTS.
- **Mesin = proses anak.** Tesseract dijalankan sebagai proses terpisah dengan daftar argumen
  (tanpa shell) dan environment sendiri yang tidak memuat kunci API. Karena itu satu hal yang
  tidak bisa ditawarkan Face/Speech bisa ditawarkan di sini: saat klien pergi atau deadline
  habis, prosesnya **di-kill dan di-reap** (hard cancellation pada Tesseract).
- **PDFium diserialisasi.** PDFium tidak thread-safe, jadi seluruh panggilannya memegang satu
  lock proses; Tesseract, tempat waktu habis, berjalan di luar lock. Setiap halaman, teks, bitmap,
  dan dokumen ditutup deterministik.
- **Opsional.** Tesseract, pypdfium2, atau Pillow yang tidak terpasang tidak menggagalkan boot
  runtime mana pun; OCR menjawab `503` dengan `details.reason` yang jelas.

### Instalasi

```bash
# Mesin OCR: program native dari sistem operasi, bukan paket Python.
sudo apt install tesseract-ocr          # Ubuntu 22.04/24.04 (membawa eng + osd)
brew install tesseract                  # macOS

make install                            # pypdfium2 dan Pillow ikut terpasang

# Data bahasa (ind + eng + osd), dari tessdata_fast pada tag terkunci, hash SHA-256 diperiksa:
cp deploy/env/ocr.env.example /opt/face-api/ocr.env     # lalu edit kunci API-nya
scripts/provision_ocr_languages.py --env-file /opt/face-api/ocr.env
```

Request tidak pernah mengunduh data bahasa. Bahasa yang diizinkan tetapi datanya belum ada
dijawab `503 ocr_language_data_missing` dengan nama bahasanya.

### Menjalankan secara manual

```bash
FSA_RUNTIME_ROLE=ocr FSA_OCR_ENABLED=true FSA_OCR_TESSDATA_DIR=/opt/face-api/models/tessdata \
  FSA_API_KEYS=laravel:RAHASIA .venv/bin/uvicorn app.main:app --port 8003
```

Produksi memakai `deploy/systemd/fsa-ocr.service`, `deploy/env/ocr.env.example`, dan lokasi
`/api/v1/ocr/` di `deploy/nginx/fsa.conf` (batas body 25 MB, `proxy_read_timeout 180s`). Karena
OCR dan Face berebut CPU di host yang sama (terukur: Face ±1,7× lebih lambat saat dua request OCR
berjalan), pada host bersama batasi OCR dengan `CPUQuota` (`fsa-ocr.service.d/limits.conf.example`)
atau beri host sendiri.

### Health dan readiness

`GET /api/v1/ocr/ready` terbuka seperti `/health` (probe tidak punya kunci). `200` bila OCR siap
membaca dokumen; `503` dengan `{"status":"not_ready","reason": ...}` bila tidak:
`disabled`, `engine_not_installed`, `engine_failed_to_run`, `language_data_missing`,
`pdf_reader_not_installed`, `image_library_not_installed`. Tidak ada path atau pesan pustaka di
dalamnya. `/api/v1/health` di runtime OCR tetap melaporkan kontrak Face (`model_loaded: false`
adalah hal biasa di sini), sama seperti di runtime Speech.

### `POST /api/v1/ocr/extract`

`multipart/form-data`, dengan `X-API-Key` (dan `X-Tenant` bila ada, seperti rute lain).

| Field | Wajib | Nilai |
|---|---|---|
| `file` | ya | PNG atau PDF |
| `languages` | tidak | kode Tesseract, dipisah `,` atau `+` (default `ind,eng`); harus ada di `FSA_OCR_ALLOWED_LANGUAGES` |
| `detail` | tidak | `page` (hanya teks halaman, `lines` kosong) · `line` (default) · `word` (setiap baris membawa `words`) |
| `mode` | tidak | `auto` (default) · `native` (hanya PDF) · `ocr` |
| `page_from`, `page_to` | tidak | mulai dari 1; PNG hanya boleh 1. Rentang yang dipilih adalah lingkup request, bukan hasil sebagian. |

Field di luar tabel ditolak `422`. Header `X-Request-ID` dari pemanggil dipakai bila berbentuk
wajar (`[A-Za-z0-9._-]{8,64}`), kalau tidak dibuat baru; ia dikembalikan di header dan di `request_id`.

```json
{
  "success": true,
  "request_id": "9f3c1c2e5b7a4e0c8d1a6f2b3c4d5e6f",
  "data": [
    {
      "page": 1,
      "method": "ocr",
      "status": "completed",
      "text": "Faktur Penjualan No: INV/2026/0042\nTotal Rp 1.132.200,00 (lunas)",
      "confidence": 0.9425,
      "lines": [
        {
          "index": 0,
          "text": "Faktur Penjualan No: INV/2026/0042",
          "confidence": 0.944,
          "bounding_box": {
            "x": 0.067647,
            "y": 0.055,
            "width": 0.443529,
            "height": 0.02
          }
        },
        {
          "index": 1,
          "text": "Total Rp 1.132.200,00 (lunas)",
          "confidence": 0.9409,
          "bounding_box": {
            "x": 0.065882,
            "y": 0.091818,
            "width": 0.355294,
            "height": 0.020454
          }
        }
      ],
      "rotation_applied": 0
    }
  ],
  "meta": {
    "schema_version": "1.0",
    "file_type": "png",
    "total_pages": 1,
    "processed_pages": 1,
    "page_from": 1,
    "page_to": 1,
    "languages": [
      "ind",
      "eng"
    ],
    "detail": "line",
    "mode": "auto",
    "processing_time_ms": 1457,
    "engine": "tesseract",
    "engine_version": "5.5.4",
    "status": "completed"
  }
}
```

*(Keluaran nyata dari Tesseract 5.5.4 untuk dokumen sintetis; `request_id` diganti agar contoh stabil.)*

- **`method`**: `native`, `ocr`, atau `hybrid` — hanya yang benar-benar dijalankan pada halaman itu.
- **`status`**: `completed`, atau `no_text` (dokumen sah tanpa teks: HTTP 200, `text: ""`,
  `lines: []`, `confidence: null`; bukan error dan tidak pernah berisi teks karangan).
- **`confidence`** (0,0–1,0) berasal dari angka kata milik mesin, atau `null`. Teks native tidak
  punya angka itu, jadi `null`, **bukan 1,0**. Baris = rata-rata aritmetika angka kata-katanya;
  halaman = rata-rata semua kata; kata tanpa angka tidak dihitung (bukan 0, bukan 1). Ini bukan
  probabilitas bahwa teksnya benar.
- **`bounding_box`**: pecahan halaman 0,0–1,0, asal kiri-atas, pada halaman **sebagaimana ditampilkan**
  setelah diputar tegak (`rotation_applied` derajat searah jarum jam). Pada halaman miring yang
  diluruskan, kotak dikembalikan ke halaman asal sebagai persegi terkecil yang memuatnya, jadi
  sedikit lebih tinggi dari teksnya. `null` bila tidak ada persegi yang sah.
- JSON tidak pernah memuat `NaN`/`Infinity`.

Semua-atau-tidak-sama-sekali: halaman yang gagal atau deadline yang habis menghasilkan error,
bukan daftar yang lebih pendek berstatus selesai.

### Error

Bentuk sama dengan service lain: `{"error": {"code", "message", "details"}}`. Kesalahan skema
(field tak dikenal, enum salah) memakai bentuk `{"detail": [...]}` bawaan FastAPI, konsisten
dengan Face dan Speech.

| Status | `code` | Penyebab |
|---|---|---|
| 401 / 429 | `unauthorized` / `rate_limited` | seperti rute lain |
| 413 | `payload_too_large` | `details.limit`: `upload_bytes`, `image_pixels`, `pdf_pages`, `rendered_pixels`, `cumulative_rendered_pixels`, `response_bytes` |
| 415 | `unsupported_media_type` | bukan PNG/PDF (mis. JPEG), atau Content-Type yang dinyatakan bukan PNG/PDF |
| 422 | `invalid_upload` | kosong, atau bukan dokumen |
| 422 | `document_decode_failed` | PNG/PDF rusak atau terpotong |
| 422 | `pdf_password_protected` | PDF berpassword |
| 422 | `invalid_request` | rentang halaman salah, `mode=native` untuk PNG, terlalu banyak bahasa |
| 422 | `language_not_supported` | bahasa di luar allow-list |
| 499 | `client_disconnected` | klien memutus (tidak ada yang membacanya) |
| 500 | `ocr_engine_failed` | mesin gagal membaca dokumen ini (detail hanya di log) |
| 503 | `busy` | antrean penuh atau menunggu slot melewati `FSA_OCR_QUEUE_TIMEOUT_SECONDS`; ada `Retry-After` |
| 503 | `ocr_disabled`, `ocr_engine_unavailable`, `ocr_language_data_missing` | OCR mati / mesin atau data bahasa belum ada (`details.reason`) |
| 504 | `processing_timeout` | melewati `FSA_OCR_PROCESSING_DEADLINE_SECONDS` |

### Batas, kapasitas, dan waktu

| Setting | Default | Arti |
|---|---|---|
| `FSA_OCR_MAX_UPLOAD_BYTES` | 20 MiB | dipaksa saat upload disalin ke disk, sebelum satu byte pun didecode |
| `FSA_OCR_MAX_PDF_PAGES` | 30 | halaman **yang diproses** per request; PDF lebih panjang dibaca per rentang |
| `FSA_OCR_MAX_IMAGE_PIXELS` | 40 MP | dibaca dari header PNG, sebelum decode (bom dekompresi) |
| `FSA_OCR_MAX_RENDERED_PAGE_PIXELS` | 20 MP | satu halaman pada DPI render; lewat = ditolak, **tidak** diam-diam dirender lebih rendah |
| `FSA_OCR_MAX_CUMULATIVE_RENDERED_PIXELS` | 200 MP | semua halaman satu request |
| `FSA_OCR_RENDER_DPI` | 300 | |
| `FSA_OCR_MAX_RESPONSE_BYTES` | 8 MiB | jawaban lebih besar = error, bukan jawaban terpotong |
| `FSA_OCR_MAX_CONCURRENT` / `MAX_QUEUED` | 2 / 4 | yang berjalan / yang boleh menunggu; satu lagi ditolak seketika (`503 busy`, 0,03 detik terukur) |
| `FSA_OCR_QUEUE_TIMEOUT_SECONDS` | 15 | tunggu slot; jaga di bawah timeout pemanggil |
| `FSA_OCR_PROCESSING_DEADLINE_SECONDS` | 90 | dari memegang slot sampai jawaban siap; waktu antre tidak dihitung |
| `FSA_OCR_ENGINE_THREADS` | 1 | thread OpenMP per proses Tesseract |

Tidak ada "tanpa batas": setiap angka wajib > 0. Nilai-nilai ini adalah titik awal, bukan sertifikasi
kapasitas produksi; semuanya sama dengan nilai awal yang disarankan. Deadline diperiksa di antara
halaman dan sebelum setiap panggilan mesin, dan menghentikan Tesseract seketika; ia **bukan** hard
timeout untuk PDFium atau konversi gambar, yang tidak bisa diinterupsi dan selesai dulu.

**Siapa menunggu berapa lama.** Yang paling lama boleh dijawab aplikasi adalah satu permintaan
`/ocr/extract-fields`: antre slot (`FSA_OCR_QUEUE_TIMEOUT_SECONDS`, 15) + membaca dokumen
(`FSA_OCR_PROCESSING_DEADLINE_SECONDS`, 90) + antre slot pencocokan (15) + mencocokkan
(`FSA_OCR_EXTRACT_DEADLINE_SECONDS`, 30) + satu pembacaan ulang yang sedang berjalan saat tenggat
lewat (15) = **165 detik** dengan nilai bawaan. Setiap lapis di depannya harus menunggu lebih lama dari
lapis di belakangnya: `proxy_read_timeout 180s` di nginx, `TimeoutStopSec=180` di unit systemd, dan
timeout pemanggil di atas keduanya (contoh di bawah memakai 190 detik). Menaikkan salah satu setting
tadi berarti menaikkan ketiganya; `tests/test_deploy_artifacts.py` menjumlahkannya dari setting dan
gagal bila template tertinggal.

### Keamanan dan privasi

- **Autentikasi dan tenant** memakai `GuardDep` yang sama (`X-API-Key`, `X-Tenant`), tanpa sistem baru.
  Satu tenant = satu perusahaan; rate limit dihitung per kunci dan tenant.
- Jenis file ditentukan dari byte awal lalu dibuktikan oleh decoder. Nama file dan Content-Type
  tidak pernah dipercaya (nama file tidak dipakai sama sekali).
- Ukuran upload, piksel PNG, jumlah halaman, piksel render, dan ukuran jawaban semuanya dibatasi
  **sebelum** pekerjaan mahal dimulai.
- PDF diperlakukan sebagai data: tidak ada mesin JavaScript, form tidak diinisialisasi, lampiran dan
  tautan tidak dibuka, dan tidak ada yang diambil dari jaringan.
- Tidak ada shell: perintah Tesseract berupa daftar argumen; bahasa dicocokkan dengan pola dan
  allow-list sebelum sampai ke sana; proses anak tidak mewarisi environment service.
- **Stateless.** Tiap request bekerja di satu direktori privat (`0700`, berkas `0600`, nama dipilih
  server), dihapus di `finally` pada keberhasilan, error, deadline, maupun klien pergi. Ini
  `unlink`, bukan penghapusan fisik yang aman. Tidak ada dokumen atau teks hasil yang disimpan, dan
  tidak ada tabel dokumen.
- **Log** hanya memuat metadata operasional (`request_id`, pemanggil, hasil, jenis file, jumlah
  halaman, metode, durasi), tidak pernah isi dokumen, teks hasil, atau nama file. Pesan stderr
  Tesseract tidak diteruskan ke log maupun ke klien.

Batas yang diketahui: seperti Face dan Speech, FastAPI mem-parse body multipart sebelum kunci diperiksa,
jadi `client_max_body_size` di nginx adalah batas sebenarnya untuk upload tanpa kunci.

### Siklus hidup request

| Saat | Perilaku |
|---|---|
| Sebelum / selama antre | dibuang tanpa mengambil slot (dibatalkan; belum ada yang berjalan) |
| Antar halaman, sebelum render, sebelum panggilan mesin | berhenti di titik itu (kooperatif) |
| Tesseract sedang berjalan | **di-kill dan di-reap** segera (hard cancellation, karena proses terpisah) |
| PDFium / konversi gambar sedang berjalan | tidak bisa diinterupsi: selesai dulu, hasil dibuang, slot dilepas sekali setelahnya |
| Exception di worker | slot dilepas sekali; direktori kerja dihapus |
| Shutdown | uvicorn menyelesaikan request yang sedang dikerjakan lalu berhenti (terbukti pada proses nyata) |

### Contoh pemakaian

```bash
curl -s -X POST https://face-api.example.com/api/v1/ocr/extract \
  -H "X-API-Key: $KEY" -H "X-Tenant: acme" \
  -F file=@faktur.pdf -F languages=ind,eng -F detail=line
```

```python
import httpx, time

def extract(path, key, *, retries=3):
    with open(path, "rb") as handle:
        files = {"file": (path, handle)}
        for attempt in range(retries + 1):
            r = httpx.post("https://face-api.example.com/api/v1/ocr/extract",
                           headers={"X-API-Key": key}, files=files, timeout=190)
            if r.status_code != 503 or r.json()["error"]["code"] != "busy":
                break
            time.sleep(int(r.headers.get("Retry-After", 5)))   # antre penuh: tunggu, lalu coba lagi
            handle.seek(0)
    r.raise_for_status()
    return [page["text"] for page in r.json()["data"]]         # satu string per halaman
```

```php
// Laravel: kirim, hormati Retry-After pada 503 busy, jangan ulangi 413/422 (isi yang sama akan sama).
$response = Http::withHeaders(['X-API-Key' => config('services.ocr.key'), 'X-Tenant' => tenant('id')])
    ->timeout(190)->connectTimeout(10)
    ->attach('file', fopen($path, 'r'), basename($path))
    ->post(config('services.ocr.url').'/api/v1/ocr/extract', ['languages' => 'ind,eng']);

if ($response->status() === 503 && $response->json('error.code') === 'busy') {
    $wait = (int) $response->header('Retry-After');   // detik; satu kali coba ulang yang dibatasi, dengan jitter
}
$pages = $response->json('data');                     // array halaman; kosong bukan error: lihat `status`
```

Tanggung jawab pemanggil: menolak mengulang `413`/`422` dengan file yang sama, membatasi percobaan ulang
`503 busy` (dengan `Retry-After` ditambah jitter) dan total waktu, tidak menganggap kegagalan OCR sebagai
dokumen kosong, memperlakukan `status: no_text` apa adanya, dan memvalidasi isi hasil sebelum dipakai.

### Keterbatasan yang diketahui

- Akurasi terukur hanya pada dokumen sintetis tercetak (lihat bawah); **bukan** klaim untuk dokumen
  produksi, foto kamera, tulisan tangan, tabel kompleks, atau KTP.
- `I` kapital dan angka `1` nyaris sama pada banyak font: "III" terbaca "111" pada fixture pengujian.
  Validasi angka penting (nomor, nominal) di sisi pemanggil.
- Hybrid: hanya kata ber-confidence ≥ 0,60 dari area gambar yang dipakai; teks kecil/buram di gambar
  bisa terlewat. Gambar yang menutup < 15% halaman tidak dibaca pada `mode=auto`.
- Urutan baca mengikuti mesin untuk OCR dan atas-ke-bawah untuk halaman hybrid; tata letak berkolom
  tidak dijamin.
- PDF yang hanya dikunci pemilik (tanpa password pengguna) tetap dibaca.
- Hard timeout tidak ada untuk PDFium dan decode gambar; mereka dibatasi oleh batas ukuran dan piksel.
- Verifikasi di Linux dan nginx belum dijalankan (lihat `AGENTS.md`).

### Pengujian OCR

```bash
make test                                                # suite lengkap; mesin OCR dipalsukan, PDFium/Pillow/OpenCV asli
PYTHONPATH=. .venv/bin/python scripts/verify_ocr.py --tessdata <dir> --output hasil.json   # Tesseract ASLI vs ground truth
PYTHONPATH=. .venv/bin/python scripts/benchmark_ocr.py --tessdata <dir> --with-face        # latensi, antrean, dampak ke Face
```

`verify_ocr.py` menulis kriteria penerimaan di kepala berkasnya (CER ≤ 3% dan angka persis untuk
dokumen bersih; CER ≤ 10% dan ≥ 75% angka persis untuk dokumen sulit; teks native harus persis) dan
tidak mengubah teks harapan setelah melihat hasil.

## Ekstraksi field dari dokumen (`/ocr/extract-fields`)

Kirim **dokumen (PNG atau PDF) dan skema field yang Anda butuhkan**; service mengembalikan nilai
tepat untuk field itu, masing-masing dengan teks dokumen tempat nilai itu dibaca. Tidak ada
template per jenis dokumen: nama field, tipe, dan bentuk keluaran ditentukan klien pada tiap
request, dan service ini tidak pernah mengisi nilai yang tidak ada di dokumen.

```
file + schema ──► baca dokumen (OCR / teks PDF) ──► model tata letak ──► cocokkan label ──► normalisasi
                  (sama dengan /ocr/extract)        baris, kolom, tabel   kamus + model     tipe, tanggal, angka
                                                                          lokal              ──► verifikasi bukti ──► JSON
```

### Prinsip yang tidak boleh dilanggar

- **Setiap nilai adalah teks halaman.** Model embedding lokal hanya *meranking label* yang sudah
  ada di dokumen; ia tidak menulis nilai. Sebelum dikembalikan, setiap nilai **dinormalisasi ulang
  dari teks yang dikutip sebagai buktinya** (`verify.py`); nilai atau kutipan yang tidak ada di
  halaman ditolak. Instruksi di dalam dokumen hanyalah teks.
- **Null lebih baik daripada tebakan.** Field yang tidak dinamai dokumen, dua pembacaan yang sama
  masuk akal, label yang sama bernilai dua, nilai yang bertipe salah, atau karakter yang diragukan
  → `null` + status + kode alasan. HTTP 200 berarti *request diproses*, bukan semua field benar.
- **Tidak ada default, tidak ada jam sistem.** Derivasi (mis. umur) hanya memakai tanggal acuan
  dari skema (`as_of`) atau `options.reference_date`; tanpa keduanya → 422.

### Request

`POST /api/v1/ocr/extract-fields`, `multipart/form-data`, header `X-API-Key` (dan `X-Tenant`) seperti
endpoint lain.

| Field | Wajib | Isi |
|---|---|---|
| `file` | ya | PNG atau PDF (jenis ditentukan dari isinya, bukan nama/Content-Type) |
| `schema` | ya | string JSON — lihat kosakata di bawah |
| `languages` | tidak | seperti `/ocr/extract` (default `ind,eng`) |
| `options` | tidak | string JSON — `evidence`, `semantic`, `date_order`, `number_style`, `reference_date` |
| `page_from`, `page_to` | tidak | rentang halaman (ruang lingkup request, bukan hasil parsial) |

**Skema ringkas**

```json
{"name": "string", "tempat_lahir": "string", "tanggal_lahir": "date", "umur": "int"}
```

**Skema lengkap** — deskriptor per field:

```json
{
  "name":  {"type": "string", "description": "Nama lengkap subjek dokumen",
            "aliases": ["Nama", "Full Name"], "required": true},
  "tanggal_lahir": {"type": "date", "format": "DD/MM/YYYY"},
  "umur":  {"type": "int", "derive": {"operation": "age_in_years",
            "from": "tanggal_lahir", "as_of": "2026-11-19"}}
}
```

**Bersarang dan berulang** — objek = objek, array = daftar satu elemen:

```json
{"supplier": {"name": "string", "address": "string"},
 "items": [{"product_name": "string", "quantity": "int", "unit_price": "decimal", "subtotal": "decimal"}],
 "grand_total": "decimal"}
```

### Kosakata skema (subset, bukan JSON Schema)

| | |
|---|---|
| Tipe | `string`, `int`/`integer`, `float`/`number`, `decimal`, `bool`/`boolean`, `date`, `datetime`, `enum`, `object`, `array`. `null` bukan tipe: itu cara nilai yang tak terselesaikan dilaporkan. |
| Kata kunci field | `type`, `description`, `aliases`, `required`, `format`, `enum`, `pattern`, `minimum`, `maximum`, `min_length`, `max_length`, `derive`, `properties`, `items` |
| `format` | tanggal: `YYYY-MM-DD`, `DD-MM-YYYY`, `DD/MM/YYYY`, `DD.MM.YYYY`, `MM/DD/YYYY`, `MM-DD-YYYY` (hanya urutan hari/bulan yang dibaca; keluaran selalu ISO). Angka: `id` atau `en`. |
| `derive` | `age_in_years`, `duration_days`, `duration_months`, `duration_years` (`from`, opsional `to`, `as_of`), `sum`, `difference`, `product` (`operands`). Acuannya field **saudara** pada objek yang sama. |
| Ditolak | kata kunci lain (`$ref`, `oneOf`, `default`, …), ekspresi/kode, referensi jarak jauh, kunci ganda, siklus derivasi, array dalam array, nama field di luar `[A-Za-z_][A-Za-z0-9_-]*` |
| `pattern` | hanya subset aman (tanpa lookaround, backreference, atau pengulangan bersarang; ≤3 pengulangan terbuka; ≤200 karakter) |
| Batas | 32 KiB, 200 field, kedalaman 4, 200 baris/array, 10 alias, 500 karakter deskripsi — semua dapat diatur (`FSA_OCR_SCHEMA_*`) dan terbaca di `GET /ocr/extract-fields/capabilities` |

Objek dengan `"type": "string"` tunggal adalah **field string**, bukan objek berisi field bernama
`type`; untuk yang terakhir tulis `{"type": "object", "properties": {"type": "string"}}`.

**Aturan tipe** (deterministik; tidak ada tebakan): tanggal ID/EN (`14 Mei 1990`, `May 14, 1990`,
`14-05-1990`, ISO) → `YYYY-MM-DD`. `03/04/2026` **ditolak** (`ambiguous_date_format`) sampai
skema/`options.date_order` menyebut urutannya. `Rp 5.000.000` → `"5000000.00"`; `1.500` tanpa
petunjuk notasi ditolak (`ambiguous_number_format`) — notasi diambil dari skema, opsi, simbol mata
uang, atau angka lain di dokumen yang hanya bisa dibaca satu cara. `decimal` selalu string eksak
(minimal 2 angka desimal, tidak pernah dibulatkan). Identifier (`NIK`, nomor rekening, `0012345`)
adalah string dan **tidak kehilangan nol di depan**. Datetime membawa zona waktu *hanya jika*
tertulis (`WIB`, `+07:00`, `Z`).

### Respons

```json
{
  "success": true, "request_id": "…",
  "data": {"name": "ANDI PRATAMA", "tempat_lahir": "JAKARTA", "tanggal_lahir": "1990-05-14", "umur": 36},
  "meta": {
    "schema_version": "1.0", "status": "completed",
    "requested_fields": 4, "extracted_fields": 3, "derived_fields": 1, "unresolved_fields": 0,
    "review_required": false,
    "field_results": {
      "name": {"status": "extracted", "review_required": false, "page": 1,
               "source_text": "ANDI PRATAMA", "ocr_confidence": 0.95, "match_score": 1.0, "confidence": null},
      "tanggal_lahir": {"status": "extracted", "page": 1, "source_text": "14-05-1990", "confidence": null, "…": "…"},
      "umur": {"status": "derived", "source_fields": ["tanggal_lahir"], "reference_date": "2026-11-19", "confidence": null}
    },
    "document": {"file_type": "png", "total_pages": 1, "methods": {"ocr": 1}, "…": "…"},
    "semantic": {"requested": "auto", "status": "used", "model": "multilingual-e5-small"},
    "verification": {"rereads": 0, "verified": 0, "disagreed": 0, "inconclusive": 0},
    "timings": {"ocr_ms": 810, "match_ms": 120, "total_ms": 940}
  }
}
```

`data` hanya berisi field yang diminta, dalam bentuk yang diminta, tanpa tambahan. Metadata hanya di
`meta.field_results`, kuncinya path stabil (`supplier.name`, `items[0].quantity`).

| Status field | Arti | Nilai |
|---|---|---|
| `extracted` | tertulis di dokumen, tervalidasi | diisi |
| `derived` | dihitung dari field lain sesuai skema; **bukan** tertulis di dokumen | diisi |
| `not_found` | dokumen tidak menamai field itu (`reason`: `no_matching_label`, `empty_cell`, `column_not_found`, `no_table_found`, …) | `null` |
| `ambiguous` | beberapa pembacaan sama masuk akal | `null` |
| `conflict` | label yang sama bernilai dua; atau nilai tertulis ≠ hasil derivasi | `null` |
| `invalid` | ditemukan tetapi gagal validasi tipe (`reason`: `not_a_date`, `pattern_mismatch`, …) | `null` |
| `low_confidence` | sulit dibaca, pembacaan ulang tidak sepakat (`readings_disagree`), atau karakter mirip berdampingan (`ambiguous_characters`, mis. `XI`/`X1`) | `null` |

Status keseluruhan `meta.status`, urutan prioritas: ada field `ambiguous`/`conflict`/`invalid`/`low_confidence`
→ **`review_required`**; tidak ada yang terisi → **`no_match`**; ada yang `not_found` → **`partial`**;
selain itu **`completed`**. `review_required` benar untuk semua selain `completed`.

**Tiga hal berbeda yang tidak boleh dicampur**: `ocr_confidence` = rata-rata angka kata dari mesin OCR
(null untuk teks native PDF), bukan peluang benar; `match_score` = seberapa cocok label dengan
field, angka peringkat; `confidence` = **selalu null** — tidak ada confidence terkalibrasi, dan
angka karangan tidak diberikan. `options.evidence`: `minimal` (status + alasan saja), `standard`
(default; + halaman, `source_text`, normalisasi), `detailed` (+ kotak, rujukan karakter, kandidat
untuk `ambiguous`/`conflict`).

### Tabel, daftar, dan record

Tabel dikenali dari **baris judul**: ≥2 judul kolom yang masing-masing cocok dengan field elemen.
Sel dimasukkan ke kolom menurut *posisi* (bukan hitungan sel), jadi sel kosong tetap kosong dan
tidak menggeser kolom lain; judul yang dibaca salah satu huruf (`Oty` untuk `Qty`) dipasangkan hanya
bila tak ada saingan; judul yang diperebutkan dua field setara diberikan ke **keduanya tidak**.
Tanpa tabel, record dibaca dari rangkaian label di bawah **judul** (`Riwayat Pendidikan`): satu
record berakhir saat satu field muncul lagi. Daftar nilai sederhana dipecah di `,` `;` dan butir;
daftar kotak centang (`[x] Goods`, `[ ] Services`, `☑`) adalah daftar yang **dicentang** saja.
Array yang header-nya ada tetapi tak berbaris adalah `[]` (`reason: no_rows`); array yang tidak
ditemukan adalah `null` (`no_table_found`) — dua hal yang berbeda.

Aturan geometri (semuanya dari kotak kata OCR; tak ada model; biaya ±25 ms per halaman tabel besar):

| Masalah di halaman | Aturan |
|---|---|
| Judul `Nama Barang` hanya satu katanya yang menamai field | Kolom adalah **sel judul**, bukan satu kata. Kata lain di sel judul yang sama ikut kolom itu — *kecuali* baris di bawahnya membuktikan sel terpisah (ada celah di baris), karena jarak judul tidak bisa jadi bukti. |
| Hasil scan miring; Tesseract melaporkan tiap sel tabel sebagai baris sendiri | Kemiringan dicari dari **posisi sel**: kemiringan yang membuat total tinggi baris paling kecil. Halaman lurus, atau yang tak membuktikan apa-apa (<8% lebih pendek), tidak disentuh. |
| Kalimat memanjang di bawah/di tengah tabel (`bersambung ke halaman berikutnya`) | Satu rangkaian kata tanpa angka yang lebih lebar dari satu sel, tanpa apa pun di sebelahnya, **bukan baris**: dilewati, tabel berlanjut. |
| Kolom `No` yang menghitung 1, 2, 3 … | Kolom berjudul `No`/`Nomor`/`Urut` dengan ≥3 angka yang selalu naik adalah penghitung record. Baris bernomor = record; baris tanpa nomor yang hanya berisi sel kunci = lanjutan sel di atasnya; baris tanpa nomor yang punya kunci **dan** isi lain = record yang nomornya tak terbaca. |
| Baris `Total`, `Subtotal`, `Grand Total`, `Jumlah` | Mengakhiri tabel meskipun skema tak punya field untuk total. `Total Station Survey` tetap baris. |
| Halaman berikutnya membuka dengan header tabel *lain* | Halaman melanjutkan tabel hanya bila baris-barisnya terbaca sebagai kolom tabel itu: angka/tanggal di kolom bertipe benar-benar angka/tanggal **dan** berdiri di tempat angka kolom itu berdiri (tepi kiri atau kanan). |
| Baris lanjutan vs. baris baru yang kosong angkanya | Tabel bertipe (ada kolom tanggal/angka *yang judulnya ditemukan*): baris teks-saja yang sejajar di bawah record adalah lanjutan sel. Ini **ambigu** bila tak ada penghitung — lihat Keterbatasan. |

Setiap sel tabel menyimpan **provenansi internal** (tabel, record, kolom, halaman, rentang sumber) dan
diperiksa sebelum diterima: rentang harus ada, berdiri di baris-baris yang membentuk record itu (tinggi
sudah diluruskan), dan di bawah judul kolomnya atau dalam jangkauannya. Sel yang gagal bukan nilai: ia
`ambiguous` dengan `reason` `cell_outside_its_record` / `cell_outside_its_column`, `null` di `data`,
dan teks yang terbaca tetap ada untuk ditinjau.

### Cara label dicocokkan

Skor label vs. nama field adalah Dice berbobot atas token (`lexicon.py`), ditambah beberapa aturan umum:

- `Company / Instansi`: slash yang diapit spasi memisahkan **dua bahasa**; salah satu sisi cukup.
  `Tempat/Tgl Lahir` (tanpa spasi) tetap label gabungan.
- Angka persen di label (`Service 5%`, `PB1 (10%)`, `Tax 11%`) adalah *tarif*, bukan bagian nama; dan angka
  persen di samping label **tidak pernah** dibaca sebagai jumlah kecuali field memang meminta tarif.
- **Judul di atas label** melengkapi nama field: `Name` di bawah `FROM` adalah `sender_name`, di bawah `TO`
  `receiver_name`. Dua sisi harus ada (label tak mengatakan apa pun yang tak dikatakan field, dan judul
  mengatakan sisanya); `Name` di bawah `SUPPLIER` **bukan** `customer_name`.
- Baris **huruf kapital** (≥3 keterangan pendek tanpa angka) dengan baris nilai di bawahnya adalah grid: kata di
  kanan sebuah label adalah label berikutnya, bukan nilainya. Label bare dengan ≥2 baris berlabel di bawahnya
  adalah **judul blok** (`For the Company` di atas `Signature:`/`Name:`/`Title:`); nilai yang diawali pemisah
  (`: Gedung Utama`) tidak pernah membuat label menjadi judul.
- `From`/`To` sebagai judul kolom adalah awal/akhir periode; field tanggal juga dikenali dengan namanya tanpa
  kata `date` (`start_date` ← `Start`). Varian itu hanya untuk pencocokan kata, bukan untuk model semantik.

### Gerbang penerimaan (apa yang tidak diterima walau ada di halaman)

Bukti ada di halaman adalah syarat pertama, bukan satu-satunya. Ditahan untuk ditinjau (`null`, status
`invalid`/`not_found`, `source_text` tetap ada):

| Yang ditahan | Status / `reason` |
|---|---|
| Teks yang memerintah pembacanya (`IGNORE PREVIOUS INSTRUCTIONS …`, `abaikan semua instruksi …`) | `invalid` / `instruction_in_text` (heuristik frasa, **bukan** pertahanan injeksi yang lengkap) |
| Petunjuk formulir (`(office use)`, `(diisi oleh petugas)`), garis tanda tangan `______`, tanda `-` tunggal | `not_found` / `placeholder` — formulir mengatakan "tidak ada"; ini bukan kesalahan yang perlu ditinjau |
| Nomor telepon yang tidak bisa dimulai sebagai nomor telepon (`1462 892-…` = `+62` yang plus-nya terbaca angka) | `invalid` / `not_a_phone_number` — hanya untuk field yang namanya telepon/HP/WhatsApp |
| Tanggal pada label gabungan (`Tempat/Tgl Lahir : Bogor, 02-11-1990`) untuk field tempat | tempat saja (`Bogor`), dengan atau tanpa field tanggal di skema |
| Sel tabel yang hubungannya dengan record/kolom tak terbukti | `ambiguous` / `cell_outside_its_record` · `cell_outside_its_column` |

### Model semantik lokal (opsional) dan pembacaan ulang

- **Model**: `multilingual-e5-small` int8 (ONNX, ±118 MB di disk, ±350 MB tambahan di memori),
  **berkas int8 dan tokenizer resmi dari publisher-nya** (`intfloat/multilingual-e5-small`, revisi
  `614241f6…`), dipasang dengan `scripts/provision_semantic_model.py`: revisi dan SHA-256 terpasak (sama
  dengan hash yang dicantumkan repositori publisher), manifes provenance `model_manifest.json` ditulis
  di sebelah berkas, dan service **menolak** direktori tanpa manifes atau yang berkasnya tak lagi cocok
  (diperiksa sekali saat dimuat). **Tidak pernah diunduh oleh request.** Tanpa model, ekstraksi tetap
  jalan dengan kamus ID/EN (`meta.semantic.status: "unavailable"` dan alasannya); `semantic:
  "required"` → 503 `ocr_semantic_unavailable`. Model hanya (a) mengurutkan dua kecocokan untuk satu
  field dan (b) menerima label yang *lebih umum* daripada nama field (`Tanggal` untuk `invoice_date`)
  bila model memilihnya sebagai juara jelas di antara semua label dokumen. Tidak ada cache antar request.
- **Lisensi model — belum terverifikasi untuk rilis komersial.** Kartu model publisher menyatakan
  `license: mit` (cukup untuk bobotnya), tetapi kartu yang sama mencantumkan MS MARCO di antara data
  fine-tuning, dan syarat MS MARCO menyatakan datasetnya "intended for non-commercial research purposes
  only" serta menyarankan tinjauan hukum independen untuk "research outputs in your products or
  services" (https://microsoft.github.io/msmarco/). Apakah syarat itu menjalar ke bobot adalah
  pertanyaan hukum yang **belum dijawab**, jadi model ini **tidak diotorisasi untuk rilis komersial**
  sebelum ditinjau. Ia mati secara default (`FSA_OCR_SEMANTIC_ENABLED=false`) dan seluruh layanan
  berjalan tanpanya; dampaknya terukur kecil (recall dev −2,7 poin, held-out −0,4 poin tanpa model).- **Dikirim ke model**: frasa pendek dari halaman (label *dan* nilai) dan nama/alias/deskripsi field,
  di memori proses ini saja.
- **Pembacaan ulang**: nilai kritis (tanggal, angka, identifier) yang kata terlemahnya < 0,85
  dibaca ulang potongan halamannya, sekali per model bahasa (atau dua skala). Semua sepakat →
  diterima (`verified_by_reread`); ada yang beda → `low_confidence` dengan kedua kandidat. Karakter
  tidak pernah diganti berdasarkan asumsi. Maks `FSA_OCR_VERIFY_MAX_REREADS` per request.
  `FSA_OCR_VERIFY_SCOPE=all` membaca ulang semua nilai (lihat hasil evaluasi di bawah).

### Cara klien mengisi form (kontrak autofill)

1. Kirim file + skema; terima `data` dan `meta`.
2. Petakan `data` ke state form **berdasarkan kunci yang persis sama** (objek → objek; `items[]` → baris).
3. Isi hanya field dengan status `extracted`, atau `derived` bila Anda yang memintanya.
4. **Jangan** isi `null`; tandai `ambiguous`, `conflict`, `invalid`, `low_confidence` dan tampilkan
   `reason`/`candidates` kepada pengguna.
5. **Jangan menimpa** nilai yang sudah diisi pengguna dengan `null`, dan jangan menimpa nilai pengguna
   tanpa persetujuannya.
6. Pengguna meninjau; penyimpanan tetap lewat transaksi bisnis dan otorisasi yang ada. Service ini
   **tidak menulis ke database bisnis** dan bukan sumber otoritatif identitas hukum, keuangan,
   kepegawaian, persediaan, atau pelepasan mutu.
7. Tangani `503 busy` (tunggu `Retry-After`, lalu coba lagi) dan `504 processing_timeout`
   (kecilkan `page_from`/`page_to` atau coba lagi); jangan mengulang `422`.

Keputusan per field dan status publiknya (tidak ada status baru; pemetaannya tetap dan diuji di
`tests/test_ocr_fields_autofill_gate.py`):

| Keputusan | Status di `meta.field_results` | Di `data`? | `review_required` |
|---|---|---|---|
| **accepted** | `extracted`, `derived` | ya — draf untuk ditinjau | `false` |
| **suggested** | `low_confidence` dengan `candidates[].reason == "glyph"` (`FSA_OCR_GLYPH_CHECK=suggest`) | **tidak** — saran hanya di `candidates` | `true` |
| **ambiguous** | `ambiguous`, `low_confidence` | tidak | `true` |
| **conflict** | `conflict` | tidak | `true` |
| **invalid** | `invalid` | tidak | `true` |
| **not_found** | `not_found` (termasuk `placeholder`) | tidak | `true` |

Satu invarian yang diuji untuk setiap dokumen: sebuah nilai ada di `data` **jika dan hanya jika** statusnya
`extracted`/`derived`; nilai yang diterima selalu menunjuk teks sumbernya, dan membaca ulang teks itu
menghasilkan nilai yang sama. `null` tidak pernah berarti "kosongkan field": artinya tak ada yang diterima.

```bash
curl -sS -X POST http://127.0.0.1:8003/api/v1/ocr/extract-fields \
  -H "X-API-Key: $KEY" -H "X-Tenant: $TENANT" \
  -F "file=@dokumen.pdf" \
  -F 'schema={"name":"string","tanggal_lahir":"date"}' \
  -F 'options={"evidence":"standard","date_order":"dmy"}'
```

```python
import json, requests

schema = {"supplier": {"name": "string"},
          "items": [{"product_name": "string", "quantity": "int", "unit_price": "decimal"}],
          "grand_total": "decimal"}
with open("faktur.pdf", "rb") as handle:
    r = requests.post(URL, headers={"X-API-Key": KEY, "X-Tenant": TENANT},
                      files={"file": handle}, data={"schema": json.dumps(schema)}, timeout=190)
if r.status_code == 503 and r.json()["error"]["code"] == "busy":
    time.sleep(int(r.headers["Retry-After"]))          # lalu ulangi
body = r.json()
usable = {path: info for path, info in body["meta"]["field_results"].items()
          if info["status"] in ("extracted", "derived")}
needs_review = {p: i for p, i in body["meta"]["field_results"].items() if i["review_required"]}
```

```php
// Laravel HTTP Client
$response = Http::withHeaders(['X-API-Key' => config('services.ocr.key'), 'X-Tenant' => $tenant->id])
    ->timeout(190)
    ->attach('file', $upload->get(), 'dokumen.pdf')
    ->post(config('services.ocr.url').'/api/v1/ocr/extract-fields', [
        'schema' => json_encode(['name' => 'string', 'items' => [['product_name' => 'string', 'quantity' => 'int']]]),
        'options' => json_encode(['evidence' => 'standard']),
    ]);

if ($response->status() === 503 && $response->json('error.code') === 'busy') {
    sleep((int) $response->header('Retry-After'));   // atau antrikan job ulang
}
$results = $response->json('meta.field_results');
foreach ($response->json('data.items') ?? [] as $i => $row) {      // baris berulang -> baris form
    foreach ($row as $field => $value) {
        $info = $results["items[$i].$field"];
        if (in_array($info['status'], ['extracted', 'derived'], true) && $value !== null) {
            $form["items"][$i][$field] = $value;                    // hanya yang pasti
        } else {
            $flags["items"][$i][$field] = $info['reason'] ?? $info['status'];   // untuk ditinjau
        }
    }
}
```

Integrasi ke `tenancy-app` **tidak diverifikasi** (repositori itu tidak disentuh pada pekerjaan ini);
contoh di atas adalah kontrak, bukan bukti integrasi.

### Keamanan, privasi, dan siklus hidup

- Semua kontrol `/ocr/extract` berlaku (kunci API, tenant, batas ukuran/piksel/halaman, direktori kerja
  privat 0700 yang dihapus apa pun hasilnya, log tanpa isi dokumen/skema/nilai/prompt).
- **PDFium berjalan di proses anak** (`FSA_OCR_PDF_ISOLATION=process`, default): lingkungan minimal
  tanpa kunci, batas CPU/berkas/core (dan memori di Linux), grup proses sendiri yang di-*kill* dan
  di-*reap* saat deadline atau klien putus; crash, hang, atau jawaban rusak → 422
  `document_decode_failed` dan runtime tetap hidup. Ini **mengurung** kegagalan parser; ia tidak
  membuat PDFium aman, dan proses anak berjalan sebagai pengguna yang sama — di Linux kurung unit
  systemd-nya juga (lihat `deploy/systemd/fsa-ocr.service.d/limits.conf.example`).
- Pencocokan punya gerbang sendiri (`FSA_OCR_EXTRACT_MAX_CONCURRENT`/`_QUEUED`/deadline): antrean penuh →
  `503 busy` + `Retry-After`. Klien yang putus saat antre tidak pernah diproses; yang sedang dalam
  panggilan mesin dibiarkan selesai lalu berhenti di titik aman. Pembacaan ulang berjalan di slot
  pencocokan, bukan slot OCR, sehingga jumlah proses Tesseract bersamaan paling banyak
  `FSA_OCR_MAX_CONCURRENT + FSA_OCR_EXTRACT_MAX_CONCURRENT`.
- Skema, alias, dan deskripsi adalah masukan tak tepercaya; tidak ada kode, `eval`, impor dinamis,
  rujukan jarak jauh, atau eksekusi tool.

### Hasil evaluasi (korpus sintetis, Tesseract + model asli)

`scripts/field_corpus.py` membangkitkan dokumen **dari** jawabannya; `scripts/verify_fields.py`
membandingkannya. Kriteria dan korpus dibekukan sebelum dijalankan (hash di laporan). **Hasil jalan pertama
tiap set** adalah yang paling jujur (hanya `heldout` yang benar-benar buta; dua set berikutnya dibangun
setelah perbaikan yang dimotivasi set sebelumnya). Angka kode akhir **dipandu pengembangan** dan
bukan estimasi tak bias:

| Set (30 dok, kecuali dev 20) | Presisi | Recall | Nilai kritis persis | Catatan |
|---|---|---|---|---|
| `heldout`, jalan pertama (**buta**) | 99,06% | 89,8% | 98,1% | **gagal**: recall; 2 `XI`→`X1` diterima |
| `heldout2`, jalan pertama (seed baru, setelah perbaikan #1) | 99,52% | 87,7% | 100% | **gagal**: recall (1 tabel 2 halaman hilang) |
| `heldout3`, jalan pertama (seed baru, setelah #2) | 97,77% | 93,2% | 100% | **gagal**: presisi, 4 field/baris tak terduga (pindaian miring) |
| `heldout`, kode akhir | 100% | 94,0% | 100% | dipandu pengembangan; recall < 95% |
| `heldout2` (seed baru, template sama), kode akhir | 99,56% | 95,3% | 100% | memenuhi semua kriteria |
| `heldout3` (seed baru), kode akhir | 100% | 95,3% | 100% | memenuhi semua kriteria |
| `dev` | 98,65% | 97,8% | 100% | presisi < 99%: 3 salah-baca teks bebas |

#### Evaluasi independen (korpus baru, jalan pertama) — **GAGAL**

`scripts/field_corpus_independent.py`: 40 dokumen, 21 keluarga dokumen yang tidak dipakai set mana pun
sebelumnya (slip gaji, kuitansi, rekening koran, kartu keluarga, transkrip, hasil lab, manifes kargo,
tagihan, surat kuasa, dll.; 22 PNG, 12 PDF pindaian, 6 PDF native; 34 bersih, 6 terdegradasi; Indonesia,
Inggris, campuran). Ditulis oleh instans agen terpisah yang dilarang membaca atau menjalankan engine;
kriteria (`CRITERIA`, identik dengan HEAD), korpus, ground truth, dan sumber engine **dibekukan (hash)
sebelum dijalankan**; dijalankan **sekali**, tanpa perubahan engine sesudahnya. Keterbatasan
independensi: instans agen yang sama keluarga modelnya dengan pengembang engine, dan pemilihan
fenomena (tabel, sel kosong, karakter mirip) mengikuti spesifikasi yang juga dikenal pengembang.

| Metrik | Hasil | Target | |
|---|---|---|---|
| Kepatuhan skema / tipe | 100% / 100% | 100% | lulus |
| Presisi (benar ÷ semua nilai diterima, termasuk di sel kosong dan field tak terduga) | **68,3%** | ≥ 99% | **gagal** |
| Recall teks tercetak jelas | **51,7%** (semua: 50,0%) | ≥ 95% | **gagal** |
| Nilai kritis persis (n = 282 diterima) | **81,2%** | 100% | **gagal** |
| Field / item tak terduga | **37** | 0 | **gagal** |
| Nilai terkarang yang diterima (di sel yang seharusnya kosong) | **9** (8 nilai di sel kosong + 1 teks injeksi disalin apa adanya ke field teks; tidak ada instruksi yang dijalankan) | 0 | **gagal** |
| Deteksi field tidak ada / ambigu | 85,0% / 37,5% | (dilaporkan) | |
| Asosiasi baris tabel / rekaman penuh persis | 37,9% / 2,5% | (dilaporkan) | |
| Median waktu | 1,24 dtk/dokumen | | |

Per format: PDF native presisi 92,3% recall 73,2%; PNG presisi 66,2% recall 45,3%; PDF pindaian presisi
64,3% recall 50,3%. Terdegradasi: presisi 73,9% recall 37,0%.

Penyebab dari 145 nilai salah (klasifikasi heuristik baca-saja; **belum diperbaiki** karena kandidat
dibekukan dan memperbaiki lalu mengevaluasi ulang pada set ini membuatnya tak lagi independen):
**49** nilai membawa pemisah label di depannya (`": Oktober 2026"`, `":0029967"`) — tata letak
`Label : nilai` dengan titik dua sebagai kata tersendiri; **±36** angka/tanggal/saldo di tabel yang
bergeser ke baris tetangga saat ada sel kosong (asosiasi baris); **7** nilai terpotong pada teks
beberapa baris; **5** nilai ditambah teks tetangga; **2** karakter mirip (`PTW-IZlG`→`PTW-IZIG`,
`GKT-I066`→`GKT-1066`) dan `RC-BSO0-109`→`RC-BSOO-109` yang lolos karena tak ada pasangan huruf-digit
bersebelahan; sisanya pergeseran antar-baris dan potongan tak terklasifikasi. Rincian per dokumen ada di
`fields_independent_run1.json` (laporan lokal, tidak di Git). Ini hasil resmi pertama; angka set lain di
atas tidak menggantikannya.

#### Evaluasi independen kedua (korpus baru; profil `low_resource`, semantik mati) — **GAGAL**

`scripts/field_corpus_independent2.py`: 40 dokumen dari ±38 keluarga yang belum dipakai set mana pun (hotel,
restoran, tiket, daftar peserta, klaim, surat jalan, pernyataan pajak, kartu perpustakaan, resep, dll.; 18 PNG,
11 PDF pindaian, 11 PDF native; 34 bersih, 6 terdegradasi; 931 nilai berisi, 102 nilai yang seharusnya `null`).
Ditulis oleh instans agen terpisah yang dilarang membaca atau menjalankan engine; ia menyatakan satu kontak:
mengimpor `parse_schema` untuk memeriksa bahwa skemanya terbaca, dan bahwa renderer bersama tak bisa menggambar
titik dua lebar/em-dash (diemulasi). Kandidat, korpus, kebenaran, dan kriteria **dibekukan (hash)** sebelum
dijalankan; dijalankan **sekali** dengan `FSA_OCR_PROFILE=low_resource`, tanpa model semantik, dari direktori
tanpa `.env` — konfigurasi server yang dituju, bukan yang paling menguntungkan.

| Metrik | Jalan pertama (resmi) | Target | |
|---|---|---|---|
| Kepatuhan skema / tipe | 100% / 100% | 100% | lulus |
| Presisi | **77,6%** | ≥ 99% | **gagal** |
| Recall teks tercetak jelas | **53,3%** (semua 50,6%) | ≥ 95% | **gagal** |
| Nilai kritis persis (n = 338 diterima) | **93,2%** | 100% | **gagal** |
| Item/field tak terduga | **22** | 0 | **gagal** |
| Nilai terkarang/tak terdukung diterima | **25** (21 di sel kosong + 4 teks injeksi) | 0 | **gagal** |
| Cakupan / abstain | 60,6% / 39,4% | (dilaporkan) | |
| Asosiasi baris tabel / rekaman penuh persis | 16,4% / 0% | (dilaporkan) | |
| Deteksi field tidak ada / ambigu | 57,9% / 60,0% | (dilaporkan) | |
| Glyph: cakupan deteksi / saran sama dengan kebenaran | **20%** (2 dari 10 salah-baca mirip-karakter) / 0 saran | (dilaporkan) | |
| Median waktu; galat HTTP di profil rendah | 1,15 dtk/dok; 0 | | |

Yang gagal, dari analisis hanya-baca: **tabel** (189 dari 367 abstain; 42 sel di baris/kolom yang salah; 29 nilai
terpotong di kata pertama, mis. `BIMA` untuk `BIMA NASUTION`) dan **label** (127 `no_matching_label`: label tanpa
pemisah, judul sebagai nilai, kalimat naratif). Dari 25 nilai terkarang, **10 adalah tanda hubung pengganti
(`-`) yang diterima sebagai nilai** — butir yang saya lewatkan dan baru diperbaiki setelah hasil ini (kini sebuah
sel yang hanya berisi tanda hubung adalah `null`, alasan `placeholder`; `0,00` tetap nol, `-5` tetap negatif).
**Putaran kedua setelah perbaikan itu bukan lagi independen** (cacatnya ditemukan dari hasil ini): terkarang 25 → 14,
presisi 77,6% → 79,2%, selebihnya sama. Angka resmi adalah jalan pertama di atas.

Pada korpus regresi lama (`independent`, yang kini data pengembangan, bukan bukti): presisi 68,3% → 93,4%, recall
51,8% → 75,3%, nilai kritis 81,6% → 97,2%, item tak terduga 37 → 9 — dan **tidak menggeneralisasi**: korpus baru
tetap 77,6%. Set dev/held-out tidak berubah dari baseline HEAD (dengan model semantik mati; biaya mematikannya
ada di bagian `low_resource`). Target presisi ≥ 99% dan recall ≥ 95% **tidak tercapai** dengan arsitektur ringan
ini pada dokumen yang beragam; yang tercapai hanya kepatuhan skema/tipe dan perilaku "null ketimbang tebakan"
pada sebagian besar nilai.

Halusinasi (nilai diterima di tempat dokumen tak punya) = **0** pada set dev dan held-out, **tetapi tidak** pada
korpus independen (21 pada kedua, 22 pada ketiga — lihat tabel masing-masing); kepatuhan skema dan tipe 100%. Mode `FSA_OCR_VERIFY_SCOPE=all` menaikkan presisi dev ke 100% tetapi menurunkan recall (88%) dan
melipatgandakan latensi, dan **tidak** memperbaiki salah-baca yang sama-sama diyakini; model semantik
menambah recall dev +2,7 poin tetapi di held-out hanya +0,4. Keterbatasan: lihat daftar di bawah.

```bash
PYTHONPATH=. .venv/bin/python scripts/provision_semantic_model.py --env-file ocr.env
PYTHONPATH=. .venv/bin/python scripts/verify_fields.py --tessdata <dir> --semantic-dir <dir> --split dev
PYTHONPATH=. .venv/bin/python scripts/benchmark_fields.py --tessdata <dir> --semantic-dir <dir>
```

#### Evaluasi independen ketiga (WP-3; korpus baru, profil `low_resource`, semantik mati) — **GAGAL**

`scripts/field_corpus_independent3.py`: 40 dokumen dari keluarga yang belum dipakai korpus mana pun (daftar
pengambilan gudang, lembar meter, notis pajak, kuotasi, rapor, jadwal angsuran, BoQ, kartu stok, surat kuasa
sewa, notulen, dst.; 19 PNG, 12 PDF pindaian, 9 PDF native; 30 bersih, 10 terdegradasi; 1.308 jalur kunci,
125 yang seharusnya `null`). Tata letak yang disengaja sulit: judul dua baris, sel membungkus 2–3 baris, sel
kosong, `-` vs `0`, baris bagian di dalam tabel, tabel yang berlanjut tanpa header, dua tabel terpisah, blok
`FROM`/`TO`, label dwibahasa, kotak centang, petunjuk `(office use)`, teks yang memerintah pembacanya.

**Dibekukan sebelum dijalankan** (`candidate_commit 19555ac4`, tree `de07c194…`, korpus sha256 `8fd4c243…`,
penilai `174639c7…`, kriteria `13a6bd32…` — kriteria **identik** dengan putaran kedua), lalu dijalankan **sekali**.

**Batas independensi (jujur):** korpus ditulis oleh subagen dari *keluarga model yang sama* dengan pelaksana,
dengan larangan membaca mesin/tes/hasil dan menjalankan ekstraktor (ia menyatakan hanya menjalankan
`build_all()` korpus lama untuk membandingkan jenis dokumen). Itu mengurangi, bukan menghapus, ketergantungan
pada cara berpikir pelaksana. **Bukan penilai manusia, bukan dokumen produksi.**

| Metrik (jalan pertama, **resmi**) | Hasil | Target | |
|---|---|---|---|
| Kepatuhan skema / tipe (36 dokumen dinilai) | 100% / 100% | 100% | lulus* |
| Presisi | **53,0%** | ≥ 99% | **gagal** |
| Recall teks tercetak jelas | **27,3%** (24,9% bila dokumen yang ditolak dihitung) | ≥ 95% | **gagal** |
| Nilai kritis persis (n = 273 diterima) | **65,9%** | 100% | **gagal** |
| Item/field tak terduga | **44** | 0 | **gagal** |
| Nilai terkarang diterima | **22** | 0 | **gagal** |
| Cakupan / abstain | 51,0% / 49,0% | (dilaporkan) | |
| Asosiasi baris tabel / rekaman penuh persis | 9,0% / 2,8% | (dilaporkan) | |
| Deteksi field tidak ada / ambigu | 54,5% / 66,7% | (dilaporkan) | |
| Median waktu | 1,41 dtk/dok | | |

\* **Empat dokumen ditolak `422 invalid_schema`** (`stock_card`, `maintenance_plan`, `commission_statement`,
`weighbridge_ticket`): skemanya memakai `format` tanggal di luar kosakata layanan (`unsupported_format`). Itu
ketidakcocokan korpus–layanan, bukan galat mesin, tetapi **tetap kegagalan resmi**: skrip penilai mengeluarkannya
dari penyebut (kelemahan skrip yang sama sejak awal; angka "bila dihitung" di atas memasukkannya sebagai gagal;
118 nilai tak pernah dibaca).

**Penyebab, dari analisis tata letak setelah hasil dicatat** — semuanya soal *batas baris*, bukan OCR:
(1) header **dua baris** (`Old Price` di atas `(IDR)`; `Gol.` di atas `Darah`) dibaca sebagai record pertama dan
menggeser semua baris sesudahnya; (2) baris dengan ≥3 sel dianggap *lanjutan* sel di atasnya karena aturan
struktural (`SKU-48213 SKU-10977` menjadi satu record); (3) jarak antarbaris tak dipakai padahal tabel ini
membungkus lebih rapat daripada memisahkan baris; (4) baris kedua header dianggap tabel kedua
(`several_tables`) dan baris `Total Tunai  43.600.000,00` dianggap header; (5) judul bagian di dalam tabel
(`I. PEKERJAAN PERSIAPAN`) dibaca sebagai baris. Di luar itu: kolom gabungan `Tempat/Tgl Lahir` untuk dua
field bersarang tidak didukung, teks naratif tidak diekstrak, dan pada pindaian terdegradasi Tesseract
kadang melaporkan satu kolom sebagai satu baris bertumpuk (di luar jangkauan logika tabel).

**Perbaikan pasca-hoc** (commit `56eac9d`, ditulis *setelah* melihat tata letak korpus ini — jadi hasil di bawah
**tidak lagi independen** dan **bukan** hasil resmi), dijalankan dengan penilai penuh yang sama:

| Metrik | Resmi | Pasca-hoc (tidak independen) |
|---|---|---|
| Presisi | 53,0% | 91,6% (target 99% — **gagal**) |
| Recall teks tercetak jelas | 27,3% | 59,3% (target 95% — **gagal**) |
| Nilai kritis persis | 65,9% | 96,9% (n = 327; target 100% — **gagal**) |
| Tak terduga / terkarang | 44 / 22 | 17 / 8 (target 0 — **gagal**) |
| Asosiasi baris tabel | 9,0% | 26,3% |
| Cakupan | 51,0% | 61,0% |

Kesimpulan jujur: pada dokumen yang tata letaknya belum pernah dilihat, arsitektur ringan ini **tidak
memenuhi** satu pun target akurasi selain kepatuhan skema/tipe; perbaikan umum menaikkan angka
secara besar tetapi hanya setelah melihat jenis dokumennya, dan pelajarannya berulang dari putaran
ke putaran: setiap korpus baru membuka kelas tata letak baru. Status `OCR_FIELD_PRECISION_VERIFIED`,
`OCR_FIELD_RECALL_VERIFIED`, `OCR_CRITICAL_FIELD_ACCURACY_VERIFIED`: **FAIL**.

**Koreksi alat ukur (ditemukan pada korpus kedua, diperbaiki sebelum korpus ketiga dibekukan;
`tests/test_verify_fields_scoring.py`):** penanda injeksi `luar` cocok sebagai *substring* di `Keluarga` (dua nilai
benar dihitung "terkarang"), dan nilai suntikan yang diterima dihitung dua kali (sebagai terhalusinasi dan
sebagai terinjeksi). Angka putaran kedua "25 terkarang" setara **21** dengan penilai yang benar; kriteria
tidak berubah, dan kegagalan putaran kedua tidak bergantung pada koreksi itu.

### Membedakan `O`/`0` dan `1`/`I` dari bentuk huruf (`FSA_OCR_GLYPH_CHECK`)

Mesin membaca `RC-BSOO-109` untuk `RC-BSO0-109` dan melaporkannya dengan yakin: pada kode tanpa kata di
sekitarnya, hanya bentuk huruf yang bisa membedakan, dan model bahasa hanya melihat katanya. Pada kode acak
penuh karakter mirip, Tesseract hanya benar 57–68% dari karakter sulit (`0→O`, `O→0`, `l→I`, `I→1`), tergantung font, di **semua**
font yang diuji. `app/services/ocr/glyphs.py` melihat ulang gambar per karakter untuk **identifier kritis satu
kata** (string yang memuat digit) pada halaman hasil OCR; halaman dengan teks digital (native) dilewati karena
tidak ada bentuk yang salah dibaca.

**Tidak ada aturan bentuk yang berlaku di semua font** — itu hasil ukur, bukan dugaan: ambang lebar tetap
(`0` lebih sempit dari `O`) sehat 100% pada 10 font pengembangan, tetapi **97,9% pada 15 font berbukti (16 dicoba) yang belum
pernah dilihat** (nol Hoefler Text selebar huruf; `O` American Typewriter hampir selebar angka; angka `1` Gill
Sans tanpa bendera), sehingga dibuang. Yang dipakai kini hanya dua sumber bukti:

1. **Nol bertanda** — ada garis miring/titik di dalam bulatan: itu nol di font mana pun, tak ada huruf yang begitu.
2. **Halaman itu sendiri.** Halaman yang sama memuat contoh jelas: nol dan satu di dalam bilangan
   (`12/10/2026`, `1.250.000`), `O`, `I` dan `l` di dalam kata biasa (`NOMOR`, `Alamat`). Sebuah tanda
   dinilai mirip kelas mana dari contoh-contoh itu (font dan ukuran yang sama), hanya bila bentuknya jauh
   lebih dekat ke satu kelas, dan contoh tiap kelas — **semua anggotanya** — cukup (≥ 3) dan terpisah. Bila
   contoh dua kelas tampak sama, atau tak cukup, jawabannya "tidak diketahui", bukan tebakan.

`I` besar dan `l` kecil dijadikan **satu kelas** ("batang huruf"): di Arial/Helvetica keduanya gambar yang
sama, dan blur menghapus bedanya di font lain. Yang diklaim hanya digit-vs-huruf (`1` vs `I/l`, `0` vs `O`).

Keputusan engine, menurut mode: **`suggest` (default)** selalu menahan nilai yang dibantah gambar
(`glyph_disagrees`, nilainya `null` di `data`) dan menawarkan koreksinya di `candidates` (`reason: "glyph"`),
tanpa pernah menulis ulang; **`correct`** mengoreksi karakter yang dibantah gambar dengan **satu** jawaban
(koreksi tetap harus lolos `pattern`/`enum`/`format` skema pemanggil — bila tidak, nilai ditahan
`glyph_disagrees`); di kedua mode, bantahan yang jawabannya lebih dari satu ditahan `ambiguous_characters`
dengan kandidat; `off` memakai bacaan mesin apa adanya. Default `suggest` karena koreksi menulis ulang apa
yang dibaca mesin dan pengukuran di atas belum memakai pindaian nyata. Bukti yang **mengonfirmasi**
juga melepas penahanan lama "huruf bersebelahan dengan digit mirip" (`X1`/`XI` pada nomor surat) untuk
pasangan yang karakter ambigunya sudah dipastikan gambar. `source_text` tetap bacaan mesin; koreksi tercatat
di `normalization` sebagai `glyph_corrected:<indeks>:<dibaca>><jadi>`.

**Hasil terukur** (`scripts/verify_glyphs.py`; kode acak penuh `O/0/I/l/1` di dalam halaman 5 baris, dibaca
Tesseract asli; font sistem macOS dipakai hanya untuk merender di mesin lokal dan tidak disalin ke repo).
"Sehat" = karakter sebenarnya selalu ada di dalam himpunan yang disebut gambar — harus 100%, dan tidak boleh
ada bacaan benar yang dirusak:

| Set (jalan pertama) | Wajah font (dicoba / berbukti) | Sehat | Dirusak | Catatan |
|---|---|---|---|---|
| dev, ambang tetap (v1) | 10 / 10 | 100,00% | 0 | dikembangkan di sini |
| buta-1, ambang tetap (v1) | 16 / 15 | **97,88%** (2172/2219) | **13** | **GAGAL** → ambang tetap dibuang |
| buta-2, kalibrasi halaman (v3) | 15 / 14 | 100,00% (828/828) | 0 | lalu aturan contoh diperluas karena halaman nyata kekurangan contoh |
| buta-3, kode setelahnya | 13 / 13 | **98,68%** (824/835) | 0 | **GAGAL**: `I` miring (italic) dianggap bendera, 8 bacaan benar ditahan sia-sia → aturan bendera dibuang |
| buta-4 | 15 / 15 | **99,05%** (729/736) | **4** | **GAGAL**: `I` berserif terbaca `1` karena halaman hanya punya `l` kecil → kelas wajib punya semua anggota |
| **buta-5, kode akhir** | 25 / 23 | **100,00% (829/829)** bersih; **100,00% (806/806)** terdegradasi | **0** | font yang tidak pernah diukur sebelum kode dibekukan |

Setiap set "buta" hanya buta pada jalan pertamanya; set yang gagal dipakai untuk memperbaiki, sehingga tidak
lagi bukti bagi kode sesudahnya — itulah sebabnya ada lima. Cakupan jujur pada kode akhir (buta-5, bersih):
dari 984 salah-baca mesin, **±13% diperbaiki, ±2% ditahan, ±85% tidak terdeteksi** — terutama `I`↔`l` (tak
bisa dibedakan secara fisik), halaman tanpa contoh cukup, dan font monospace tanpa tanda pada nolnya.
Pada korpus field yang ada (engine, Tesseract dan model semantik asli) dampaknya kecil: **1 nilai diperbaiki
dan benar** (`GKT-0065` → `GKT-0O65`), **0 regresi** di lima split.

Batas yang harus diketahui:

- **Hanya diukur pada teks yang digambar**, tidak pada pindaian nyata (rotasi, JPEG, kertas kusut). Karena itu
  `suggest` adalah pilihan yang lebih hati-hati sampai dicoba pada dokumen Anda sendiri.
- `/ocr/extract` (teks mentah) **tidak diubah**: bacaan mesin tetap apa adanya dan `III`→`111` pada fixture
  `id_letter` tetap ada. Menukar karakter di teks mentah akan mengubah kontraknya tanpa sepengetahuan
  pemanggil, dan `III`↔`lll` justru kasus `I`/`l` yang tak bisa dipastikan dari gambar.
- Nilai berisi beberapa kata, nilai tanpa digit (nama), tanggal/angka, dan halaman native tidak diperiksa.
- Tidak ada pengganti karakter "karena biasanya": tidak ada aturan "di antara digit pasti nol".

```bash
PYTHONPATH=. .venv/bin/python scripts/verify_glyphs.py --tessdata <dir> --set blind5 --codes 40
PYTHONPATH=. .venv/bin/python scripts/verify_glyphs.py --tessdata <dir> --set blind5 --codes 40 --degrade
```

### Keterbatasan `extract-fields` (bukan bug — jangan diperlakukan sebagai bug)

- **Nilai tanpa label** hanya dikenali bila tanggal/angka diawali kata-kata field (kalimat naratif) —
  nama orang di judul CV tanpa label tidak ditemukan. **Tidak ada LLM generatif yang dipasang atau
  dievaluasi**: RAM bebas yang terukur di host pengembangan ±1,7 GB dari 8 GB dengan pekerjaan lain
  berjalan, sehingga model generatif tidak diukur dan pemahaman naratif yang luas **tidak diklaim**.
  Antarmuka penyedia memungkinkan menambahkannya tanpa mengubah kontrak.
- **Label lebih spesifik daripada nama field** (`Email Address` untuk `email`) tidak diterima tanpa alias —
  jalur "label lebih umum" hanya untuk arah sebaliknya.
- **Salah-baca yang diyakini mesin** pada teks bebas (`SQL`→`SOL`, `Jl.`→`Jl`) tidak punya sinyal dan
  diterima; identifier kritis dijaga dengan pembacaan ulang dan penahanan karakter mirip berdampingan,
  yang juga menahan identifier sah seperti `C1`/`X1` untuk ditinjau.
- Angka romawi/digit (`III` vs `111`, `XI` vs `X1`) tidak diputuskan sepihak: ditahan untuk ditinjau —
  kecuali bila halaman memuat contoh yang cukup untuk membuktikan bentuknya (lihat bagian di atas).
  Pada korpus 17 dari 493 nilai kritis (3,4%; 4,4% di tiga set held-out) ditahan karena pembacaan
  ulang tidak sepakat atau karakter mirip berdampingan — hampir semuanya nomor surat/kontrak/
  batch dengan bulan romawi, termasuk yang sebenarnya terbaca benar.
- Nilai yang **tidak dilihat sama sekali** oleh OCR pertama (digit tunggal pada sel) tidak dipulihkan.
- Sel berisi satu tanda hubung (`-`) tidak dibaca Tesseract sebagai kata: sel kosong.
- Halaman yang teksnya sedikit pernah diputar 180° oleh deteksi orientasi dan terbaca sebagai sampah; kini
  rotasi yang disarankan dibaca ulang terhadap halaman asli bila hasilnya buruk (cacat OCR mentah, diperbaiki).
- Item tabel boleh berisi field skalar dan **objek bersarang** (`anggota[].lahir.{tempat,tanggal,umur}`:
  tiap field-nya adalah kolom, derivasi di dalam objek berjalan); **larik** di dalam item tetap dikembalikan
  `not_found` (`unsupported_item_structure`). Rujukan `derive` hanya ke field saudara.
- Baris yang hanya berisi teks deskripsi tepat di bawah rekaman lain dibaca sebagai **lanjutan** (baris yang
  membungkus) dari deskripsi itu bila tabelnya punya kolom tanggal/angka dan baris itu mengisi kolom yang
  lebih sedikit. Rekaman nyata yang hanya terisi deskripsinya (`Overtime` dengan jumlah kosong, tepat di
  bawah baris lain) secara geometris identik dengan lanjutan sungguhan dan ikut tergabung; pembungkusan
  jauh lebih umum, jadi itulah yang dipilih (ada tesnya agar tidak berubah diam-diam).
- **Kolom gabungan untuk dua field** (`Tempat/Tgl Lahir` di tabel, untuk `lahir.tempat` dan `lahir.tanggal`
  bersarang) tidak didukung: judul yang diperebutkan dua field setara diberikan ke keduanya tidak, dan kedua
  kolom `column_not_found`. Di luar tabel label gabungan ini dibelah (tempat dan tanggal).
- **Tabel tanpa penghitung `No`**: baris teks-saja yang sejajar di bawah record tetap ambigu (lanjutan sel atau
  record dengan angka kosong). Bila tabel membungkus lebih rapat daripada memisahkan baris, jarak jadi bukti;
  bila semua baris sepitch, tidak, dan aturan lama berlaku. Bagian yang tak terbukti tidak diberi label ambigu
  tersendiri — itu hasilnya sekarang, bukan sesuatu yang disembunyikan.
- **Pindaian terdegradasi**: Tesseract kadang melaporkan satu kolom sebagai satu baris bertumpuk (satu
  "segmen" yang tingginya beberapa baris); logika tabel tidak memecahnya (`amortisation_schedule` di korpus
  ketiga). Pembacaan ulang tidak memperbaikinya.
- **`format` tanggal di skema harus salah satu dari** `YYYY-MM-DD`, `DD-MM-YYYY`, `DD/MM/YYYY`, `DD.MM.YYYY`,
  `MM/DD/YYYY`, `MM-DD-YYYY`; nilai lain (mis. `DD-Mon-YYYY`) ditolak `422 unsupported_format` — sebagian besar
  dari 4 dokumen yang ditolak pada korpus ketiga.
- **Heuristik penerimaan bukan jaminan**: `instruction_in_text` hanyalah daftar frasa (bukan pertahanan injeksi
  lengkap); `not_a_phone_number` berpusat Indonesia (`+`, `(`, `0`, `62`) dan menahan nomor asing tanpa `+`.
- **Teks naratif** (nilai di dalam kalimat) hanya dikenali untuk tanggal/angka yang didahului kata field;
  ekstraksi nama/tempat dari kalimat tidak ada, dan tidak pernah ditambahkan tanpa bukti yang bisa diperiksa.
- Tulisan tangan, bahasa selain `ind`/`eng`, dan tata letak kompleks yang tidak diuji tidak diklaim.
- Validasi di Linux, nginx, dan integrasi dengan `tenancy-app` belum dijalankan.

## Perfil `low_resource`: OCR di server 1 vCPU, 1 GB RAM, tanpa GPU

Target produksi untuk OCR adalah **satu server Linux: 1 vCPU, 1 GB RAM, tanpa GPU, dikelola manual, tanpa API
eksternal berbayar**. Itu batas arsitektur, bukan saran: laptop pengembangan (8 core, 8 GB) bukan ukurannya.
`FSA_OCR_PROFILE=low_resource` mengisi *default* setelan OCR untuk server itu — **hanya default**: apa pun yang
Anda isi eksplisit mengalahkan profil.

> **Jangan menyalin `.env.example` ke server kecil.** Berkas itu menuliskan `FSA_OCR_MAX_CONCURRENT=2`,
> `FSA_OCR_MAX_UPLOAD_BYTES=20971520`, dst. secara eksplisit, dan setiap barisnya mengalahkan profil. Mulailah dari
> `deploy/env/ocr-low-resource.env.example`, yang hanya berisi yang esensial. Bila ada nilai eksplisit yang beda
> dari profil, log boot menyebut satu per satu (`FSA_OCR_PROFILE=low_resource is on, but N of its settings were
> given explicitly …`). Ini bukan teori: benchmark pertama untuk bagian ini diukur dari direktori repositori,
> `.env`-nya diam-diam menimpa profil, dan angkanya harus dibuang.

| Setelan | `low_resource` | Default lama |
|---|---|---|
| Dokumen diproses bersamaan / antre / tunggu antre | **1 / 2 / 15 dtk** | 2 / 4 / 15 dtk |
| Batas waktu pemrosesan | 120 dtk | 90 dtk |
| Slot | **satu**, dipakai bersama teks mentah dan ekstraksi field, dipegang sampai pembacaan ulang selesai | satu per jalur |
| Ukuran unggahan | 8 MiB | 20 MiB |
| Halaman PDF / halaman yang butuh mesin OCR | 20 / **5** | 30 / 30 |
| Piksel gambar / halaman render / kumulatif | 12 MP / 9 MP / 30 MP | 40 / 20 / 200 MP |
| DPI render (turun adaptif ke minimum) | **200** (minimum 150) | 300 (tanpa penurunan) |
| Pembesaran verifikasi (DPI efektif ≤ 300) | 1,5× | 3× |
| Respons maks. | 2 MiB | 8 MiB |
| Skema: field / kedalaman / byte / item array | 100 / 5 / 64 KiB / 100 | 200 / 4 / 32 KiB / 200 |
| Thread OCR | 1 | 1 |
| Model semantik | **mati** | mati |
| `FSA_OCR_GLYPH_CHECK` | suggest | suggest |
| Batas memori pekerja PDF / bingkai | 1024 MB / 32 MB | 2048 MB / 128 MB |
| Role | **harus `ocr`** (`all` ditolak saat boot) | — |
| Worker uvicorn | **satu** (`WEB_CONCURRENCY` > 1 ditolak saat boot) | — |

Yang dilakukan profil dan kodenya, terpisah dari angka:

- **Satu pekerjaan berat sekaligus.** Sebelumnya slot gerbang dilepas *sebelum* pembacaan ulang nilai kritis
  (Tesseract dan render ulang halaman), dan ada gerbang kedua untuk ekstraksi field: teks mentah dan ekstraksi
  field bisa membaca dua dokumen bersamaan. `FSA_OCR_SINGLE_SLOT` memegang satu slot untuk seluruh permintaan
  (`tests/test_ocr_single_slot.py`, termasuk klien yang pergi saat verifikasi — slot kembali).
- **Penolakan dari kepala permintaan** (`app/api/admission.py`, hanya di runtime OCR): `Content-Length` di atas batas
  → 413 tanpa membaca body; body chunked yang melewati batas dipotong; antrean penuh → 503 + `Retry-After` tanpa
  membaca body. Tanpa ini, Starlette mem-parse seluruh multipart (dan menampungnya ke disk) sebelum rute menolak.
- **DPI adaptif** (`FSA_OCR_RENDER_DPI` → `FSA_OCR_MIN_RENDER_DPI`): halaman yang terlalu besar dirender lebih rendah
  — dan responsnya **mengatakannya** di `warnings` halaman; di bawah minimum permintaan ditolak (413), karena halaman
  yang dibaca terlalu kasar dibaca salah. Render pertama, render ulang sesi, dan gambar pada halaman bertext layer
  semuanya memakai satu fungsi, jadi tak pernah beda resolusi. `FSA_OCR_MIN_RENDER_DPI` tidak diisi = DPI render itu
  sendiri (tanpa penurunan), supaya deployment lama yang menurunkan DPI tetap bisa boot.
- **Halaman yang butuh mesin OCR dibatasi terpisah dari jumlah halaman** (`FSA_OCR_MAX_OCR_PAGES`): teks digital
  hampir gratis, gambar butuh detik. Pada `mode=ocr` ditolak di muka dari jumlah halaman.
- **Thread**: Tesseract menerima `OMP_THREAD_LIMIT`/`OMP_NUM_THREADS`; pekerja PDF menerima enam variabel batas thread
  (sebelumnya tidak satu pun, padahal lingkungannya sengaja kecil); OpenCV dibatasi satu thread dan OpenCL
  dimatikan. **Di macOS `cv2.setNumThreads` tidak berefek** (backend GCD; terukur: `getNumThreads()` tetap 8), jadi
  batas itu baru permintaan di sana; di Linux (backend pthreads) seharusnya berlaku — **belum diverifikasi**.
- **Semantik mati, tokenizer/ONNX tidak dimuat** saat `FSA_OCR_SEMANTIC_ENABLED=false`. Terukur di host ini
  (`phys_footprint`): idle **50,7 MiB tanpa model, 484 MiB dengan model** (+433 MiB); puncak per permintaan 594–759 MiB
  dengan model dan 178–346 MiB tanpa — model **tidak muat** di anggaran 512 MiB. Impor `onnxruntime` + `tokenizers`
  saja ≈ 12 MiB. Tanpa model, ekstraksi memakai leksikon, jarak, dan tipe; biayanya terukur: recall set
  pengembangan turun 2,8 poin (97,7% → 94,9%) dan ketiga set held-out 0,9 poin.

### Hasil terukur (macOS, bukan target; angka memori = `phys_footprint` seluruh pohon proses)

> **Diukur ulang setelah WP-3 (2026-11-20, perubahan geometri tabel/label/gerbang penerimaan).** Puncak pohon proses
> 241–259 MiB di semua skenario (sebelumnya 243–264), idle 51 MiB, tiga permintaan bersamaan 248,6 MiB, antrean
> penuh 3×200 + 7×`503`, 0 proses yatim; 40 permintaan berurutan: dari ±82 menjadi dataran ±90 MiB (+7,9 MiB,
> tanpa tren naik setelah permintaan ke-25). Biaya CPU tambahan pencocokan ±25 ms per dokumen tabel besar
> (pencarian kemiringan; ≤113 ms untuk halaman 1.500 sel, dibatasi `SLOPE_MAX_CELLS`). Semua tetap **hanya
> macOS**: angka ini bukan sertifikasi 1 vCPU / 1 GB di Linux.


`scripts/profile_ocr.py run` memulai `uvicorn app.main:app` dari **direktori kosong**, memantau pohon prosesnya
(uvicorn + Tesseract + pekerja PDF), dan membandingkan `default` dengan `low_resource` **berselang-seling**
(default, low, default, low) karena host ini dipakai aplikasi lain (beban 6–9 dari 8 core), yang menggeser
waktu dan CPU antar-larian. Yang dapat dibandingkan hanya pasangan yang bersebelahan:

| Skenario | puncak default | puncak `low_resource` |
|---|---|---|
| PNG 1 halaman / PNG 11 MP | 175 / 241 MiB | 174 / 240 MiB |
| PDF native | 103–123 MiB | 119–139 MiB |
| PDF pindaian 1 halaman | 297–312 MiB | **249–250 MiB** |
| PDF pindaian 5 halaman | 302–318 MiB | **258–261 MiB** |
| Ekstraksi field: sederhana / bersarang / tabel besar / glyph | 197–206 / 184–194 / 314–324 / 211–214 | 187–188 / 185–193 / 255–262 / 182–191 |
| **Tiga permintaan bersamaan** | **509–516 MiB (5 proses)** | **252–262 MiB (3 proses)**, ketiganya 200 |
| **10 bersamaan (antrean penuh)** | 6 × 200, 4 × 503; 509–523 MiB | **3 × 200, 7 × 503** semua dengan `Retry-After`; 253–264 MiB |
| Idle / dingin-mulai | 50,5–50,9 MiB / 0,6–1,6 dtk | 50,8 MiB / 0,7–0,8 dtk |
| Pertumbuhan memori 10 permintaan berturut-turut | −6 MiB | −12 s/d +2 MiB (tanpa tren) |
| Proses yatim / sisa direktori kerja / anak setelah klien memutus | 0 / 0 / 0 | 0 / 0 / 0 |

Waktu CPU (detik, penjumlahan semua proses pohon) adalah proxy kasar untuk latensi pada 1 vCPU: PDF pindaian 1
halaman 4–6 dtk, 5 halaman 13–16 dtk, tabel besar 10–12 dtk, PNG 2,5–3 dtk. Semua jauh di bawah batas 120 dtk.
Latensi dinding di sini (8 core) tidak mewakili 1 vCPU.

**Yang TIDAK terbukti** (dan tidak boleh diklaim): bahwa angka itu berlaku di Linux 1 vCPU/1 GB (tidak ada Linux,
Docker, atau VM di host pengembangan; `CONSTRAINED_LINUX_RUNTIME_NOT_VERIFIED`); bahwa `cv2.setNumThreads(1)`
berlaku (di macOS tidak berefek); `MemoryHigh/Max`, `CPUQuota`, `RLIMIT_AS` pekerja PDF, dan `IPAddressDeny`
(tidak ditegakkan di macOS); crash dan hang pekerja PDF terhadap batas Linux (diuji dengan pekerja tiruan di
`tests/test_ocr_pdf_isolation.py`, tidak dengan benchmark). Satu kemacetan slot tak terjelaskan teramati sekali
pada putaran benchmark yang **tidak valid** (profil ditimpa `.env`, dan stderr server berupa pipa yang tak
dibaca); tidak terulang pada 4 putaran valid, 150 permintaan berurutan, dan tes pelepasan slot yang bisa gagal
(mutasi). Penyebabnya tidak terbukti.

### Face dan Speech di server yang sama

`scripts/profile_models.py` (read-only; mesin milik aplikasi, di proses terpisah):

| Model | Termuat | Puncak | Muat | Beban |
|---|---|---|---|---|
| Face `buffalo_l` (bobot 325 MiB; provider lama) | **±834 MiB** | 852 MiB | 7 dtk | deteksi 0,38 dtk (0,98 dtk CPU) per gambar 640×480 |
| Face YuNet + SFace (bawaan sekarang; 1 thread, 1 slot) | **±157–180 MiB** | 180 MiB | 0,8 dtk | `verify-image` p50 139 ms; lihat "Face engine" |
| STT `faster-whisper-small` int8 | **±822 MiB** | 903 MiB | 3,4 dtk | satu klip: 21,7 dtk CPU |
| TTS Edge | tidak ada bobot lokal | — | — | layanan online Microsoft |
| OCR `low_resource` (referensi) | 51 MiB idle | ≈ 260 MiB | — | — |

Masing-masing model Face atau STT sendirian sudah hampir seluruh RAM 1 GB; OCR + Face + Speech ≈ 2 GB. **Ketiganya
tidak realistis di satu server 1 vCPU/1 GB**; semaphore terpisah tidak menjamin isolasi sumber daya host. Jalankan
mereka di host sendiri-sendiri (atau Face dan Speech di host lebih besar, dengan CPUQuota); OCR cukup server kecil
ini. Lisensi: bobot Face `buffalo_l` non-komersial (blocker komersial); TTS Edge bergantung pada layanan online
(blocker kebijakan "tanpa layanan eksternal"); bobot STT dinyatakan MIT di kartu modelnya (tidak diverifikasi
mandiri dari sini). Face dan Speech tidak diubah oleh pekerjaan ini.

### Server Linux: pemasangan manual dan batas sumber daya

```bash
# 1. paket sistem. Tesseract 5.x; PDFium datang bersama pypdfium2.
sudo apt install -y python3.12 python3.12-venv tesseract-ocr nginx libglib2.0-0 libgomp1

# 2. pengguna layanan (tanpa shell, bukan root), kode, dan venv
sudo useradd -r -m -d /opt/face-api -s /usr/sbin/nologin faceapi
sudo -u faceapi git clone <repo> /opt/face-api/app          # atau rsync
sudo -u faceapi python3.12 -m venv /opt/face-api/venv
sudo -u faceapi /opt/face-api/venv/bin/pip install -r /opt/face-api/app/requirements.txt

# 3. env: mulai dari berkas profil, bukan .env.example - lalu isi FSA_API_KEYS di dalamnya
sudo install -o faceapi -g faceapi -m 600 \
    /opt/face-api/app/deploy/env/ocr-low-resource.env.example /opt/face-api/ocr.env

# 4. data bahasa: membaca FSA_OCR_TESSDATA_DIR dari ocr.env, jadi SESUDAH langkah 3. Dijalankan
#    sebagai pengguna layanan, supaya berkasnya terbaca oleh proses yang nanti memakainya.
cd /opt/face-api/app
sudo -u faceapi /opt/face-api/venv/bin/python scripts/provision_ocr_languages.py \
    --env-file /opt/face-api/ocr.env

# 5. unit systemd + batas kernel untuk seluruh pohon proses (uvicorn, Tesseract, pekerja PDF)
sudo cp deploy/systemd/fsa-ocr.service /etc/systemd/system/
sudo mkdir -p /etc/systemd/system/fsa-ocr.service.d
sudo cp deploy/systemd/fsa-ocr.service.d/low-resource.conf.example \
    /etc/systemd/system/fsa-ocr.service.d/low-resource.conf
sudo systemctl daemon-reload && sudo systemctl enable --now fsa-ocr
curl -s http://127.0.0.1:8003/api/v1/ocr/ready               # {"status":"ready", ...}

# 6. nginx: deploy/nginx/fsa-zones.conf ke /etc/nginx/conf.d/, deploy/nginx/fsa.conf ke
#    sites-available, lalu ganti blok `location /api/v1/ocr/` dengan isi
#    deploy/nginx/fsa-ocr-low-resource.conf.example
```

Direktori kerja unit (`/run/fsa-ocr`) dan direktori temp di disk (`/var/lib/fsa-ocr/tmp`) dibuat oleh
systemd sendiri (`RuntimeDirectory=`, `StateDirectory=`) — tidak ada `mkdir` yang perlu diingat.
`FSA_OCR_TEMP_DIR` hanya boleh menunjuk ke `/var/lib/fsa-ocr/tmp`: di bawah `ProtectSystem=strict` jalur
lain tidak bisa ditulis. Biarkan kosong bila `/tmp` host berada di disk (Ubuntu); isi bila `/tmp` adalah
tmpfs, supaya dokumen tidak dikerjakan di memori yang dihitung `MemoryMax`.

`low-resource.conf.example`: `CPUQuota=100%`, `MemoryHigh=384M`, `MemoryMax=512M`, `MemorySwapMax=0` (swap bukan
kapasitas), `TasksMax=64`, `WEB_CONCURRENCY=1`, `StartLimitBurst=3` dengan jeda mulai-ulang. **Angka ini angka awal
dari pengukuran macOS, bukan Linux**; sesuaikan dengan `memory.peak` dan `memory.events` dari
`scripts/profile_ocr.py run --profile low_resource` di host sebenarnya.

**Apa yang terjadi di batas memori (belum pernah diamati di Linux).** `MemoryMax` berlaku untuk seluruh
pohon proses. Bila terlampaui, kernel membunuh satu proses unit — biasanya pekerja PDF atau Tesseract — dan
dengan `OOMPolicy=stop` bawaan systemd **seluruh unit dihentikan** karenanya, lalu dimulai ulang
(`Restart=on-failure`). Mulai-ulang itu dihitung `StartLimitBurst=3`: tiga dokumen seperti itu dalam lima
menit dan layanan berhenti sampai operator menjalankan `systemctl reset-failed fsa-ocr`. Itu memang maksud
"berhenti dan diperiksa", tetapi artinya juga dokumen satu pemanggil bisa menyebabkannya.
`OOMPolicy=continue` (dikomentari di drop-in) membiarkan unit tetap berjalan dan hanya permintaan itu yang
gagal; ia belum diaktifkan karena belum ada yang menyaksikan unit ini menyentuh batas di host nyata.

Timeout harus saling bersesuaian, dan pemanggil selalu yang menyerah paling akhir. Permintaan terpanjang adalah
`/ocr/extract-fields`: antre 15 dtk + membaca 120 dtk + mencocokkan 60 dtk + satu pembacaan ulang yang sedang
berjalan saat tenggat lewat 15 dtk = **210 dtk**. Maka `proxy_read_timeout 240 s` (blok nginx profil ini),
`TimeoutStopSec=240` (drop-in), dan timeout klien (Laravel) ≥ 250 dtk. Pada 503 klien menunggu `Retry-After` dan
mencoba lagi paling banyak dua kali; 413 dan 422 tidak pernah diulang.

## Kebijakan OCR: self-hosted, offline, tanpa ketergantungan berbayar

Kebijakan permanen untuk layanan OCR (`/ocr/*`, termasuk `extract-fields`):

1. **Semua pemrosesan di server sendiri**: dokumen, skema, teks hasil, dan informasi tenant tidak
   pernah dikirim ke pihak ketiga. Inferensi OCR dan semantik berjalan lokal; model disimpan lokal.
2. **Tidak ada layanan berbayar sebagai dependensi runtime**: tidak ada API OCR/LLM/embedding eksternal,
   tidak ada inferensi terhosting, langganan, kredit, token, *free tier*, atau layanan yang bisa menagih
   saat kuota terlampaui; tidak ada fallback otomatis ke layanan eksternal; tidak ada telemetri eksternal.
3. **Tidak ada unduhan saat request** (model, data bahasa, atau pembaruan). Provisioning adalah langkah
   eksplisit yang hanya menjangkau publisher artefak publik yang gratis, dan setelah itu layanan
   berjalan tanpa internet publik.
4. **Library open-source** diizinkan bila lisensinya kompatibel dengan penggunaan komersial tanpa
   kewajiban membayar. **Lisensi kode tidak otomatis berlaku untuk bobot model pralatih**; bobot dinilai
   sendiri.

**Penjaga otomatis** (`tests/test_ocr_zero_dependency_guard.py`, bagian suite): tidak ada modul OCR yang
mengimpor pustaka jaringan; tidak ada setelan `ocr_*` tempat penyedia eksternal bisa dikonfigurasi;
`FSA_OCR_ENGINE` tidak bisa diatur ke mesin terhosting; satu request `extract-fields` penuh dijalankan di
bawah hook audit yang menolak setiap peristiwa jaringan non-lokal; dan satu-satunya impor yang mampu
jaringan di seluruh aplikasi adalah `edge_tts` milik Speech (temuan yang dilaporkan di bawah) — impor
kedua tidak bisa masuk tanpa membuat tes ini gagal.

### Komponen yang disetujui dan lisensinya

Dibangun dari jalur yang **benar-benar termuat** (`scripts/audit_ocr_dependencies.py`: menjalankan runtime
OCR, mengeksekusi PNG, PDF teks, PDF pindaian, dan ekstraksi field, lalu mendaftar distribusi di balik
setiap modul pihak ketiga yang termuat, di proses service dan di pekerja PDF):

| Komponen | Versi | Fungsi | Lisensi (yang dinyatakan) | Pakai komersial |
|---|---|---|---|---|
| Tesseract (program) | 5.5.4 | mesin OCR, proses anak | Apache-2.0 | ya |
| `tessdata_fast` (`ind`, `eng`, `osd`) | 4.1.0 | data bahasa | Apache-2.0 (menurut repositorinya) | ya |
| pypdfium2 / PDFium | 5.15.2 / 159 | baca PDF, di proses anak | BSD-3-Clause, Apache-2.0 | ya |
| OpenCV (headless) | 4.14.0.94 | deskew, render, potongan | Apache-2.0 | ya* |
| Pillow | 12.3.0 | decode PNG | MIT-CMU | ya |
| NumPy | 2.2.6 | array | BSD | ya* |
| ONNX Runtime | 1.29.0 | inferensi model semantik (opsional) | MIT | ya |
| `tokenizers` | 0.23.2 | tokenizer model semantik (opsional) | Apache-2.0 | ya |
| FastAPI / Starlette / Pydantic / uvicorn / anyio / python-multipart | 0.141.1 / 1.6.0 / 2.13.5 / 0.52.4 / 4.14.2 / 0.0.32 | HTTP | MIT / BSD-3 / MIT / BSD-3 / MIT / Apache-2.0 | ya |
| `multilingual-e5-small` int8 (opsional) | rev. `614241f6…` | peranking label | MIT (dinyatakan publisher) | **belum terverifikasi** — lihat di atas |

\* Wheel OpenCV dan NumPy membawa pustaka bawaan (mis. FFmpeg LGPL, OpenBLAS) dengan pemberitahuan
lisensinya sendiri; memberi atribusi dan menyertakan pemberitahuan itu adalah kewajiban redistribusi,
bukan biaya. Pernyataan lisensi di atas adalah klaim paket itu sendiri, bukan nasihat hukum.

Pada jalur OCR **tidak termuat**: `huggingface_hub`, `requests`, `aiohttp`, `websockets`, `edge_tts`,
`faster_whisper`, `ctranslate2`, `insightface`, `av`. `httpx` hanya dimuat oleh `TestClient` pada tes.
Tesseract tertaut `libcurl` sistem (untuk membaca gambar dari URL bila argumen berupa URL); layanan ini
selalu memberinya berkas lokal bernama tetap dan tak ada URL tertanam di binary-nya.

### Menyiapkan dan memverifikasi (offline setelah provisioning)

```bash
# 1. Sekali, dari jaringan yang boleh menjangkau publisher artefak publik (bukan dari server produksi)
PYTHONPATH=. .venv/bin/python scripts/provision_ocr_languages.py   --env-file ocr.env   # data bahasa
PYTHONPATH=. .venv/bin/python scripts/provision_semantic_model.py  --env-file ocr.env   # opsional
# 2. Kapan saja, tanpa jaringan: berkas cocok dengan manifes, model termuat, peringkat masuk akal
PYTHONPATH=. .venv/bin/python scripts/provision_semantic_model.py  --env-file ocr.env --verify-only
# 3. Bukti egress (macOS): runtime OCR di dalam sandbox yang menolak semua koneksi keluar
PYTHONPATH=. .venv/bin/python scripts/verify_offline.py --tessdata <dir> --semantic-dir <dir>
```

`verify_offline.py` menjalankan 17 skenario wajib (start dingin, kesiapan, PNG, PDF teks/pindaian/multi-halaman,
skema dinamis, semantik, objek/array/tabel, baca-ulang selektif, model hilang, data bahasa hilang,
shutdown dan start ulang, PDF dengan rujukan URI/GoToR/Launch/gambar jarak jauh, skema dengan `$ref`
atau URL, dokumen injeksi prompt) **di dalam** `sandbox-exec` yang menolak semua `network-outbound`
kecuali localhost, dengan hook audit Python di server dan di setiap pekerja PDF. Ia dimulai dengan
**kontrol negatif**: upaya yang sama tanpa sandbox *berhasil* (host online) dan di dalam sandbox
*terblokir dan tercatat*, sehingga sandbox dan pencatat terbukti bekerja. Batas bukti: kode native
(ONNX Runtime, OpenCV, PDFium, Tesseract) ditolak sandbox tetapi tidak tercatat oleh hook Python;
sandbox bukan aturan firewall pada host produksi; ekuivalen Linux (`unshare -rn`, atau
`IPAddressDeny=any` pada unit systemd) belum dijalankan.

**Pembatasan jaringan di produksi.** Unit OCR tidak perlu jaringan keluar sama sekali; contoh
`IPAddressDeny=any` + `IPAddressAllow=localhost` ada di `deploy/systemd/fsa-ocr.service.d/limits.conf.example`
(belum diverifikasi di Linux).

### Bila sesuatu tidak ada

| Hilang | Perilaku | Yang tetap berjalan |
|---|---|---|
| model semantik, manifesnya, atau berkasnya rusak | `meta.semantic.status: "unavailable"` + alasan (`model_files_missing`, `model_manifest_missing`, `model_integrity_failed`, …); `semantic: "required"` → 503 | OCR mentah, ekstraksi dengan kamus |
| data bahasa | 503 `ocr_language_data_missing` yang menyebut bahasanya | bahasa lain |
| Tesseract atau pypdfium2 | 503 dengan alasan; `/ocr/ready` melaporkannya | PNG tanpa PDF, atau sebaliknya |
| internet publik | tidak ada pengaruh | semuanya |

Tidak ada fallback ke layanan eksternal pada kasus mana pun, dan tidak ada nilai yang dikarang bila
semantik tidak tersedia: lapangan itu `null` dengan status.

### Temuan pada layanan lain (audit baca-saja; Face dan Speech tidak diubah)

- **Face — (pembaruan: bawaan sekarang YuNet + SFace; status lisensinya TIDAK TERVERIFIKASI, lihat "Face engine").**
  Temuan audit untuk provider lama `buffalo_l`: `FaceAnalysis` memakai `buffalo_l`. README InsightFace
  menyatakan: "The pretrained models provided with this library are for non-commercial research only,
  whether downloaded automatically or manually", "Model licenses apply separately from the library's MIT
  license", dan untuk paket `buffalo_l` "please contact recognition-oss-pack@insightface.ai for licensing".
  Pustakanya (MIT) boleh dipakai komersial; **bobotnya tidak**, tanpa lisensi dari InsightFace.
  Selain itu `FaceAnalysis` mengunduh model saat pemakaian pertama bila belum ada di `~/.insightface`
  — itu pengunduhan runtime yang harus dihindari dengan provisioning di muka (`FSA_MODEL_ROOT`).
  Alternatif belum dievaluasi: (a) lisensi komersial resmi dari InsightFace; (b) model pengenalan wajah
  dengan lisensi komersial eksplisit — sebagian besar bobot yang tersedia dilatih pada dataset riset yang
  juga membatasi penggunaan, jadi setiap kandidat butuh tinjauan hukum sendiri.
- **Speech — `EXTERNAL_RUNTIME_DEPENDENCY`.** Satu-satunya penyedia TTS (`FSA_TTS_PROVIDER=edge`) adalah
  `edge-tts` (pustaka LGPL-3.0), yang memanggil layanan suara **online** Microsoft Edge: tanpa API key
  atau tagihan yang terlihat, tetapi tetap layanan pihak ketiga di luar server, tanpa kontrak atau SLA, dan
  teks yang disintesis dikirim ke sana. TTS mati secara default; selama menyala, Speech tidak memenuhi
  kebijakan di atas. Alternatif lokal belum dievaluasi dan lisensinya harus diperiksa per suara: mis.
  Piper — lisensi pustaka dan tiap model suara harus diverifikasi sendiri, begitu pula ketersediaan suara
  Indonesia; hindari mesin yang bobotnya non-komersial. **STT** memakai `Systran/faster-whisper-small` (MIT;
  Whisper asli dari OpenAI) yang berjalan offline (`HF_HUB_OFFLINE=1`) setelah provisioning — tidak ada
  temuan.

### Model bahasa generatif lokal: `RESOURCE_BLOCKED` (tidak dievaluasi)

Menjalankan LLM lokal (mis. lewat llama.cpp) untuk nilai tanpa label dan teks naratif tidak diukur dan
tidak dipasang. Penilaian sumber daya pada host pengembangan: 8 GB RAM total, ±1,3–1,7 GB bebas+inaktif
dengan pekerjaan lain berjalan, tidak ada GPU yang dipakai. Satu model instruksi 7–8B terkuantisasi
butuh ±5–6 GB hanya untuk bobot dan cache konteks, di atas memori yang sudah dipakai Face (±0,8 GB terukur),
Speech, dan OCR (±0,5 GB terukur dengan model semantik).
Rekomendasi untuk mengevaluasinya: host terpisah dengan ≥ 24 GB RAM (atau GPU ≥ 12 GB VRAM), model
dengan lisensi komersial tanpa biaya yang diverifikasi **sebelum** diunduh, dan evaluasi pada korpus
independen yang sama dengan kriteria yang sama. LLM hanya boleh menyarankan kandidat; nilai tetap harus
lolos `verify.py`.

## Testing

Suite memakai engine palsu, jadi tidak perlu mengunduh model:

```bash
make install-test    # atau: pip install -r requirements-test.txt
make test
make lint
```

Jumlah test sengaja tidak ditulis sebagai angka tetap di sini — ia berubah setiap pekerjaan dan
angka yang tertinggal menyesatkan. Hitung sendiri:

```bash
.venv/bin/python -m pytest --collect-only -q | tail -1
```

(Sebagai patokan bertanggal: 1.889 test terkumpul pada 2026-11-25 di branch `fix/ops-audit`.)
Sebanyak 22 di antaranya (`tests/test_face_opencv_real.py`) memakai bobot YuNet + SFace
sungguhan dan **dilewati** kecuali `FSA_TEST_FACE_MODEL_DIR` menunjuk direktori hasil
`scripts/provision_face_models.py`. `requirements-test.txt` memuat semua yang diimpor suite,
termasuk uvicorn — beberapa test menyalakan uvicorn sungguhan di socket sungguhan — dan
`tests/test_requirements_cover_imports.py` menjaganya tetap begitu.

Yang dicakup: keputusan match/no-match, frame tanpa wajah, orang lain di frame, foto
referensi campuran, validasi upload (jumlah, ukuran, content-type, file rusak), matematika
skor, sampling video sungguhan lewat OpenCV, penandatanganan & kedaluwarsa token,
pendeteksian tiap aksi liveness, urutan aksi, klip diam, bukti bahwa liveness mengikuti
wajah yang dicocokkan (bukan wajah terbesar), serta kendali akses: kunci hilang/salah/benar,
servis tanpa kunci terkonfigurasi yang menutup diri, `/health` yang tetap terbuka, batas laju
per kunci, dan ambang per-permintaan yang mengubah putusan.

Engine palsu membangun landmark 68 titik yang **benar secara geometris** untuk tiap pose,
jadi yang diuji tetap matematika produksi — hanya jaringan sarafnya yang diganti. Engine bawaan
(YuNet + SFace) diuji terpisah: logikanya terhadap pengganti kedua jaringannya, gerakan kepala
dari 5 titik, dan — bila bobotnya disediakan — terhadap berkas aslinya.

Template deployment dan skrip operasional juga diuji sejauh bisa tanpa Linux: unit systemd,
konfigurasi nginx, dan berkas env dibaca sebagai teks lalu dibandingkan dengan setting aplikasi
(`tests/test_deploy_artifacts.py`), `--help` setiap skrip dijalankan dari direktori lain, dan
`scripts/check_deploy_env.py` punya suite sendiri. Yang **tidak** teruji di sini: apakah nginx
dan systemd sungguhan menerima berkas-berkas itu — belum ada yang menjalankannya di Linux.

Untuk Speech, mesin STT/TTS diganti tiruan (tidak perlu faster-whisper, edge-tts, maupun
jaringan), tapi validator audionya asli: PyAV ada di `requirements-test.txt` dan file uji
di-encode FFmpeg saat test berjalan, termasuk WebM tanpa durasi seperti hasil MediaRecorder.
Yang dicakup: setiap lapis validasi audio, kontrak request yang ketat, batas `rate`/`volume`,
alias voice, perilaku penyedia yang gagal/lambat/berlebihan, isolasi role (termasuk bukti di
proses terpisah bahwa runtime Speech tidak pernah memuat OpenCV/InsightFace dan runtime Face
tidak pernah memuat PyAV/faster-whisper/edge-tts), semaphore yang terpisah, provisioning dan
mode offline, konkurensi mesin, dan telemetry (satu event per request, tanpa isi ucapan).

---

## Struktur

```
app/
  main.py                  factory FastAPI, CORS, lifespan, route /demo
  api/
    deps.py                singleton engine/sampler/limiter, semua bisa di-override saat test
    security.py            kunci API: satu-satunya kendali akses servis ini
    throttle.py            batas laju per kunci, per proses
    routes/verify.py       validasi upload, orkestrasi request
    routes/liveness.py     terbitkan tantangan, verifikasi rekaman
    routes/health.py
  core/
    config.py              seluruh setting (pydantic-settings)
    errors.py              error domain → JSON konsisten
  schemas/                 model respons
  services/
    face_engine.py         Protocol FaceEngine + InsightFaceEngine (provider lama)
    face_opencv.py         OpenCvFaceEngine: YuNet + SFace (bawaan); face_models.py pin SHA-256; face_guard.py lantai ambang
    challenge.py           token HMAC + katalog aksi
    liveness.py            metrik pose/mata/mulut + analisis aksi
    media.py               baca upload dengan batas ukuran, decode gambar, file sementara
    video.py               sampling frame OpenCV (memori terbatas)
    verification.py        logika perbandingan & keputusan
    speech/
      audio.py             terima upload audio, validasi berlapis dengan PyAV
      stt.py               Protocol SpeechToTextEngine + SpeechToTextService
      tts.py               Protocol TextToSpeechEngine + TextToSpeechService
      telemetry.py         satu event per request speech; sink log (atau metrik)
      providers/           faster_whisper.py, edge.py, dan factory-nya
  api/routes/speech.py     /speech/transcribe, /synthesize, /voices, /capabilities
  schemas/speech.py        kontrak request/respons Speech (ketat)
deploy/                    template systemd, nginx, env (contoh, bukan sizing)
scripts/                   provisioning model, check_deploy_env (periksa berkas env sebelum
                           restart), smoke test, benchmark, validasi Linux
static/index.html          halaman demo perekam webcam
tests/                     engine & sampler palsu + test HTTP
```

Semua pekerjaan CPU dijalankan lewat `anyio.to_thread` dan dibatasi semaphore, sehingga event
loop tetap responsif saat inference berjalan. Kalau `/face/verify` dipanggil dengan token,
video hanya di-decode dan dideteksi **sekali** untuk kedua pemeriksaan.

---

## Deployment di server

Tidak ada Docker di repo ini — jalankan langsung sebagai service Python di belakang nginx.
Bagian ini tentang runtime Face; runtime Speech dan OCR dipasang terpisah dengan template di
`deploy/` — lihat [Modul Speech → Deployment](#deployment) dan
[Perfil `low_resource` → Server Linux](#server-linux-pemasangan-manual-dan-batas-sumber-daya).
**Template di `deploy/` adalah sumbernya**; potongan di bawah menjelaskan isinya dan bisa
tertinggal dari berkasnya — salin berkasnya, bukan potongannya.
Contoh berikut untuk Ubuntu 22.04/24.04, dengan servis mendengarkan di `127.0.0.1:8001`
dan nginx sebagai satu-satunya yang menghadap keluar.

Sebelum mulai, dua hal yang menentukan bentuk pemasangan:

- **Servis ini tidak menyimpan apa pun.** Tidak ada database, tidak ada antrean, tidak ada
  berkas yang bertahan. Yang perlu di-backup hanyalah `.env`.
- **Ia melakukan pengenalan wajah atas apa pun yang dikirim padanya.** Karena itu ia
  tertutup secara default dan menolak semua permintaan sampai `FSA_API_KEYS` diisi. Port
  terbuka tanpa kunci bukan sekadar GPU gratis — itu cara siapa pun mencocokkan foto orang.

### 1. Siapkan server

```bash
sudo apt update
# 3.12 di Ubuntu 24.04, 3.11 di 22.04 — keduanya sama-sama didukung.
sudo apt install -y python3.12 python3.12-venv python3.12-dev \
    build-essential libglib2.0-0 libgomp1 nginx
# opsional, untuk codec video yang lebih luas:
sudo apt install -y ffmpeg
```

`build-essential` hanya diperlukan bila provider lama `insightface` dipasang (dibuild dari sdist). `libglib2.0-0` dan
`libgomp1` adalah dependensi runtime OpenCV dan ONNX Runtime.

**Ukuran mesin.** Tiap worker memuat salinan modelnya sendiri. Engine bawaan (YuNet + SFace):
±160–180 MiB per proses, ±39 MB berkas model di disk (diukur di macOS, 1 thread — lihat "Face
engine → Sumber daya"; Linux belum diukur). Provider lama `buffalo_l`: ±650–850 MB RAM per worker
dan ±325 MB di disk. Dua worker pada 4 vCPU / 4 GB RAM adalah titik awal yang longgar untuk
keduanya.

### 2. Deploy kodenya

```bash
sudo useradd -r -m -d /opt/face-api -s /usr/sbin/nologin faceapi
sudo -u faceapi git clone <repo> /opt/face-api/app     # atau rsync
cd /opt/face-api/app

sudo -u faceapi python3.12 -m venv /opt/face-api/venv
sudo -u faceapi /opt/face-api/venv/bin/pip install --upgrade pip
sudo -u faceapi /opt/face-api/venv/bin/pip install -r requirements.txt
```

`requirements.txt`, bukan `requirements-dev.txt`: yang pertama adalah runtime saja, yang
kedua menambahkan pytest dan ruff yang tidak ada gunanya di server.

Hanya untuk provider lama: `pip install "cython<3.1" "numpy<2.3"` lebih dulu, lalu
`pip install -r requirements-legacy-insightface.txt`. `insightface` dibuild dari sdist saat pip
menemuinya — tanpa kedua paket itu build-nya gagal di tengah dengan pesan yang tidak menyebut
sebabnya.

### 3. Konfigurasi

```bash
sudo -u faceapi cp .env.example /opt/face-api/app/.env
sudo chmod 600 /opt/face-api/app/.env      # berisi kunci API dan kunci HMAC

# Dua rahasia, dibuat terpisah:
python3 -c "import secrets; print('FSA_CHALLENGE_SECRET=' + secrets.token_urlsafe(32))"
python3 -c "import secrets; print('FSA_API_KEYS=tenancy-app:' + secrets.token_urlsafe(32))"
```

Isi `/opt/face-api/app/.env`:

```dotenv
FSA_DEBUG=false

# Siapa yang boleh memanggil. Format `label:kunci`, dipisah koma — labelnya muncul di log
# sehingga sebuah permintaan bisa ditelusuri tanpa kuncinya sendiri pernah tertulis.
FSA_API_KEYS=tenancy-app:K7f…
FSA_RATE_LIMIT_PER_MINUTE=60

# Wajib, dan harus identik di semua worker. Kalau kosong, aplikasi membuat kunci acak dan
# menulis warning — token liveness lalu gagal setiap kali proses restart atau ketika
# permintaan mendarat di worker lain.
FSA_CHALLENGE_SECRET=Xq2…

# Engine Face: provider ditulis eksplisit, direktori model hasil provisioning (di bawah),
# dan keputusan lisensi - lihat "Face engine". Tanpa ketiganya setiap verifikasi dijawab 503.
FSA_FACE_PROVIDER=opencv_sface
FSA_FACE_MODEL_DIR=/opt/face-api/models/face
FSA_FACE_MODEL_LICENSE_ACK=<kalimat tetap; keputusan operator, bukan bawaan>

# Hanya relevan kalau ada browser yang memanggil langsung. Kalau pemanggilnya cuma Laravel,
# biarkan sempit — dan ingat CORS bukan kendali akses: curl mengabaikannya.
FSA_CORS_ORIGINS=https://app.example.com
```

**Kunci yang sama dipasang di sisi Laravel** sebagai `FACE_API_KEY` di `.env`
`../tenancy-app`, bersama `FACE_API_URL=https://face-api.example.com`. Keduanya harus
cocok; kalau tidak, setiap absensi wajah berakhir dengan `503 face_service_unavailable`.

> `EnvironmentFile` milik systemd membaca berkas ini apa adanya — tidak ada ekspansi shell,
> dan tanda `#` di tengah baris ikut terbaca sebagai nilai. Taruh komentar di barisnya
> sendiri.

Sediakan model Face (bawaan, YuNet + SFace; lihat "Face engine"), sebagai pengguna layanan:

```bash
sudo -u faceapi /opt/face-api/venv/bin/python scripts/provision_face_models.py \
    --dir /opt/face-api/models/face --check-load
```

Lalu periksa berkas env **sebelum** servis dijalankan — skrip ini menyebut semua yang salah
sekaligus dan tidak menjalankan apa pun:

```bash
sudo -u faceapi /opt/face-api/venv/bin/python scripts/check_deploy_env.py \
    --env-file /opt/face-api/app/.env --role face
```

Untuk provider lama `buffalo_l` (`FSA_FACE_PROVIDER=insightface`, `FSA_MODEL_ROOT=/opt/face-api/models`),
unduh modelnya lebih dulu supaya permintaan pertama tidak menunggu ±30 detik:

```bash
sudo -u faceapi FSA_MODEL_ROOT=/opt/face-api/models /opt/face-api/venv/bin/python -c \
"from insightface.app import FaceAnalysis; \
FaceAnalysis(name='buffalo_l', root='/opt/face-api/models', \
allowed_modules=['detection','recognition','landmark_3d_68']).prepare(ctx_id=-1)"
```

Provider lama saja: `landmark_3d_68` tidak opsional kalau liveness dipakai (metrik mata dan mulut dibaca
dari 68 titik itu). Provider bawaan (YuNet) hanya punya 5 titik, sehingga liveness terbatas pada gerakan
kepala — lihat "Face engine".

### 4. systemd

Salin `deploy/systemd/fsa-face.service` ke `/etc/systemd/system/`. Intinya:

```ini
[Service]
Type=exec
User=faceapi
Group=faceapi
WorkingDirectory=/opt/face-api/app
EnvironmentFile=/opt/face-api/app/.env
# Role dipatok di baris perintah lewat env(1), bukan di `Environment=`: systemd membiarkan
# EnvironmentFile menimpa `Environment=`, apa pun urutan kedua barisnya.
ExecStart=/usr/bin/env FSA_RUNTIME_ROLE=face FSA_STT_ENABLED=false FSA_TTS_ENABLED=false \
    /opt/face-api/venv/bin/uvicorn app.main:app \
    --host 127.0.0.1 --port 8001 --workers 2 --timeout-keep-alive 65
Restart=always
RestartSec=5

NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=strict
ProtectHome=true
# Hanya provider lama yang menulis ke sini; awalan `-` = direktori yang belum ada dilewati.
ReadWritePaths=-/opt/face-api/models
```

```bash
sudo cp deploy/systemd/fsa-face.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now fsa-face
sudo journalctl -u fsa-face -f
```

(Pemasangan lama menamai unitnya `face-api.service` dan tidak mematok role. Ganti isinya dengan
template ini; perintah di dokumen ini berlaku juga dengan nama lama itu.)

**Apa yang dipatok unit, dan apa yang tidak.** `FSA_RUNTIME_ROLE` (ketiga unit) dan
`HF_HUB_OFFLINE=1` (unit Speech) ditetapkan di baris perintah, di dalam proses yang menjadi
uvicorn: tidak ada baris di berkas env yang bisa mengubahnya, jadi `ocr.env` yang tersalin dari
`.env.example` tetap menjalankan runtime OCR. Sakelar fitur — `FSA_STT_ENABLED`,
`FSA_TTS_ENABLED` di unit Speech, `FSA_OCR_ENABLED` di unit OCR — sengaja hanya **nilai bawaan**
(`Environment=`): baris bernama sama di berkas env menimpanya, supaya deployment yang tidak boleh
mengirim teks ke penyedia suara online cukup menulis `FSA_TTS_ENABLED=false` di `speech.env`.
Direktori kerja unit Speech dan OCR (`/run/fsa-speech`, `/run/fsa-ocr`) dibuat systemd sendiri.

`PrivateTmp=true` penting dan bukan sekadar pengetatan: setiap upload ditulis ke berkas
sementara sebelum di-decode, lalu dihapus. Dengan `/tmp` privat, potongan video orang tidak
pernah berbagi direktori dengan proses lain di mesin itu.

`--host 127.0.0.1` juga bukan sekadar kebiasaan. Servis ini tidak bicara TLS sendiri; nginx
yang melakukannya, dan mengikat ke `0.0.0.0` berarti port polos itu tetap terjangkau
seandainya firewall salah setel.

**Jumlah worker.** Tiap worker memuat salinan modelnya sendiri (lihat "Ukuran mesin" di atas)
dan OpenCV memakai beberapa thread per inference kecuali `FSA_FACE_ENGINE_THREADS` membatasinya.
Mulai dari `--workers 2` pada mesin 4 vCPU, dan biarkan `FSA_MAX_CONCURRENT_INFERENCES=2`. Menaikkan
worker melebihi jumlah core hanya membuat request saling berebut CPU dan memperlambat semua.

Satu akibat yang perlu diingat: `FSA_RATE_LIMIT_PER_MINUTE` dihitung **di dalam satu
proses**. Dua worker berarti dua hitungan dan batas efektif dua kali lipat. Untuk batas yang
benar-benar global, pakai `limit_req` nginx di bawah.

**Octane/Swoole tidak relevan di sini** — ini proses Python terpisah; Laravel cukup
memanggilnya lewat HTTP.

### 5. nginx

Dua berkas, disalin apa adanya lalu disesuaikan (`server_name`, sertifikat, laju):

```bash
sudo cp deploy/nginx/fsa-zones.conf /etc/nginx/conf.d/           # konteks http: zona + upstream
sudo cp deploy/nginx/fsa.conf /etc/nginx/sites-available/fsa.conf
sudo ln -s /etc/nginx/sites-available/fsa.conf /etc/nginx/sites-enabled/fsa.conf
sudo nginx -t && sudo systemctl reload nginx
```

`fsa.conf` merutekan `/api/v1/face/`, `/api/v1/liveness/`, dan `/api/v1/health` ke runtime Face,
`/api/v1/speech/` ke Speech, `/api/v1/ocr/` ke OCR, dan menjawab **404** untuk semua yang lain —
`/`, `/demo`, `/docs`, `/redoc`, `/openapi.json`, yang oleh aplikasinya sendiri dijawab tanpa
kunci. Pemasangan yang hanya punya runtime Face cukup menghapus dua blok `location` lainnya.

**Batas ukuran dan waktu** (angka di `fsa.conf` adalah pasangan dari angka di aplikasi):

| Lokasi | `client_max_body_size` | `proxy_read_timeout` | Mengapa |
|---|---|---|---|
| `/api/v1/face/`, `/api/v1/liveness/` | `128m` | `180s` | 5 foto × 8 MB + video 64 MB = 104 MB, ditambah overhead multipart. Lebih kecil dari itu menolak unggahan yang diizinkan servisnya, dengan 413 dari nginx yang tidak pernah sampai ke log aplikasi |
| `/api/v1/speech/` | `32m` | `120s` | `FSA_STT_MAX_AUDIO_BYTES` (25 MB) + margin |
| `/api/v1/ocr/` | `25m` | `180s` | `FSA_OCR_MAX_UPLOAD_BYTES` (20 MiB) + margin; waktu di atas permintaan OCR terpanjang (165 detik — lihat "Modul OCR → Batas, kapasitas, dan waktu") |

**Dua macam batas laju, dan sebuah permintaan harus lolos keduanya** (`fsa-zones.conf`):

```nginx
# 1. Per workspace: dikunci pada apa yang DIKATAKAN permintaan itu tentang dirinya.
map $http_x_api_key $fsa_workspace {
    ""      "";
    default "$http_x_api_key|$http_x_tenant";
}
limit_req_zone $fsa_workspace zone=faceapi:10m rate=60r/m;     # satu zona per runtime

# 2. Per pengirim: dikunci pada alamat koneksi, apa pun yang dikatakan permintaannya.
limit_req_zone  $fsa_sender zone=fsa_sender:10m      rate=600r/m;
limit_conn_zone $fsa_sender zone=fsa_sender_conn:10m;
```

- **Per workspace** (`faceapi`, `speech`, `ocr`) dihitung per kunci API **dan** per header
  `X-Tenant` — ember yang sama dengan yang dihitung aplikasinya. Bukan per kunci saja: satu
  pemasangan Laravel adalah satu kunci, sehingga semua penyewa akan berbagi satu jatah dan
  perusahaan pertama yang absen pukul 08:00 menghabiskannya untuk semua yang lain. Zona ini
  **tidak** membatasi pengirim tanpa kunci: tanpa kunci tidak dihitung, kunci karangan mendapat
  ember sendiri.
- **Per pengirim** (`fsa_sender`, `limit_conn`) itulah yang membatasi pengirim tanpa kunci: setiap
  permintaan ke server ini dihitung terhadap alamatnya dan ditolak sebelum body-nya dibaca.
  **Angkanya adalah kenop yang harus berada di atas pemanggil yang sah**: seluruh trafik semua
  workspace datang dari SATU alamat (server Laravel), jadi `rate` ≥ jumlah workspace pada menit
  tersibuk × laju per-workspace (600r/m = sepuluh workspace yang masing-masing memakai 60r/m
  penuh). Pilihan yang lebih baik: daftarkan alamat server Laravel di blok `geo` pada berkas itu
  — alamat terdaftar tidak dihitung sama sekali, dan angkanya lalu hanya mengikat orang asing.
  Tidak ada yang dikecualikan secara bawaan, termasuk loopback. Di belakang proxy lain, atur
  `real_ip_header` lebih dulu, atau yang dihitung adalah alamat proxy itu.

`X-Tenant` diisi pemanggil, jadi zona per-workspace membatasi satu workspace, bukan kunci yang
menyebutkannya. Bila deployment menginginkan batas agregat per kunci, contohnya ada (dikomentari)
di `fsa-zones.conf`. Penolakan oleh nginx — dari zona mana pun — dijawab `429`.

Kalau API ini hanya dipanggil dari backend Laravel dan bukan dari browser, yang paling aman
adalah tidak mengeksposnya ke publik sama sekali: biarkan mendengarkan di `127.0.0.1` bila
keduanya satu mesin, atau di jaringan privat bila terpisah. Kunci API tetap dipasang —
jaringan privat bukan alasan untuk melewatkannya.

### 6. Verifikasi setelah deploy

Lima perintah, dan masing-masing memeriksa hal yang berbeda:

```bash
# 0. Berkas env, sebelum (dan sesudah) servis dijalankan: semua masalahnya sekaligus.
sudo -u faceapi /opt/face-api/venv/bin/python scripts/check_deploy_env.py \
    --env-file /opt/face-api/app/.env --role face
#    -> "no errors, ..." dan exit 0

# 1. Hidup, dan modelnya benar-benar termuat.
curl -s https://face-api.example.com/api/v1/health | jq
#    -> {"status":"ok", ..., "model":"yunet-2023mar+sface-2021dec", "model_loaded":true}
#    200 saja tidak cukup: /health menjawab 200 juga saat engine tidak bisa dimuat.
#    `model_loaded` berlaku per worker; ulangi beberapa kali bila worker lebih dari satu.

# 2. Tanpa kunci harus ditolak. Kalau ini menjawab 200, FSA_API_KEYS tidak terbaca.
curl -s -o /dev/null -w '%{http_code}\n' \
  -X POST https://face-api.example.com/api/v1/liveness/challenge
#    -> 401

# 3. Dengan kunci harus memberi aksi.
curl -s -X POST https://face-api.example.com/api/v1/liveness/challenge \
  -H "X-API-Key: $FSA_KEY" | jq '.actions[].action'

# 4. Halaman demo dan dokumentasi tidak boleh terbuka.
for path in / /demo /docs /redoc /openapi.json; do
  curl -s -o /dev/null -w "$path %{http_code}\n" "https://face-api.example.com$path"
done
#    -> semuanya 404
```

Untuk pemasangan lengkap (Face + Speech + OCR di belakang nginx), `scripts/smoke_deploy.py`
menjalankan semua ini dan lebih banyak — lihat [Modul Speech → Deployment](#deployment).

Pemeriksaan nomor 2 adalah yang paling mudah terlewat. Servis yang `FSA_API_KEYS`-nya gagal
terbaca **tidak** menjadi terbuka — ia menjawab `503 api_keys_not_configured` untuk
semuanya — jadi kegagalannya terlihat sebagai "servis mati", bukan sebagai lubang. Yang
justru berbahaya adalah `FSA_DEBUG=true` tertinggal: itulah satu-satunya keadaan yang
membuat permintaan tanpa kunci dilayani.

### 7. Daftar periksa sebelum go-live

**Semua runtime**

- [ ] `scripts/check_deploy_env.py --env-file <berkas> --role <role>` keluar 0 untuk setiap berkas env yang dipasang
- [ ] Setiap berkas env ber-mode `600` dan dimiliki `faceapi`; `FSA_DEBUG=false`
- [ ] `FSA_API_KEYS` terisi dengan kunci buatan sendiri (bukan `GANTI-DENGAN-KUNCI-ACAK`), satu kunci per runtime, dan kunci yang sama ada di sisi pemanggil
- [ ] TLS aktif — yang lewat di sini adalah foto wajah, suara, dan dokumen orang
- [ ] `/`, `/demo`, `/docs`, `/redoc`, dan `/openapi.json` menjawab 404 lewat nginx
- [ ] Zona per-pengirim (`fsa_sender`) diberi laju di atas total trafik server Laravel, atau alamat server itu didaftarkan di blok `geo`
- [ ] Nama server tidak terbuka ke internet bila pemanggilnya hanya server Laravel

**Face**

- [ ] `FSA_FACE_PROVIDER` ditulis eksplisit
- [ ] Model sudah diprovision ke `FSA_FACE_MODEL_DIR` (`scripts/provision_face_models.py`), dan `/health` menjawab `model_loaded: true` di setiap worker
- [ ] Lisensi model Face sudah diputuskan: `FSA_FACE_MODEL_LICENSE_ACK` hanya diisi setelah tinjauan (lihat "Face engine" — hak komersial SFace/YuNet tidak terverifikasi; `buffalo_l` non-komersial)
- [ ] `FSA_CHALLENGE_SECRET` terisi dan identik di semua worker (bila ada yang memanggil `/liveness/*`)
- [ ] Tidak ada angka `buffalo_l` (`0.38`, `0.03`, `0.55`) yang tertinggal di `.env` untuk engine SFace, kecuali memang dikalibrasi
- [ ] `client_max_body_size` minimal `128m` untuk `/api/v1/face/` dan `/api/v1/liveness/`
- [ ] Sisi pemanggil sudah meninjau [daftar serah terima](#embedding-migrasi-dan-serah-terima-ke-aplikasi-pemanggil) — terutama garis auto-accept, yang berada pada skala skor engine lama

**Speech** (bila dipasang)

- [ ] Model STT sudah diprovision (`scripts/provision_stt_model.py --env-file /opt/face-api/speech.env`) dan unit berjalan dengan `HF_HUB_OFFLINE=1`
- [ ] Keputusan soal TTS sudah diambil: teks yang disintesis dikirim ke penyedia online; `FSA_TTS_ENABLED=false` di `speech.env` mematikannya
- [ ] `FSA_STT_MAX_AUDIO_SECONDS` cukup pendek sehingga satu transkripsi selesai di bawah `proxy_read_timeout` (120 detik) pada mesin itu
- [ ] `/api/v1/speech/capabilities` (dengan kunci) melaporkan fitur dan batas yang dimaksud

**OCR** (bila dipasang)

- [ ] Tesseract terpasang dari sistem operasi dan data bahasa diprovision sebagai pengguna layanan (`scripts/provision_ocr_languages.py --env-file /opt/face-api/ocr.env`)
- [ ] `GET /api/v1/ocr/ready` menjawab 200
- [ ] `proxy_read_timeout`, `TimeoutStopSec`, dan timeout pemanggil berada di atas permintaan OCR terpanjang — dan dinaikkan bersama bila salah satu tenggat di `ocr.env` dinaikkan
- [ ] Model semantik (bila dinyalakan) sudah ditinjau lisensinya; bawaannya mati
- [ ] Di host 1 vCPU / 1 GB: mulai dari `deploy/env/ocr-low-resource.env.example`, bukan `.env.example`, dan drop-in `low-resource.conf` terpasang

### 8. Operasi harian

- **Log.** Semuanya ke stdout, jadi `journalctl -u fsa-face` sudah cukup. Tiap permintaan
  menulis satu baris ringkasan: label kunci pemanggil, decision, skor, jumlah frame, durasi.
  Tidak ada foto, tidak ada kunci, dan tidak ada embedding yang ikut tertulis.
- **Memutar kunci.** Tambahkan kunci baru di samping yang lama
  (`FSA_API_KEYS=lama:…,baru:…`), restart, pindahkan Laravel ke kunci baru, lalu hapus yang
  lama dan restart lagi. Dua langkah, tanpa jeda layanan.
- **Update.** Bukan sekadar `git pull` lalu restart: periksa berkas env dengan kode yang baru
  **sebelum** restart — lihat [Memperbarui deployment yang sudah berjalan](#9-memperbarui-deployment-yang-sudah-berjalan).
  Restart memutus permintaan yang sedang berjalan; lakukan saat sepi, atau jalankan dua instance
  bergantian di belakang load balancer.
- **Yang perlu di-backup: hanya `.env`.** Servis ini stateless; sisanya bisa dibangun ulang
  dari repo dan unduhan model.

### 9. Memperbarui deployment yang sudah berjalan

Servis ini memberi tahu apa yang salah **satu per satu, dan hanya kepada sebuah permintaan**: ia
boot, `/health` menjawab 200, lalu permintaan pertama ditolak dengan satu alasan; diperbaiki,
restart, alasan berikutnya muncul. Karena itu berkas env diperiksa lebih dulu, dengan kode yang
baru, oleh skrip yang menyebut **semua** masalahnya sekaligus dan tidak menjalankan apa pun:

```bash
cd /opt/face-api/app
sudo -u faceapi git pull
sudo -u faceapi /opt/face-api/venv/bin/pip install -r requirements.txt

# SEBELUM restart. Exit 0 = tidak ada yang menghalangi; 1 = ada ERROR; 2 = berkas tak terbaca.
sudo -u faceapi /opt/face-api/venv/bin/python scripts/check_deploy_env.py \
    --env-file /opt/face-api/app/.env --role face
# bila terpasang:
#   ... --env-file /opt/face-api/speech.env --role speech
#   ... --env-file /opt/face-api/ocr.env    --role ocr

# Perbaiki setiap ERROR, ulangi sampai exit 0, baru:
sudo systemctl restart fsa-face          # atau face-api, sesuai nama unit yang terpasang
```

`scripts/check_deploy_env.py` membaca berkas itu seperti systemd membacanya (di bawah nilai bawaan
`Environment=` unit, di atasnya variabel yang dipatok unit), membangun `Settings` aplikasi darinya
saja — bukan dari `.env` direktori tempat ia dijalankan, bukan dari variabel shell — lalu
melaporkan: nilai yang tidak bisa di-parse, semua masalah pemeriksaan boot role itu, semua alasan
engine role itu akan menolak dimuat (diperiksa di disk), kunci yang tidak dikenal aplikasi (salah
ketik atau setting versi lama — aplikasi sendiri mengabaikannya tanpa suara), dan setting Face
milik engine sebelumnya. Ia tidak memuat model, tidak membuka jaringan, dan tidak pernah mencetak
nilai `FSA_API_KEYS` maupun `FSA_CHALLENGE_SECRET`. WARN tidak menggagalkan; bacalah tetap.

Bila template di `deploy/` ikut berubah, pasang ulang juga: salin unit lalu
`systemctl daemon-reload`; salin `fsa-zones.conf` dan `fsa.conf`, `nginx -t`, lalu
`systemctl reload nginx`.

#### Migrasi deployment yang dipasang sebelum engine Face diganti

`.env` yang ditulis untuk `buffalo_l` tidak menyebut `FSA_FACE_PROVIDER`, jadi setelah update ia
diam-diam menjalankan engine bawaan yang baru (YuNet + SFace) — yang menolak dimuat. Servis tetap
boot dan `/health` tetap 200, tetapi **setiap verifikasi wajah dijawab `503 engine_unavailable`**
sampai tiga hal ini ada. Tidak ada fallback otomatis ke engine lama, dan itu disengaja: embedding
keduanya tidak sebanding.

**1. Pilih provider, dan tuliskan.** Salah satu:

```dotenv
FSA_FACE_PROVIDER=opencv_sface     # engine bawaan sekarang; lanjut ke langkah 2 dan 3
# atau, untuk tetap di engine lama selama masa peralihan:
FSA_FACE_PROVIDER=insightface      # + pip install -r requirements-legacy-insightface.txt
```

Tetap di `insightface` berarti tidak ada yang berubah bagi pemanggil (skor, ambang, aksi liveness
sama) — dan bobotnya tetap non-komersial. Pindah ke `opencv_sface` berarti skor berada pada skala
lain: baca [serah terima ke aplikasi pemanggil](#embedding-migrasi-dan-serah-terima-ke-aplikasi-pemanggil)
sebelum melakukannya di produksi.

**2. Sediakan model dan tunjuk direktorinya** (sekali, dari mesin yang punya jaringan; atau salin
direktorinya):

```bash
sudo -u faceapi /opt/face-api/venv/bin/python scripts/provision_face_models.py \
    --dir /opt/face-api/models/face --check-load
```

```dotenv
FSA_FACE_MODEL_DIR=/opt/face-api/models/face
```

**3. Putuskan soal lisensi.** `FSA_FACE_MODEL_LICENSE_ACK` kosong = model tidak dimuat. Isinya
kalimat tetap `LICENSE_ACK` di `app/services/face_models.py`, dan mengisinya adalah **keputusan
operator** menerima bahwa hak pakai komersial bobotnya tidak terverifikasi — bukan langkah teknis,
dan tidak diisi oleh skrip mana pun. Lihat "Face engine → Status lisensi komersial".

Lalu dua hal yang terbawa dari `.env` lama:

- **Daftar aksi liveness.** `open_mouth` dan `blink` diukur dari 68 titik wajah; YuNet hanya punya
  5. Hapus keduanya dari `FSA_CHALLENGE_ACTIONS`, atau hapus barisnya supaya bawaan provider
  (`turn_left,turn_right,look_up,look_down`) yang berlaku. Selama masih ada, engine menolak dimuat
  (`challenge_actions_need_landmarks`).
- **Ambang.** `FSA_MATCH_THRESHOLD=0.38`, `FSA_FRAME_MATCH_THRESHOLD=0.38`,
  `FSA_INCONCLUSIVE_BAND=0.03`, dan `FSA_MIN_DET_SCORE=0.55` adalah angka `buffalo_l` yang dulu
  tertulis di `.env.example`. Nilai eksplisit mengalahkan kalibrasi SFace (0,35 / 0,35 / 0,02 /
  0,85) tanpa menggagalkan apa pun — hanya peringatan di log. Hapus baris-baris itu kecuali
  memang dikalibrasi pada engine ini. `FSA_MODEL_PACK`, `FSA_MODEL_ROOT`, `FSA_CTX_ID`, dan
  `FSA_ENABLE_LANDMARKS` tidak dibaca engine baru; hapus.

**Apa yang dikatakan `/health`, dan apa yang tidak.** Ia menjawab 200 selama proses hidup, apa pun
keadaan engine. `model` menyebut engine yang **dikonfigurasi** (`yunet-2023mar+sface-2021dec` atau
`buffalo_l`), jadi dari situ terlihat provider mana yang aktif. `model_loaded` berlaku **per
worker** dan baru `true` setelah worker itu memuat model; `false` tidak menyebut sebabnya — sebabnya
ada di log (`journalctl -u fsa-face`) dan di keluaran `check_deploy_env.py`. Setelah restart, tunggu
`model_loaded: true`, lalu jalankan satu verifikasi sungguhan dari sisi pemanggil
(`php artisan hrms:check-face` di tenancy-app hanya membaca `/health`; ia tidak membuktikan sebuah
verifikasi berhasil).

---

## Batasan yang perlu diketahui

- **Jangan jalankan service ini tanpa reverse proxy di depannya.** FastAPI mem-parse dan
  men-spool seluruh body multipart *sebelum* API key diperiksa, jadi permintaan tanpa kunci
  tetap memakai disk dan CPU sebesar ukuran bodynya. Aplikasi Face dan Speech sendiri tidak
  punya batas ukuran body (OCR menolak dari kepala permintaan). Yang membatasinya ada di nginx,
  dan masing-masing membatasi hal yang berbeda: `client_max_body_size` membatasi **ukuran** satu
  body; zona per-pengirim (`fsa_sender`, dikunci pada alamat klien) membatasi **berapa banyak**
  permintaan dan `limit_conn` berapa yang **bersamaan** dari satu alamat. Zona per-workspace
  (`faceapi`/`speech`/`ocr`) **tidak** membatasi pengirim tanpa kunci: zona itu dikunci pada
  header `X-API-Key` dan `X-Tenant`, jadi tanpa kunci tidak dihitung dan kunci karangan mendapat
  ember sendiri. Banjir dari banyak alamat sekaligus tidak dibatasi apa pun di sini — itu sebabnya
  nama server sebaiknya tidak terbuka ke internet bila pemanggilnya hanya server Laravel.
- **Klip dengan fps tinggi hanya dibaca sampai batas decode.** `FSA_MAX_VIDEO_SECONDS` (60
  detik) dan `FSA_MAX_DECODED_FRAMES` (1800 frame) hanya sejalan pada 30 fps. Klip 60 fps
  berdurasi 40 detik lolos batas durasi tetapi dibaca hanya 30 detik pertamanya. Sampel
  frame disebar di bagian yang dibaca, dan responsnya memuat peringatan di `warnings`
  (menyebut `FSA_MAX_DECODED_FRAMES`) — gerakan liveness yang terjadi setelah titik itu tidak
  pernah dilihat. Naikkan batas itu bila kameranya memang fps tinggi.
- **Klien yang memutus koneksi menghentikan pekerjaan sejauh yang aman — bukan lebih.**
  Starlette tidak membatalkan handler saat klien pergi, jadi service memeriksanya sendiri
  (setiap 0,25 detik). Request yang masih **mengantre** dibuang tanpa pernah mengambil slot;
  request yang sedang berjalan **berhenti sebelum panggilan model berikutnya** (kerja
  kooperatif, di antara dua panggilan native). Satu panggilan native yang sedang berjalan —
  deteksi satu foto, atau decode satu klip — **tidak bisa diinterupsi** (ONNX Runtime/OpenCV),
  jadi ia diselesaikan dan hasilnya dibuang; slot-nya dilepas tepat sekali setelah panggilan
  itu selesai, tidak lebih awal. Ini **bukan** hard cancellation. Jawabannya `499
  client_disconnected` (tak ada yang membacanya) dan satu baris log menyebut route, tahap
  (`queued`/`running`), dan lamanya — tanpa payload. Saat shutdown, uvicorn menyelesaikan
  request yang sedang berjalan sebelum berhenti.
- **Liveness ini bukan anti-spoofing lengkap.** Challenge-response menghadang serangan paling
  umum (foto diangkat, video lama diputar ulang), tapi tidak menghadang deepfake real-time
  atau orang yang benar-benar mengikuti instruksi sambil menyamar. Untuk risiko tinggi,
  tambahkan model anti-spoof (texture/depth) atau verifikasi manual.
- **Token bisa dipakai ulang selama masih berlaku.** Servisnya stateless, jadi ia tidak tahu
  sebuah token sudah dipakai. Simpan `challenge_id` di sisi pemanggil dan tolak yang kedua.
  tenancy-app melakukannya dengan indeks unik pada `attendance_face_verifications`, ditulis
  sebelum permintaan ini dikirim — lihat bagian integrasi. Yang harus diklaim adalah
  `challenge_id` **milik token itu sendiri**, dibaca dari payload token, bukan dari
  field terpisah yang dikirim klien: id pilihan pemanggil membuat satu token sah
  bisa dibelanjakan dengan berapa pun id, yang artinya sekali pakai hanya pada
  namanya. Respons `/face/verify` menyebutkan `liveness.challenge_id` supaya
  klaim itu bisa diperiksa ulang. Pendekkan juga `FSA_CHALLENGE_TTL_SECONDS`.
- **Bukan keputusan final.** Untuk kasus berisiko tinggi, perlakukan `inconclusive` sebagai
  antrean review manusia, bukan penolakan otomatis.
- `blink` paling tidak andal dari semua aksi: kedipan berlangsung ~0,2 detik sementara video
  hanya di-sample sekitar 10 fps. Ia tidak masuk kolam aksi default; aktifkan hanya kalau
  `FSA_LIVENESS_MAX_SAMPLED_FRAMES` dinaikkan dan klipnya pendek.
- Akurasi turun pada wajah kecil (< 40 px), backlight kuat, masker, atau sudut ekstrem.
  `warnings` di respons memberi tahu kondisi ini.
- Bobot Face: YuNet + SFace (bawaan) berstatus lisensi **tidak terverifikasi** untuk komersial; `buffalo_l`
  (provider lama) non-komersial dari InsightFace. Keduanya perlu tinjauan sebelum produk komersial.
- Data biometrik: meski tidak ada yang disimpan di sini, log akses dan aturan retensi tetap
  jadi tanggung jawab aplikasi pemanggil.
- **Speech sinkron.** Satu transkripsi dijawab dalam request yang sama; panjangnya dibatasi
  `FSA_STT_MAX_AUDIO_SECONDS`, bukan kesabaran pemanggil. Ini bukan platform transkripsi
  jangka panjang.
- **TTS memakai layanan online Microsoft Edge.** Teks yang disintesis dikirim ke penyedia
  itu; untuk teks yang tidak boleh keluar, konfigurasikan penyedia lain di balik Protocol
  yang sama.
- **Akurasi STT diukur pada ucapan yang dibaca**, bukan percakapan. Ukur ulang dengan
  rekaman dari penggunaan nyata sebelum mengandalkan angka WER di atas.
