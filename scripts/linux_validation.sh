#!/usr/bin/env bash
# Linux validation: the merge gate (matrix), the STT benchmark, and a staging
# deployment smoke test of all three runtimes (Face, Speech, OCR).
#
# NOT YET EXECUTED ON LINUX. This script was rewritten after the default Face
# engine changed (InsightFace buffalo_l -> OpenCV YuNet + SFace) on a machine
# with no Linux, no systemd and no nginx. It passes `bash -n`, its argument
# handling and the Python it delegates to (scripts/validation_helpers.py) are
# covered by tests/test_ops_scripts.py, and nothing else about it has been
# run. Expect to fix something on the first real run, and say what in the
# results you send back.
#
# Run from a checkout on Ubuntu 24.04 x86_64 - the production platform. A
# result from any other machine is not the merge gate, so anything but Linux
# is refused unless ALLOW_NON_LINUX=1.
#
#   scripts/linux_validation.sh matrix [python3.10 python3.11 python3.12]
#   scripts/linux_validation.sh benchmark [python3.12]
#   sudo CONFIRM_THROWAWAY_HOST=yes FSA_FACE_MODEL_LICENSE_ACK='<sentence>' \
#        FSA_SMOKE_IMAGES=/path/to/photos scripts/linux_validation.sh staging
#
#   matrix     per interpreter, in fresh venvs under $WORK: the full install,
#              a package-by-package comparison with the base commit's install,
#              pip check, imports and versions, ruff, the Speech, Face, OCR and
#              full suites, the suite again on the light install
#              (requirements-test.txt), the real Face smoke, the offline real
#              Speech smoke and the OCR engine with its language data. Changes
#              nothing outside $WORK and the download caches.
#   benchmark  base and small, int8, on real Indonesian speech, at every core
#              (and 2 threads when there are more); memory, CPU, latency
#              model, WER/CER. FACE_MEMORY=1 also measures the Face engine.
#              Run it on a spare VM of the production instance type, not on
#              the live server: it saturates the CPU and loads a model.
#   staging    DEPLOYS ONTO THIS HOST as the README documents - user faceapi,
#              /opt/face-api, the three systemd units, nginx - then runs
#              scripts/smoke_deploy.py --systemd. For a throwaway VM only.
#              Validates the templates as shipped: no resource limits applied.
#
# What only the operator can supply, and this script never does:
#
#   FSA_FACE_MODEL_LICENSE_ACK  the acknowledgement sentence of the default
#       Face models (README, "Face engine"). Their commercial terms are
#       unverified; loading them is a decision. Without it the Face smoke is
#       SKIPPED in `matrix` and `staging` refuses to start.
#   FSA_FACE_MODEL_DIR          where the two model files are (`matrix`,
#       `benchmark`): the directory scripts/provision_face_models.py filled.
#       `staging` provisions its own under /opt/face-api/models/face.
#   FSA_SMOKE_IMAGES            a directory with the two photographs
#       scripts/smoke_face.py describes. The repository holds none.
#
# The legacy provider (InsightFace buffalo_l) is not installed, imported or
# measured unless LEGACY_INSIGHTFACE=1. With it, `matrix` also installs
# requirements-legacy-insightface.txt (insightface builds from its sdist),
# and compares that provider's scores between the base commit and this one.
# Scores of the two engines are never compared with each other.
#
# Other knobs: BASE_COMMIT (the Face-only commit packages are compared with,
# default f1f002f), FACE_BASE_COMMIT (the commit default-engine scores are
# compared with, default 1a9ffa7, the one that introduced the engine),
# RESULTS, WORK, CORPUS_CACHE, STT_MODEL_ROOT, MODELS, REPEAT, STAGED_MODEL.
#
# Python 3.10 and 3.11 on Ubuntu 24.04 come from the deadsnakes PPA:
#   sudo add-apt-repository ppa:deadsnakes/ppa
#   sudo apt install python3.10-venv python3.10-dev python3.11-venv python3.11-dev
#
# Results: validation-results/<timestamp>/ - send that directory back, whole.
set -euo pipefail

usage() {
    printf 'usage: scripts/linux_validation.sh matrix [python...] | benchmark [python] | staging\n\n'
    # The comment block above, without the shebang and the `#`.
    awk 'NR == 1 { next } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "$0"
}

refuse() {  # message... - a command line or a host this cannot be used on. Creates nothing.
    printf 'linux_validation.sh: %s\n\n' "$*" >&2
    printf 'usage: scripts/linux_validation.sh matrix [python...] | benchmark [python] | staging\n' >&2
    printf '       (the header of the script says what each does and needs)\n' >&2
    exit 2
}

# --- arguments and gates: everything that can refuse does so before anything is created ---------

MODE="${1:-}"
case "$MODE" in
    matrix | benchmark | staging) shift ;;
    -h | --help)
        usage
        exit 0
        ;;
    "") refuse "no mode given" ;;
    *) refuse "unknown mode '$MODE'" ;;
esac

LEGACY_INSIGHTFACE="${LEGACY_INSIGHTFACE:-0}"

if [ "$MODE" = benchmark ] && [ "$#" -gt 1 ]; then
    refuse "benchmark takes at most one interpreter"
fi
if [ "$MODE" = staging ] && [ "$#" -gt 0 ]; then
    refuse "staging takes no arguments"
fi
if [ "$(uname -s)" != Linux ] && [ "${ALLOW_NON_LINUX:-0}" != 1 ]; then
    refuse "this is $(uname -s); results from anything but Linux are not the gate (ALLOW_NON_LINUX=1 to run anyway)"
fi
if [ "$MODE" = staging ]; then
    [ "$(id -u)" -eq 0 ] || refuse "staging needs root (sudo)"
    [ "${CONFIRM_THROWAWAY_HOST:-}" = yes ] || refuse \
        "staging installs users, systemd units and nginx on THIS host; run it on a throwaway VM with CONFIRM_THROWAWAY_HOST=yes"
    [ -n "${FSA_FACE_MODEL_LICENSE_ACK:-}" ] || refuse \
        "staging loads the default Face models, which needs the operator's acknowledgement: pass FSA_FACE_MODEL_LICENSE_ACK (README, 'Face engine'). It is never filled in here."
    [ -n "${FSA_SMOKE_IMAGES:-}" ] && [ -d "${FSA_SMOKE_IMAGES:-}" ] || refuse \
        "staging sends real photographs: FSA_SMOKE_IMAGES must name a directory with the two files scripts/smoke_face.py describes"
fi

# --- from here on, things are created -----------------------------------------------------------

REPO="$(cd "$(dirname "$0")/.." && pwd)"
BASE_COMMIT="${BASE_COMMIT:-f1f002f}"
FACE_BASE_COMMIT="${FACE_BASE_COMMIT:-1a9ffa7}"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
RESULTS="${RESULTS:-$REPO/validation-results/$STAMP}"
WORK="${WORK:-$HOME/.cache/fsa-validation}"
CORPUS_CACHE="${CORPUS_CACHE:-$WORK/corpus-cache}"
STT_MODEL_ROOT="${STT_MODEL_ROOT:-$WORK/models}"
mkdir -p "$RESULTS" "$WORK" "$CORPUS_CACHE" "$STT_MODEL_ROOT"
cd "$REPO"

log() { printf '\n=== %s\n' "$*"; }

skipped() {  # out-file reason... - said once, loudly, and written where the results go
    local file="$1"
    shift
    printf 'SKIPPED %s\n' "$*" | tee -a "$file" "$RESULTS/summary.txt"
}

record_host() {
    {
        echo "date: $STAMP"
        echo "commit: $(git rev-parse HEAD)"
        echo "branch: $(git rev-parse --abbrev-ref HEAD)"
        echo "dirty: $(git status --porcelain | wc -l) files"
        echo "legacy insightface: $LEGACY_INSIGHTFACE"
        uname -a
        grep PRETTY_NAME /etc/os-release || true
        lscpu | grep -E 'Model name|^CPU\(s\)|Thread|Core|Socket' || true
        free -h | head -2 || true
        command -v tesseract > /dev/null && tesseract --version 2>&1 | head -1 || echo "tesseract: not installed"
    } > "$RESULTS/host.txt"
}

corpus() {
    local python="$1"
    if [ ! -f "$WORK/corpus/manifest.json" ]; then
        "$python" scripts/build_stt_corpus.py "$WORK/corpus" --cache "$CORPUS_CACHE" > "$RESULTS/corpus.txt"
    fi
    cp "$WORK/corpus/manifest.json" "$RESULTS/corpus-manifest.json"
}

tree_of() {  # commit directory - the files of a commit, without touching this repository's .git
    local commit="$1" tree="$2"
    rm -rf "$tree"
    mkdir -p "$tree"
    git archive "$commit" | tar -x -C "$tree"
}

install_feature() {  # venv python-binary out-dir
    local venv="$1" python="$2" out="$3"
    rm -rf "$venv"
    "$python" -m venv "$venv"
    "$venv/bin/pip" install -q --no-cache-dir --upgrade pip
    "$venv/bin/pip" install --no-cache-dir -r requirements-dev.txt > "$out/install.log" 2>&1
    "$venv/bin/pip" freeze > "$out/freeze-feature.txt"
}

install_light() {  # venv python-binary out-dir - what `make install-test` gives
    local venv="$1" python="$2" out="$3"
    rm -rf "$venv"
    "$python" -m venv "$venv"
    "$venv/bin/pip" install -q --no-cache-dir --upgrade pip
    "$venv/bin/pip" install --no-cache-dir -r requirements-test.txt > "$out/install-light.log" 2>&1
    "$venv/bin/pip" freeze > "$out/freeze-light.txt"
}

install_base() {  # venv python-binary out-dir
    # The Face-only install of the base commit - without its model package, unless the legacy
    # provider is under test: that package left the default install on purpose, and comparing
    # against an install that still has it would report the removal as drift.
    local venv="$1" python="$2" out="$3" requirements="$WORK/base-requirements"
    mkdir -p "$requirements"
    git show "$BASE_COMMIT:requirements.txt" > "$requirements/requirements.all.txt"
    git show "$BASE_COMMIT:requirements-dev.txt" > "$requirements/requirements-dev.txt"
    if [ "$LEGACY_INSIGHTFACE" = 1 ]; then
        cp "$requirements/requirements.all.txt" "$requirements/requirements.txt"
    else
        # `|| true`: grep exits 1 when it prints nothing, which is not a failure here.
        grep -v -i '^insightface' "$requirements/requirements.all.txt" > "$requirements/requirements.txt" || true
    fi
    rm -rf "$venv"
    "$python" -m venv "$venv"
    "$venv/bin/pip" install -q --upgrade pip
    if [ "$LEGACY_INSIGHTFACE" = 1 ]; then
        "$venv/bin/pip" install -q "cython<3.1" "numpy<2.3"
    fi
    "$venv/bin/pip" install -q -r "$requirements/requirements-dev.txt"
    "$venv/bin/pip" freeze > "$out/freeze-base.txt"
}

legacy_install() {  # venv out-dir - LEGACY_INSIGHTFACE=1 only: the old provider, from its sdist
    local venv="$1" out="$2"
    # No cache: a cached wheel would hide whether insightface still compiles on this interpreter.
    "$venv/bin/pip" install -q --no-cache-dir "cython<3.1" "numpy<2.3"
    "$venv/bin/pip" install --no-cache-dir -r requirements-legacy-insightface.txt > "$out/install-legacy.log" 2>&1
    # Empty when pip found a wheel: recorded either way, and `|| true` keeps an empty result
    # from being an error under `set -o pipefail`.
    grep -E "Building wheel for insightface" "$out/install-legacy.log" > "$out/insightface-build.txt" || true
    "$venv/bin/pip" freeze > "$out/freeze-feature-legacy.txt"
}

versions() {  # venv - imports the native libraries; the legacy package only when it was installed
    if [ "$LEGACY_INSIGHTFACE" = 1 ]; then
        "$1/bin/python" scripts/validation_helpers.py versions --legacy
    else
        "$1/bin/python" scripts/validation_helpers.py versions
    fi
}

face_smoke() {  # venv out-dir - the default engine: this commit twice, and against its base
    local venv="$1" out="$2" tree="$WORK/face-base-tree"
    if [ -z "${FSA_FACE_MODEL_DIR:-}" ] || [ -z "${FSA_FACE_MODEL_LICENSE_ACK:-}" ] || [ -z "${FSA_SMOKE_IMAGES:-}" ]; then
        skipped "$out/face-regression.txt" \
            "real Face smoke: needs FSA_FACE_MODEL_DIR (provisioned), FSA_FACE_MODEL_LICENSE_ACK (the operator's own) and FSA_SMOKE_IMAGES"
        return 0
    fi
    local files=("$out/face-feature.json" "$out/face-feature-av-first.json")
    # One engine, one tree, two import orders: the scores have to be identical.
    FSA_FACE_PROVIDER=opencv_sface PYTHONPATH="$REPO" "$venv/bin/python" scripts/smoke_face.py \
        --output "$out/face-feature.json" > /dev/null
    FSA_FACE_PROVIDER=opencv_sface PYTHONPATH="$REPO" "$venv/bin/python" scripts/smoke_face.py \
        --preimport av --output "$out/face-feature-av-first.json" > /dev/null
    # Against the base commit only when that commit has the same engine. Scores of two
    # different engines are not comparable, and are not compared.
    if git cat-file -e "$FACE_BASE_COMMIT:app/services/face_opencv.py" 2> /dev/null; then
        tree_of "$FACE_BASE_COMMIT" "$tree"
        FSA_FACE_PROVIDER=opencv_sface PYTHONPATH="$tree" "$venv/bin/python" scripts/smoke_face.py \
            --output "$out/face-base.json" > /dev/null
        files+=("$out/face-base.json")
    else
        skipped "$out/face-regression.txt" \
            "base-against-feature Face scores: $FACE_BASE_COMMIT predates the OpenCV engine"
    fi
    "$venv/bin/python" scripts/validation_helpers.py same-scores "${files[@]}" | tee "$out/face-regression.json"
}

legacy_face_smoke() {  # venv out-dir - LEGACY_INSIGHTFACE=1 only: buffalo_l, base against feature
    local venv="$1" out="$2" tree="$WORK/legacy-base-tree"
    tree_of "$BASE_COMMIT" "$tree"
    # The base commit knows one engine and ignores FSA_FACE_PROVIDER; this commit is told to
    # use the same one. Same model on both sides, so the scores have to be identical.
    FSA_FACE_PROVIDER=insightface PYTHONPATH="$tree" "$venv/bin/python" scripts/smoke_face.py \
        --output "$out/legacy-face-base.json" > /dev/null
    FSA_FACE_PROVIDER=insightface PYTHONPATH="$REPO" "$venv/bin/python" scripts/smoke_face.py \
        --output "$out/legacy-face-feature.json" > /dev/null
    FSA_FACE_PROVIDER=insightface PYTHONPATH="$REPO" "$venv/bin/python" scripts/smoke_face.py \
        --preimport av --output "$out/legacy-face-feature-av-first.json" > /dev/null
    "$venv/bin/python" scripts/validation_helpers.py same-scores "$out/legacy-face-base.json" \
        "$out/legacy-face-feature.json" "$out/legacy-face-feature-av-first.json" \
        | tee "$out/legacy-face-regression.json"
}

speech_smoke() {  # venv out-dir
    local venv="$1" out="$2" env_file="$WORK/speech.env"
    cat > "$env_file" << EOF
FSA_STT_ENABLED=true
FSA_STT_MODEL=small
FSA_STT_COMPUTE_TYPE=int8
FSA_STT_MODEL_ROOT=$STT_MODEL_ROOT
FSA_STT_DEFAULT_LANGUAGE=id
EOF
    "$venv/bin/python" scripts/provision_stt_model.py --env-file "$env_file" > "$out/provision.json"
    HF_HUB_OFFLINE=1 FSA_STT_MODEL=small FSA_STT_MODEL_ROOT="$STT_MODEL_ROOT" \
        "$venv/bin/python" scripts/smoke_speech.py \
        --audio "$WORK/corpus/pendek_pria/02.wav" --reference "$WORK/corpus/pendek_pria/02.txt" \
        --output "$out/speech-smoke.json" > /dev/null
}

ocr_smoke() {  # venv out-dir - the real engine and its language data, not a document corpus
    local venv="$1" out="$2" env_file="$WORK/ocr.env"
    if ! command -v tesseract > /dev/null; then
        skipped "$out/ocr.txt" "real OCR engine: tesseract is not installed (sudo apt install tesseract-ocr)"
        return 0
    fi
    cat > "$env_file" << EOF
FSA_OCR_ENABLED=true
FSA_OCR_TESSDATA_DIR=$WORK/tessdata
FSA_OCR_DEFAULT_LANGUAGES=ind,eng
FSA_OCR_ALLOWED_LANGUAGES=ind,eng
EOF
    # Downloads the pinned language data, checks each hash, then asks the real Tesseract which
    # languages it has: non-zero unless the OCR runtime would be ready.
    "$venv/bin/python" scripts/provision_ocr_languages.py --env-file "$env_file" | tee "$out/ocr-provision.json"
}

run_matrix() {
    local pythons=("$@") failed=()
    [ ${#pythons[@]} -gt 0 ] || pythons=(python3.10 python3.11 python3.12)
    record_host
    for name in "${pythons[@]}"; do
        local python out venv status
        python="$(command -v "$name" || true)"
        if [ -z "$python" ]; then
            echo "$name: not installed - see the header of this script" | tee -a "$RESULTS/summary.txt"
            failed+=("$name:missing")
            continue
        fi
        out="$RESULTS/matrix-$name"
        venv="$WORK/venv-$name"
        mkdir -p "$out"
        log "$name: install"
        # Not `if ( ... )`: bash ignores `set -e` inside anything whose status is
        # being tested, so a failed step would not stop the ones after it.
        set +e
        (
            set -e
            install_feature "$venv" "$python" "$out"
            install_base "$WORK/base-venv-$name" "$python" "$out"
            log "$name: dependency drift against $BASE_COMMIT"
            "$venv/bin/python" scripts/validation_helpers.py drift \
                "$out/freeze-base.txt" "$out/freeze-feature.txt" "$out/drift.json"
            log "$name: pip check, imports"
            "$venv/bin/pip" check | tee "$out/pip-check.txt"
            if [ "$LEGACY_INSIGHTFACE" = 1 ]; then
                log "$name: legacy provider (LEGACY_INSIGHTFACE=1)"
                legacy_install "$venv" "$out"
                "$venv/bin/pip" check | tee "$out/pip-check-legacy.txt"
            fi
            versions "$venv" | tee "$out/versions.json"
            log "$name: ruff, tests"
            "$venv/bin/ruff" check . | tee "$out/ruff.txt"
            "$venv/bin/python" -m pytest -p no:cacheprovider tests/test_speech_*.py \
                tests/test_audio_validation.py 2>&1 | tail -1 | tee "$out/pytest-speech.txt"
            "$venv/bin/python" -m pytest -p no:cacheprovider tests/test_access.py \
                tests/test_challenge.py tests/test_liveness.py tests/test_scoring.py \
                tests/test_settings.py tests/test_verify.py tests/test_verify_image.py \
                tests/test_video_sampler.py tests/test_face_*.py 2>&1 | tail -1 | tee "$out/pytest-face.txt"
            "$venv/bin/python" -m pytest -p no:cacheprovider tests/test_ocr_*.py 2>&1 | tail -1 \
                | tee "$out/pytest-ocr.txt"
            "$venv/bin/python" -m pytest -p no:cacheprovider 2>&1 | tail -1 | tee "$out/pytest-full.txt"
            log "$name: the suite on the light install (requirements-test.txt)"
            install_light "$WORK/light-venv-$name" "$python" "$out"
            "$WORK/light-venv-$name/bin/python" -m pytest -p no:cacheprovider 2>&1 | tail -1 \
                | tee "$out/pytest-light.txt"
            log "$name: real Face smoke (default engine)"
            face_smoke "$venv" "$out"
            if [ "$LEGACY_INSIGHTFACE" = 1 ]; then
                log "$name: real Face smoke, legacy provider, base against feature"
                legacy_face_smoke "$venv" "$out"
            fi
            log "$name: real Speech smoke, offline"
            corpus "$venv/bin/python"
            speech_smoke "$venv" "$out"
            log "$name: real OCR engine and language data"
            ocr_smoke "$venv" "$out"
        ) 2>&1 | tee "$out/run.log"
        status=${PIPESTATUS[0]}
        set -e
        if [ "$status" -eq 0 ]; then
            echo "$name: passed" | tee -a "$RESULTS/summary.txt"
        else
            echo "$name: FAILED (see $out/run.log)" | tee -a "$RESULTS/summary.txt"
            failed+=("$name")
        fi
    done
    if grep -q '^SKIPPED' "$RESULTS/summary.txt" 2> /dev/null; then
        echo "note: some checks were SKIPPED (above) - a pass without them is not the whole gate" \
            | tee -a "$RESULTS/summary.txt"
    fi
    [ ${#failed[@]} -eq 0 ] || {
        echo "matrix failed: ${failed[*]}"
        exit 1
    }
}

run_benchmark() {
    local python="${1:-python3.12}" venv="$WORK/venv-benchmark" out="$RESULTS/benchmark"
    record_host
    mkdir -p "$out"
    log "benchmark: install ($python)"
    rm -rf "$venv"
    "$python" -m venv "$venv"
    "$venv/bin/pip" install -q --upgrade pip
    "$venv/bin/pip" install -q -r requirements-dev.txt
    corpus "$venv/bin/python"
    # Thread counts the host can actually run: every core, and 2 when there
    # are more than 2. On a 1 vCPU host that is 1 - benchmarking 2 threads on
    # one core measures contention, not the model.
    local threads
    threads="$(nproc)"
    if [ "$(nproc)" -gt 2 ]; then
        threads="2 $(nproc)"
    fi
    log "benchmark: ${MODELS:-base small}, int8, threads $threads"
    # shellcheck disable=SC2086  # word splitting of the two lists is intended
    "$venv/bin/python" scripts/benchmark_stt.py "$WORK/corpus" \
        --models ${MODELS:-base small} --cpu-threads $threads --compute-type int8 \
        --model-root "$STT_MODEL_ROOT" --language id --repeat "${REPEAT:-3}" --show-text \
        --output "$out/benchmark.md" --json "$out/benchmark.json"
    # Loads the Face models. Opt-in: on a small host already running the Face
    # service, a second copy is memory the service may need.
    if [ "${FACE_MEMORY:-0}" = 1 ]; then
        log "benchmark: Face memory (default engine)"
        if [ -z "${FSA_FACE_MODEL_DIR:-}" ] || [ -z "${FSA_FACE_MODEL_LICENSE_ACK:-}" ] || [ -z "${FSA_SMOKE_IMAGES:-}" ]; then
            skipped "$out/face-memory.txt" \
                "Face memory: needs FSA_FACE_MODEL_DIR, FSA_FACE_MODEL_LICENSE_ACK (the operator's own) and FSA_SMOKE_IMAGES"
        else
            FSA_FACE_PROVIDER=opencv_sface PYTHONPATH="$REPO" "$venv/bin/python" scripts/smoke_face.py \
                --output "$out/face-memory.json" > /dev/null
        fi
    fi
}

wait_for() {  # url seconds - 0 when it answered 2xx in time
    local url="$1" seconds="$2"
    for _ in $(seq 1 "$seconds"); do
        if curl -sf "$url" > /dev/null; then
            return 0
        fi
        sleep 1
    done
    return 1
}

run_staging() {
    # Root, the confirmation, the acknowledgement and the photographs were checked at the top,
    # before anything was created.
    local model="${STAGED_MODEL:-small}" key out="$RESULTS/staging" app=/opt/face-api/app
    local python=/opt/face-api/venv/bin/python
    key="staging-$(python3 -c 'import secrets; print(secrets.token_urlsafe(16))')"
    mkdir -p "$out"
    record_host

    log "staging: packages (README step 1)"
    apt-get update -q
    apt-get install -y -q python3.12 python3.12-venv python3.12-dev build-essential \
        libglib2.0-0 libgomp1 nginx strace rsync curl openssl tesseract-ocr

    log "staging: code and venv (README step 2), runtime requirements only"
    id faceapi > /dev/null 2>&1 || useradd -r -m -d /opt/face-api -s /usr/sbin/nologin faceapi
    # No working directories for Speech and OCR: their units make their own (RuntimeDirectory).
    mkdir -p "$app" /opt/face-api/models/stt /opt/face-api/models/tessdata /opt/face-api/models/face
    rsync -a --delete --exclude .git --exclude validation-results --exclude .env ./ "$app/"
    chown -R faceapi:faceapi /opt/face-api
    sudo -u faceapi python3.12 -m venv /opt/face-api/venv
    sudo -u faceapi /opt/face-api/venv/bin/pip install -q --upgrade pip
    sudo -u faceapi /opt/face-api/venv/bin/pip install -q -r "$app/requirements.txt"
    sudo -u faceapi /opt/face-api/venv/bin/pip install -q httpx # the smoke test's client

    log "staging: configuration (README step 3), one key on all three runtimes"
    # One key on purpose: then only the separate nginx zones keep one runtime off another's budget.
    sudo -u faceapi cp "$app/.env.example" "$app/.env"
    sed -i -e "s|^FSA_API_KEYS=.*|FSA_API_KEYS=laravel:$key|" \
        -e "s|^FSA_CHALLENGE_SECRET=.*|FSA_CHALLENGE_SECRET=$key-hmac|" \
        -e "s|^FSA_FACE_MODEL_DIR=.*|FSA_FACE_MODEL_DIR=/opt/face-api/models/face|" "$app/.env"
    # The acknowledgement is the operator's, passed in the environment of this run. It is copied
    # as given - not completed, not corrected: a wrong sentence is a Face runtime that says so.
    python3 - "$app/.env" << 'EOF'
import os, sys
path = sys.argv[1]
lines = [line for line in open(path, encoding="utf-8") if not line.startswith("FSA_FACE_MODEL_LICENSE_ACK=")]
lines.append("FSA_FACE_MODEL_LICENSE_ACK=" + os.environ["FSA_FACE_MODEL_LICENSE_ACK"] + "\n")
open(path, "w", encoding="utf-8").writelines(lines)
EOF
    sed -e "s|^FSA_API_KEYS=.*|FSA_API_KEYS=laravel:$key|" -e "s|^FSA_STT_MODEL=.*|FSA_STT_MODEL=$model|" \
        deploy/env/speech.env.example > /opt/face-api/speech.env
    sed -e "s|^FSA_API_KEYS=.*|FSA_API_KEYS=laravel:$key|" \
        deploy/env/ocr.env.example > /opt/face-api/ocr.env
    chown faceapi:faceapi "$app/.env" /opt/face-api/speech.env /opt/face-api/ocr.env
    chmod 600 "$app/.env" /opt/face-api/speech.env /opt/face-api/ocr.env

    log "staging: provision models, as the service user"
    (cd "$app" && sudo -u faceapi "$python" scripts/provision_face_models.py \
        --dir /opt/face-api/models/face) | tee "$out/provision-face.json"
    (cd "$app" && sudo -u faceapi "$python" scripts/provision_stt_model.py \
        --env-file /opt/face-api/speech.env) | tee "$out/provision-stt.json"
    (cd "$app" && sudo -u faceapi "$python" scripts/provision_ocr_languages.py \
        --env-file /opt/face-api/ocr.env) | tee "$out/provision-ocr.json"

    log "staging: every env file, checked before anything starts"
    local role file
    for role in face speech ocr; do
        case "$role" in
            face) file="$app/.env" ;;
            *) file="/opt/face-api/$role.env" ;;
        esac
        (cd "$app" && sudo -u faceapi "$python" scripts/check_deploy_env.py \
            --env-file "$file" --role "$role") | tee "$out/check-env-$role.txt"
    done

    log "staging: systemd units as shipped"
    cp deploy/systemd/fsa-face.service deploy/systemd/fsa-speech.service \
        deploy/systemd/fsa-ocr.service /etc/systemd/system/
    systemd-analyze verify /etc/systemd/system/fsa-face.service \
        /etc/systemd/system/fsa-speech.service /etc/systemd/system/fsa-ocr.service
    systemctl daemon-reload
    systemctl enable --now fsa-face fsa-speech fsa-ocr
    local port
    for port in 8001 8002 8003; do
        wait_for "http://127.0.0.1:$port/api/v1/health" 120 || echo "port $port: /health did not answer in 120 s"
    done
    wait_for "http://127.0.0.1:8003/api/v1/ocr/ready" 30 || echo "OCR is not ready: $(curl -s http://127.0.0.1:8003/api/v1/ocr/ready)"

    log "staging: nginx with a self-signed certificate"
    mkdir -p /etc/letsencrypt/live/face-api.example.com
    [ -f /etc/letsencrypt/live/face-api.example.com/fullchain.pem ] \
        || openssl req -x509 -nodes -newkey rsa:2048 -days 1 -subj "/CN=face-api.example.com" \
            -keyout /etc/letsencrypt/live/face-api.example.com/privkey.pem \
            -out /etc/letsencrypt/live/face-api.example.com/fullchain.pem
    cp deploy/nginx/fsa-zones.conf /etc/nginx/conf.d/
    cp deploy/nginx/fsa.conf /etc/nginx/sites-available/fsa.conf
    rm -f /etc/nginx/sites-enabled/default
    ln -sf /etc/nginx/sites-available/fsa.conf /etc/nginx/sites-enabled/fsa.conf
    nginx -t
    systemctl reload nginx

    log "staging: smoke test (step 18)"
    corpus "$python"
    local status=0
    FSA_SMOKE_IMAGES="$FSA_SMOKE_IMAGES" "$python" scripts/smoke_deploy.py \
        --url https://127.0.0.1 --insecure --face-key "$key" --speech-key "$key" --ocr-key "$key" \
        --audio "$WORK/corpus/pendek_pria/02.wav" --systemd --output "$out/smoke.json" \
        | tee "$out/smoke.txt" || status=$?

    local unit
    for unit in fsa-face fsa-speech fsa-ocr; do
        # The licence acknowledgement and the keys are in the env files, not in the unit: what
        # `show -p Environment` prints here is the unit's own defaults.
        systemctl show "$unit" -p ActiveState -p MemoryMax -p MemoryPeak -p MemoryCurrent \
            -p CPUWeight -p NRestarts -p Environment > "$out/$unit.show" || true
        journalctl -u "$unit" --no-pager > "$out/$unit.journal" || true
    done
    cp /var/log/nginx/error.log "$out/nginx-error.log" || true
    exit "$status"
}

case "$MODE" in
    matrix) run_matrix "$@" ;;
    benchmark) run_benchmark "$@" ;;
    staging) run_staging ;;
esac
echo
echo "results: $RESULTS"
