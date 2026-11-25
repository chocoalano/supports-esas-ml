#!/usr/bin/env python
"""Measure and calibrate the face engine on Labeled Faces in the Wild (LFW).

    scripts/evaluate_face_lfw.py embed    --provider opencv_sface --accept-license-risk ...
    scripts/evaluate_face_lfw.py embed    --provider insightface --only-pairs ...
    scripts/evaluate_face_lfw.py evaluate --out DIR

`embed` runs the real engine over the images once and caches what it saw; `evaluate` works from the
cache only. Nothing here touches production data, and nothing is downloaded: LFW is fetched by hand
(see README, "Face engine") and its checksum is compared with the one scikit-learn pins.

What this can and cannot say
----------------------------
LFW is 13,233 press photographs of 5,749 public figures. It says whether the pair separates
identities on unconstrained photographs, and it fixes a threshold's *scale*. It does not say how
the pair performs on a workforce: other ages, other cameras, other skin tones in other proportions,
a phone held at arm's length. It has no video, so nothing here calibrates the clip rule
(`frame_match_threshold`, `min_match_ratio`, top-K frames) and no liveness or presentation-attack
measure of any kind. The numbers are a development calibration, not a certification.

The criteria below were written before the first run and are not changed after seeing a result;
the first run is the official one. Choosing a document, a threshold or a split after the fact is
how a number gets made to pass.

Frozen protocol
---------------
1. *Face used.* The face whose box is nearest the centre of the picture (LFW labels the centre
   face). No face found = the picture is a failure to acquire (FTA): a genuine pair with an FTA
   picture counts as a false reject, an impostor pair with one counts as a correct reject. FTA is
   reported, never dropped from the pair protocol.
2. *Pair protocol* (comparable with published figures): `pairs.txt`, 10 folds of 300 + 300 pairs;
   per fold the threshold is chosen by best accuracy on the other nine and applied to the tenth.
3. *Per-photo FAR at fine resolution*: every cross-identity pair of embedded pictures (tens of
   millions), score histogram in 0.001 bins. 3,000 impostor pairs cannot see a 1e-4 rate; this can.
4. *System level* - the rule `/face/verify-image` actually applies: five reference photos of one
   identity, one probe, score = mean of the best `image_top_k_references`, at least
   `min_reference_matches` references at or above the frame threshold, and the symmetric
   `inconclusive` band around the threshold (a match is declared only outside the band). The
   decision is made by the service's own `_aggregate_references` and `_decide_image`, checked
   against the vectorised form used for the sweep.
     * identities with at least 6 usable pictures are split into dev and test by the parity of
       the first eight hex digits of MD5(name) - fixed by the name, not by a seed or by results;
     * trials: 5 random reference sets per identity; genuine probes = up to 8 remaining pictures
       of the identity; impostor probes = 300 random pictures of *other* identities;
     * on **dev only**, with the grid at 0.005:
         A = smallest value with impostor score > A in at most 0.1% of trials  (accept level)
         R = largest value with genuine score < R in at most 2% of trials      (reject level)
         band = max((A - R) / 2, 0.02),  match_threshold = A - band
         floor (`min_match_threshold`) = smallest value with impostor score > value in at most
         1% of trials, minus the band: no workspace may be more lenient than that
       The "at least k references agree" condition is not credited in the selection: it can only
       reject more, so the measured rate is an upper bound on the rate the service delivers.
     * the rule is applied once, and what is reported is **test**: false accept, false reject
       and `inconclusive` shares, with a 95% Clopper-Pearson upper bound on the false accept.
       Trials share their reference sets, so the interval is optimistic and says so.
5. `legacy` reports the numbers this service shipped with (0.38 / 0.38 / 0.03) on the same trials,
   to show what carrying them over to this pair would do.
6. `degrade` re-embeds the pictures of one pair-protocol fold after blur, JPEG damage, darkening
   and downscaling, to show how far a score falls and whether the false-accept rate rises.
7. `compare` puts both engines side by side on the pairs of one fold at stated thresholds. It was
   added *after* the first official run (the legacy engine could not be embedded over ten folds on
   a loaded host in reasonable time), selects nothing, and feeds nothing back into the defaults.
   The result file records the SHA-256 of the script that produced the selection; later additions
   leave the selection code as it was.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

GRID_STEP = 0.005
FAR_ACCEPT = 1e-3
FRR_REJECT = 0.02
FAR_FLOOR = 1e-2
MIN_BAND = 0.02
REFERENCE_SETS = 5
GENUINE_PROBES = 8
IMPOSTOR_PROBES = 300
HIST_BINS = 2000  # 0.001 over [-1, 1]
DEGRADATIONS = ("blur", "jpeg", "dark", "small")


# --- reading LFW -----------------------------------------------------------------------------


def picture_path(root: Path, name: str, number: int) -> Path:
    return root / "lfw" / name / f"{name}_{number:04d}.jpg"


def read_pairs(path: Path) -> list[list[tuple[str, str, bool]]]:
    """The ten folds, each as (picture a, picture b, same person)."""
    lines = [ln.split("\t") for ln in path.read_text().splitlines() if ln.strip()]
    folds, per_fold = (int(x) for x in lines[0])
    body = lines[1:]
    assert len(body) == folds * 2 * per_fold, "pairs.txt is not the 10 x 600 file"

    result = []
    for k in range(folds):
        block = body[k * 2 * per_fold : (k + 1) * 2 * per_fold]
        pairs = []
        for row in block[:per_fold]:
            name, a, b = row
            pairs.append((f"{name}/{name}_{int(a):04d}", f"{name}/{name}_{int(b):04d}", True))
        for row in block[per_fold:]:
            n1, a, n2, b = row
            pairs.append((f"{n1}/{n1}_{int(a):04d}", f"{n2}/{n2}_{int(b):04d}", False))
        result.append(pairs)

    return result


def identity_of(picture: str) -> str:
    return picture.split("/", 1)[0]


# --- embedding -------------------------------------------------------------------------------


def build_engine(args):
    from app.core.config import Settings
    from app.services import face_models

    if args.provider == "opencv_sface":
        if not args.accept_license_risk:
            raise SystemExit(
                "refusing to run the SFace pair without --accept-license-risk: its training-data "
                "terms are unverified (README, 'Face engine'). This is an evaluation, not a "
                "production activation."
            )
        from app.services.face_opencv import OpenCvFaceEngine

        settings = Settings(
            _env_file=None,
            face_provider="opencv_sface",
            face_model_dir=args.model_dir,
            face_model_license_ack=face_models.LICENSE_ACK,
            face_engine_threads=args.threads,
        )
        engine = OpenCvFaceEngine(settings)
    else:
        from app.services.face_engine import InsightFaceEngine

        settings = Settings(_env_file=None, face_provider="insightface")
        engine = InsightFaceEngine(settings)
    engine.load()

    return engine


def centre_face(faces, shape):
    """The face nearest the middle of the picture - LFW's labelled one."""
    height, width = shape[:2]

    def distance(face):
        x1, y1, x2, y2 = face.bbox

        return math.hypot((x1 + x2) / 2 - width / 2, (y1 + y2) / 2 - height / 2)

    return min(faces, key=distance)


def embed_one(engine, image):
    faces = engine.detect(image)
    if not faces:
        return None, 0

    face = centre_face(faces, image.shape)

    return face, len(faces)


def cmd_embed(args) -> None:
    import cv2

    root = Path(args.lfw)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pairs = read_pairs(Path(args.pairs))

    if args.only_pairs:
        wanted = pairs[: args.fold_limit] if args.fold_limit else pairs
        names = sorted({p for fold in wanted for a, b, _ in fold for p in (a, b)})
    else:
        names = sorted(
            f"{d.name}/{f.stem}"
            for d in (root / "lfw").iterdir()
            if d.is_dir()
            for f in d.glob("*.jpg")
        )
    if args.limit:
        names = names[: args.limit]

    engine = build_engine(args)
    dim = None
    emb: list[np.ndarray | None] = []
    det: list[float] = []
    faces_found: list[int] = []
    millis: list[float] = []
    started = time.perf_counter()

    for index, name in enumerate(names, 1):
        image = cv2.imread(str(root / "lfw" / f"{name}.jpg"))
        t0 = time.perf_counter()
        face, count = embed_one(engine, image) if image is not None else (None, 0)
        millis.append((time.perf_counter() - t0) * 1000)
        faces_found.append(count)
        if face is None:
            emb.append(None)
            det.append(0.0)
        else:
            dim = len(face.embedding)
            emb.append(np.asarray(face.embedding, dtype=np.float32))
            det.append(float(face.det_score))
        if index % 500 == 0 or index == len(names):
            elapsed = time.perf_counter() - started
            ok = sum(e is not None for e in emb)
            eta = elapsed / index * (len(names) - index)
            print(
                f"[{args.provider}] {index}/{len(names)} ({100 * index / len(names):.1f}%) "
                f"found {ok} elapsed {elapsed:.0f}s eta {eta:.0f}s",
                file=sys.stderr,
                flush=True,
            )

    assert dim is not None, "no picture produced an embedding"
    matrix = np.zeros((len(names), dim), dtype=np.float32)
    ok = np.zeros(len(names), dtype=bool)
    for i, e in enumerate(emb):
        if e is not None:
            matrix[i], ok[i] = e, True
    np.savez_compressed(
        out / f"emb_{args.provider}.npz",
        names=np.array(names),
        emb=matrix,
        ok=ok,
        det=np.array(det, dtype=np.float32),
        faces=np.array(faces_found, dtype=np.int16),
        ms=np.array(millis, dtype=np.float32),
    )
    ms = np.array(millis)
    print(
        json.dumps(
            {
                "provider": args.provider,
                "pictures": len(names),
                "with_face": int(ok.sum()),
                "fta_rate": round(1 - ok.mean(), 5),
                "ms_p50": round(float(np.percentile(ms, 50)), 1),
                "ms_p95": round(float(np.percentile(ms, 95)), 1),
                "total_s": round(time.perf_counter() - started, 1),
            }
        )
    )


# --- statistics ------------------------------------------------------------------------------


def clopper_pearson_upper(failures: int, trials: int, confidence: float = 0.95) -> float:
    if trials == 0:
        return float("nan")
    if failures >= trials:
        return 1.0
    try:
        from scipy.stats import beta

        # one-sided upper bound at `confidence`
        return float(beta.ppf(confidence, failures + 1, trials - failures))
    except ImportError:  # rule of three, and a plain normal bound otherwise
        if failures == 0:
            return 3.0 / trials
        p = failures / trials

        return p + 1.645 * math.sqrt(p * (1 - p) / trials)


def load_cache(out: Path, provider: str):
    data = np.load(out / f"emb_{provider}.npz")

    return {k: data[k] for k in data.files}


def pair_scores(cache, pairs):
    index = {n: i for i, n in enumerate(cache["names"].tolist())}
    scores, same, fta = [], [], 0
    for a, b, is_same in pairs:
        ia, ib = index.get(a), index.get(b)
        usable = ia is not None and ib is not None and cache["ok"][ia] and cache["ok"][ib]
        if usable:
            scores.append(float(np.clip(cache["emb"][ia] @ cache["emb"][ib], -1.0, 1.0)))
        else:
            scores.append(-2.0)  # fails to acquire: below any threshold, so never an accept
            fta += 1
        same.append(is_same)

    return np.array(scores), np.array(same), fta


def best_threshold(scores, same, grid):
    """Threshold of best accuracy on this set (ties to the higher one)."""
    accuracy = [((scores >= t) == same).mean() for t in grid]

    return float(grid[int(np.flatnonzero(np.array(accuracy) == max(accuracy))[-1])])


def pair_protocol(cache, folds) -> dict:
    grid = np.round(np.arange(-0.5, 1.0001, 0.005), 4)
    per_fold = []
    flat_scores, flat_same, fta_total = [], [], 0
    fold_data = []
    for fold in folds:
        s, y, fta = pair_scores(cache, fold)
        fold_data.append((s, y))
        fta_total += fta
        flat_scores.append(s)
        flat_same.append(y)
    for k in range(len(folds)):
        train_s = np.concatenate([fold_data[j][0] for j in range(len(folds)) if j != k])
        train_y = np.concatenate([fold_data[j][1] for j in range(len(folds)) if j != k])
        t = best_threshold(train_s, train_y, grid)
        s, y = fold_data[k]
        per_fold.append({"threshold": t, "accuracy": float(((s >= t) == y).mean())})
    acc = np.array([f["accuracy"] for f in per_fold])
    scores, same = np.concatenate(flat_scores), np.concatenate(flat_same)
    genuine, impostor = scores[same], scores[~same]
    roc = []
    for t in (0.2, 0.25, 0.3, 0.35, 0.363, 0.38, 0.4, 0.45, 0.5, 0.55, 0.6):
        roc.append(
            {
                "threshold": t,
                "far": float((impostor >= t).mean()),
                "frr": float((genuine < t).mean()),
            }
        )
    fars = np.array([(impostor >= t).mean() for t in grid])
    frrs = np.array([(genuine < t).mean() for t in grid])
    cross = int(np.argmin(np.abs(fars - frrs)))

    def frr_at_far(target: float) -> dict:
        ok = np.flatnonzero(fars <= target)
        if ok.size == 0:
            return {"far_target": target, "threshold": None, "frr": None}
        i = int(ok[0])

        return {
            "far_target": target,
            "threshold": float(grid[i]),
            "far": float(fars[i]),
            "frr": float(frrs[i]),
        }

    return {
        "pairs": int(scores.size),
        "fta_pairs": fta_total,
        "accuracy_mean": float(acc.mean()),
        "accuracy_sem": float(acc.std(ddof=1) / math.sqrt(acc.size)),
        "folds": per_fold,
        "eer": float((fars[cross] + frrs[cross]) / 2),
        "eer_threshold": float(grid[cross]),
        "genuine_mean": float(genuine.mean()),
        "impostor_mean": float(impostor.mean()),
        "roc": roc,
        "frr_at_far": [frr_at_far(1e-2), frr_at_far(1e-3)],
    }


def photo_level_far(cache) -> dict:
    """Every cross-identity pair of usable pictures, in 0.001 bins."""
    ok = cache["ok"]
    names = cache["names"][ok]
    matrix = cache["emb"][ok]
    ids = np.array([identity_of(n) for n in names])
    _, labels = np.unique(ids, return_inverse=True)
    n = len(names)
    edges = np.linspace(-1.0, 1.0, HIST_BINS + 1)
    imp = np.zeros(HIST_BINS, dtype=np.int64)
    gen = np.zeros(HIST_BINS, dtype=np.int64)
    block = 1500
    for start in range(0, n, block):
        s = matrix[start : start + block] @ matrix.T
        rows = np.arange(start, min(start + block, n))[:, None]
        upper = np.arange(n)[None, :] > rows
        same = labels[start : start + block][:, None] == labels[None, :]
        imp += np.histogram(np.clip(s[upper & ~same], -1, 1), bins=edges)[0]
        gen += np.histogram(np.clip(s[upper & same], -1, 1), bins=edges)[0]
    imp_total, gen_total = int(imp.sum()), int(gen.sum())
    rows = []
    for t in (0.25, 0.3, 0.35, 0.363, 0.38, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65):
        cut = int(round((t + 1.0) / 2.0 * HIST_BINS))
        far_count = int(imp[cut:].sum())
        rows.append(
            {
                "threshold": t,
                "far": far_count / imp_total,
                "far_upper95": clopper_pearson_upper(far_count, imp_total),
                "frr": int(gen[:cut].sum()) / gen_total,
            }
        )

    return {
        "pictures": n,
        "impostor_pairs": imp_total,
        "genuine_pairs": gen_total,
        "rows": rows,
    }


# --- the system-level rule ---------------------------------------------------------------------


def split_of(name: str) -> str:
    return "dev" if int(hashlib.md5(name.encode()).hexdigest()[:8], 16) % 2 == 0 else "test"


def build_trials(cache, seed: int) -> dict:
    ok = cache["ok"]
    names = cache["names"][ok]
    matrix = cache["emb"][ok]
    ids = np.array([identity_of(n) for n in names])
    by_identity: dict[str, list[int]] = defaultdict(list)
    for i, who in enumerate(ids):
        by_identity[who].append(i)
    eligible = sorted(w for w, pics in by_identity.items() if len(pics) >= 6)
    rng = np.random.default_rng(seed)
    rows, labels, groups = [], [], []
    for who in eligible:
        pictures = by_identity[who]
        others = np.flatnonzero(ids != who)
        for _ in range(REFERENCE_SETS):
            chosen = rng.permutation(pictures)
            refs, rest = chosen[:5], chosen[5 : 5 + GENUINE_PROBES]
            reference_matrix = matrix[refs]
            for probe in rest:
                rows.append(np.clip(matrix[probe] @ reference_matrix.T, -1, 1))
                labels.append(True)
                groups.append(split_of(who))
            strangers = rng.choice(others, size=IMPOSTOR_PROBES, replace=False)
            block = np.clip(matrix[strangers] @ reference_matrix.T, -1, 1)
            rows.extend(block)
            labels.extend([False] * len(strangers))
            groups.extend([split_of(who)] * len(strangers))

    return {
        "rows": np.array(rows, dtype=np.float32),
        "genuine": np.array(labels),
        "group": np.array(groups),
        "eligible": eligible,
        "eligible_dev": sum(split_of(w) == "dev" for w in eligible),
        "pictures_of_eligible": int(sum(len(by_identity[w]) for w in eligible)),
    }


def scores_of(rows: np.ndarray, top_k: int) -> np.ndarray:
    return np.sort(rows, axis=1)[:, ::-1][:, :top_k].mean(axis=1)


def outcomes(rows, scores, threshold, frame_threshold, band, min_matches):
    """(accept, inconclusive, reject) as boolean arrays, by the service's own rule."""
    matched = (rows >= frame_threshold).sum(axis=1)
    too_close = (band > 0) & (np.abs(scores - threshold) <= band)
    accept = ~too_close & (scores >= threshold) & (matched >= min_matches)
    inconclusive = too_close | ((scores >= threshold) & (matched < min_matches))
    inconclusive &= ~accept
    reject = ~accept & ~inconclusive

    return accept, inconclusive, reject


def check_against_service(trials, top_k, threshold, frame_threshold, band, min_matches) -> int:
    """The sweep's vectorised rule must equal `VerificationService`'s own methods."""
    from app.core.config import Settings
    from app.services.verification import VerificationService

    settings = Settings(
        _env_file=None,
        match_threshold=threshold,
        frame_match_threshold=frame_threshold,
        inconclusive_band=band,
        min_reference_matches=min_matches,
        image_top_k_references=top_k,
    )
    service = VerificationService(engine=None, sampler=None, settings=settings)
    rows = trials["rows"]
    rng = np.random.default_rng(1)
    sample = rng.choice(len(rows), size=min(4000, len(rows)), replace=False)
    scores = scores_of(rows, top_k)
    accept, inconclusive, _ = outcomes(rows, scores, threshold, frame_threshold, band, min_matches)
    disagreements = 0
    for i in sample:
        row = rows[i].astype(np.float64)
        matched = int(np.count_nonzero(row >= frame_threshold))
        decision = service._decide_image(service._aggregate_references(row), matched, [])
        expected = "match" if accept[i] else ("inconclusive" if inconclusive[i] else "no_match")
        disagreements += decision.value != expected

    return disagreements


def share(mask: np.ndarray, selector: np.ndarray) -> tuple[int, int]:
    return int((mask & selector).sum()), int(selector.sum())


def report_at(trials, scores, which, threshold, frame_threshold, band, min_matches) -> dict:
    accept, inconclusive, reject = outcomes(
        trials["rows"], scores, threshold, frame_threshold, band, min_matches
    )
    in_group = trials["group"] == which if which != "all" else np.ones(len(scores), dtype=bool)
    genuine, impostor = in_group & trials["genuine"], in_group & ~trials["genuine"]
    fa, n_imp = share(accept, impostor)
    fr, n_gen = share(reject, genuine)
    gi, _ = share(inconclusive, genuine)
    ii, _ = share(inconclusive, impostor)

    return {
        "group": which,
        "genuine_trials": n_gen,
        "impostor_trials": n_imp,
        "false_accept": fa / n_imp,
        "false_accept_count": fa,
        "false_accept_upper95": clopper_pearson_upper(fa, n_imp),
        "genuine_accepted": share(accept, genuine)[0] / n_gen,
        "genuine_inconclusive": gi / n_gen,
        "genuine_rejected": fr / n_gen,
        "impostor_inconclusive": ii / n_imp,
        "impostor_rejected": share(reject, impostor)[0] / n_imp,
    }


def select_levels(trials, scores, top_k) -> dict:
    dev = trials["group"] == "dev"
    imp, gen = scores[dev & ~trials["genuine"]], scores[dev & trials["genuine"]]
    grid = np.round(np.arange(-0.5, 1.0001, GRID_STEP), 4)

    def accept_level(target: float) -> float:
        for g in grid:
            if (imp > g).mean() <= target:
                return float(g)
        raise SystemExit("no level reaches the target on dev")

    def reject_level(target: float) -> float:
        best = float(grid[0])
        for g in grid:
            if (gen < g).mean() <= target:
                best = float(g)

        return best

    accept_at, reject_at = accept_level(FAR_ACCEPT), reject_level(FRR_REJECT)
    band = round(max((accept_at - reject_at) / 2, MIN_BAND), 4)

    return {
        "accept_level_A": accept_at,
        "reject_level_R": reject_at,
        "band": band,
        "match_threshold": round(accept_at - band, 4),
        "floor": round(accept_level(FAR_FLOOR) - band, 4),
        "dev_impostor_trials": int(imp.size),
        "dev_genuine_trials": int(gen.size),
    }


def cmd_evaluate(args) -> None:
    from app.core.config import Settings

    out = Path(args.out)
    folds = read_pairs(Path(args.pairs))
    defaults = Settings(_env_file=None)
    top_k, min_matches = defaults.image_top_k_references, defaults.min_reference_matches
    result: dict = {
        "protocol": {
            "far_accept": FAR_ACCEPT,
            "frr_reject": FRR_REJECT,
            "far_floor": FAR_FLOOR,
            "min_band": MIN_BAND,
            "grid_step": GRID_STEP,
            "top_k_references": top_k,
            "min_reference_matches": min_matches,
            "seed": args.seed,
            # which version of these rules produced the numbers below
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        }
    }
    for provider in args.providers:
        cache = load_cache(out, provider)
        entry: dict = {"pair_protocol": pair_protocol(cache, folds)}
        ms = cache["ms"]
        entry["pictures"] = int(cache["ok"].size)
        entry["fta_rate"] = float(1 - cache["ok"].mean())
        entry["ms_p50"], entry["ms_p95"] = (float(np.percentile(ms, q)) for q in (50, 95))
        if provider == "opencv_sface":
            entry["photo_level"] = photo_level_far(cache)
            trials = build_trials(cache, args.seed)
            scores = scores_of(trials["rows"], top_k)
            levels = select_levels(trials, scores, top_k)
            t, b = levels["match_threshold"], levels["band"]
            entry["trials"] = {
                "eligible_identities": len(trials["eligible"]),
                "eligible_dev": trials["eligible_dev"],
                "pictures_of_eligible": trials["pictures_of_eligible"],
                "genuine": int(trials["genuine"].sum()),
                "impostor": int((~trials["genuine"]).sum()),
            }
            entry["levels"] = levels
            entry["rule_check_disagreements"] = check_against_service(
                trials, top_k, t, t, b, min_matches
            )
            entry["selected"] = {
                which: report_at(trials, scores, which, t, t, b, min_matches)
                for which in ("dev", "test", "all")
            }
            entry["legacy_numbers"] = {
                which: report_at(trials, scores, which, 0.38, 0.38, 0.03, min_matches)
                for which in ("dev", "test")
            }
            entry["floor_check"] = {
                which: report_at(
                    trials, scores, which, levels["floor"], levels["floor"], b, min_matches
                )
                for which in ("dev", "test")
            }
            entry["score_distribution"] = {
                kind: {
                    "p01": float(np.percentile(s, 1)),
                    "p50": float(np.percentile(s, 50)),
                    "p99": float(np.percentile(s, 99)),
                }
                for kind, s in (
                    ("genuine", scores[trials["genuine"]]),
                    ("impostor", scores[~trials["genuine"]]),
                )
            }
        result[provider] = entry
    target = out / "lfw_eval.json"
    target.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


# --- degradations ----------------------------------------------------------------------------


def degrade(image, kind: str):
    import cv2

    if kind == "blur":
        return cv2.GaussianBlur(image, (0, 0), 2.0)
    if kind == "jpeg":
        return cv2.imdecode(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 15])[1], 1)
    if kind == "dark":
        return np.clip(image.astype(np.float32) * 0.35, 0, 255).astype(np.uint8)
    if kind == "small":
        small = cv2.resize(image, None, fx=0.4, fy=0.4, interpolation=cv2.INTER_AREA)

        return small
    raise ValueError(kind)


def cmd_degrade(args) -> None:
    import cv2

    root = Path(args.lfw)
    out = Path(args.out)
    folds = read_pairs(Path(args.pairs))
    fold = folds[args.fold]
    cache = load_cache(out, "opencv_sface")
    index = {n: i for i, n in enumerate(cache["names"].tolist())}
    engine = build_engine(args)
    base = json.loads((out / "lfw_eval.json").read_text())["opencv_sface"]
    t = base["levels"]["match_threshold"] + base["levels"]["band"]  # the accept level A
    result = {}
    for kind in ("none", *DEGRADATIONS):
        scores, same = [], []
        for a, b, is_same in fold:
            image = cv2.imread(str(root / "lfw" / f"{b}.jpg"))
            if kind != "none":
                image = degrade(image, kind)
            face, _ = embed_one(engine, image)
            ia = index[a]
            if face is None or not cache["ok"][ia]:
                scores.append(-2.0)
            else:
                scores.append(float(np.clip(cache["emb"][ia] @ face.embedding, -1, 1)))
            same.append(is_same)
        s, y = np.array(scores), np.array(same)
        result[kind] = {
            "found": float((s > -2).mean()),
            "genuine_mean": float(s[y & (s > -2)].mean()) if (y & (s > -2)).any() else None,
            "impostor_mean": float(s[~y & (s > -2)].mean()),
            "accept_level": t,
            "genuine_above_accept_level": float((s[y] > t).mean()),
            "impostor_above_accept_level": float((s[~y] > t).mean()),
            "impostor_above_accept_level_count": int((s[~y] > t).sum()),
        }
        print(kind, json.dumps(result[kind]), file=sys.stderr, flush=True)
    (out / "lfw_degrade.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


def cmd_compare(args) -> None:
    """Both engines on the pairs of one fold, at stated thresholds. Reporting only.

    Added after the first official run, because the legacy engine could not be embedded over all ten
    folds on a loaded host in reasonable time. It selects nothing: the thresholds are given, and
    nothing here feeds back into `FACE_OPENCV_DEFAULTS`.
    """
    out = Path(args.out)
    fold = read_pairs(Path(args.pairs))[args.fold]
    report = {}
    for provider in args.providers:
        scores, same, fta = pair_scores(load_cache(out, provider), fold)
        genuine, impostor = scores[same], scores[~same]
        usable = scores > -2
        grid = np.round(np.arange(-0.5, 1.0001, 0.005), 4)
        best = best_threshold(scores, same, grid)
        entry = {
            "pairs": int(scores.size),
            "fta_pairs": fta,
            "genuine_mean": float(genuine[genuine > -2].mean()),
            "impostor_mean": float(impostor[impostor > -2].mean()),
            "genuine_std": float(genuine[genuine > -2].std()),
            "impostor_std": float(impostor[impostor > -2].std()),
            "best_accuracy_threshold": best,
            "best_accuracy": float(((scores >= best) == same).mean()),
            "usable_pairs": int(usable.sum()),
            "at": {},
        }
        for t in args.thresholds:
            entry["at"][str(t)] = {
                "far": float((impostor >= t).mean()),
                "false_accepts": int((impostor >= t).sum()),
                "frr": float((genuine < t).mean()),
            }
        # d' - how far apart the two score distributions sit, in their own spread
        g, i = genuine[genuine > -2], impostor[impostor > -2]
        entry["d_prime"] = float((g.mean() - i.mean()) / math.sqrt((g.var() + i.var()) / 2))
        report[provider] = entry
    text = json.dumps(report, indent=2)
    (out / "lfw_compare.json").write_text(text)
    print(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--lfw", help="directory holding lfw/<Name>/<Name>_0001.jpg")
        p.add_argument("--pairs", required=True)
        p.add_argument("--out", required=True)

    def engine_args(p):
        p.add_argument("--model-dir", help="directory from scripts/provision_face_models.py")
        p.add_argument("--threads", type=int, default=0)
        p.add_argument("--accept-license-risk", action="store_true")

    e = sub.add_parser("embed")
    common(e)
    engine_args(e)
    e.add_argument("--provider", choices=("opencv_sface", "insightface"), required=True)
    e.add_argument("--only-pairs", action="store_true")
    e.add_argument("--fold-limit", type=int, default=0, help="with --only-pairs: first N folds")
    e.add_argument("--limit", type=int, default=0)
    e.set_defaults(func=cmd_embed)

    v = sub.add_parser("evaluate")
    v.add_argument("--pairs", required=True)
    v.add_argument("--out", required=True)
    v.add_argument("--providers", nargs="+", default=["opencv_sface"])
    v.add_argument("--seed", type=int, default=20261120)
    v.set_defaults(func=cmd_evaluate)

    c = sub.add_parser("compare")
    c.add_argument("--pairs", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--providers", nargs="+", default=["opencv_sface", "insightface"])
    c.add_argument("--fold", type=int, default=0)
    c.add_argument("--thresholds", type=float, nargs="+", default=[0.30, 0.35, 0.37, 0.38, 0.41])
    c.set_defaults(func=cmd_compare)

    d = sub.add_parser("degrade")
    common(d)
    engine_args(d)
    d.add_argument("--fold", type=int, default=0)
    d.set_defaults(func=cmd_degrade, provider="opencv_sface")

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
