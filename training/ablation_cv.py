"""Six-fold recording-disjoint cross-validation ablation on the 6 SBC TUNE recordings.

Reproduces the component ablation table in `METHOD.md` strictly on `SBC TUNE`
(`SBC005`, `SBC007`, `SBC025`, `SBC028`, `SBC041`, `SBC043`); the 5 held-out recordings are
never accessed.

Usage:
    python training/ablation_cv.py --wav-dir <WAV16_DIR> --trn-dir <TRN_DIR> [--cache-dir <CACHE_DIR>]
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.stdout.reconfigure(encoding="utf-8")  # "κ" in the output; the Windows console default (cp1252) lacks it
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from helgat.speech2gat2 import api, contour, engine, phrasing, rules  # noqa: E402
from sbc_io import (  # noqa: E402
    CLASSES_3,
    DT_CLASS,
    GAT_CLASS_ALT,
    TUNE_SIDS,
    align_word_supervision,
    compare_streams,
    kappa,
    load_recording_windows,
    parse_helgat,
    pooled_metrics,
)
from train_models import (  # noqa: E402
    CONTOUR_ITERS,
    CONTOUR_L2,
    CONTOUR_LR,
    MLP_LR,
    S1_HIDDEN,
    S1_ITERS,
    S1_L2,
    S2_HIDDEN,
    S2_ITERS,
    S2_L2,
    SEED_S1,
    SEED_S2,
    fit_logreg_multinomial,
    fit_mlp_binary,
    pred_mlp_binary,
)

CWT_FEATURES = {
    "val_en_s", "val_en_l", "val_dur", "val_f0",
    "cwt_mult", "cwt_contrast", "cwt_prom_L", "cwt_prom_R",
}
B_NO_CWT = [f for f in phrasing.B_FEATURES if f not in CWT_FEATURES]


def fit_mlp_multiclass(X: np.ndarray, y: np.ndarray, *, k: int = 3, h: int = 16, l2: float = 0.025,
                       iters: int = 320, lr: float = 0.022, seed: int = 2) -> tuple:
    rng = np.random.default_rng(seed)
    n, d = X.shape
    W1 = rng.normal(0.0, np.sqrt(1.0 / d), size=(d, h))
    b1 = np.zeros(h)
    W2 = rng.normal(0.0, np.sqrt(1.0 / h), size=(h, k))
    b2 = np.zeros(k)
    Y = np.eye(k)[y]
    cnt = np.bincount(y, minlength=k).astype(float)
    inv = (len(y) / (k * np.maximum(cnt, 1.0)))[y]
    sw = 0.88 * np.ones_like(inv) + 0.12 * inv
    sw /= sw.mean()
    params = [W1, b1, W2, b2]
    ms = [np.zeros_like(p) for p in params]
    vs = [np.zeros_like(p) for p in params]
    for t in range(1, iters + 1):
        a1 = np.tanh(X @ W1 + b1)
        Z = a1 @ W2 + b2
        Z -= Z.max(axis=1, keepdims=True)
        P = np.exp(Z)
        P /= P.sum(axis=1, keepdims=True)
        err = (P - Y) * sw[:, None] / n
        gW2 = a1.T @ err + l2 * W2
        gb2 = err.sum(axis=0)
        da1 = (err @ W2.T) * (1.0 - a1 ** 2)
        gW1 = X.T @ da1 + l2 * W1
        gb1 = da1.sum(axis=0)
        for param, g, m, v in zip(params, [gW1, gb1, gW2, gb2], ms, vs):
            m[:] = 0.9 * m + 0.1 * g
            v[:] = 0.999 * v + 0.001 * (g ** 2)
            param -= lr * (m / (1.0 - 0.9 ** t)) / (np.sqrt(v / (1.0 - 0.999 ** t)) + 1e-8)
    return W1, b1, W2, b2


def pred_mlp_multiclass(model: tuple, X: np.ndarray) -> np.ndarray:
    W1, b1, W2, b2 = model
    a1 = np.tanh(X @ W1 + b1)
    Z = a1 @ W2 + b2
    Z -= Z.max(axis=1, keepdims=True)
    P = np.exp(Z)
    return P / P.sum(axis=1, keepdims=True)


def heuristic_04_boundaries(words: list, track, gap: list[float]) -> set[int]:
    """Prosody-only additive heuristic from helgat 0.4.0 baseline."""
    all_durs = [s.duration for w in words for s in w.syllables]
    med_dur = float(np.median(all_durs)) if all_durs else 0.2
    bnds: set[int] = set()
    for i in range(len(words) - 1):
        if gap[i] >= 0.30:
            bnds.add(i)
            continue
        score = 0.6 if gap[i] > 0 else 0.0
        if words[i].syllables and words[i].syllables[-1].duration / med_dur >= 1.4:
            score += 0.4
        before = track.window(words[i].end - 0.15, words[i].end)
        after = track.window(words[i + 1].start, words[i + 1].start + 0.15)
        if len(before) and len(after) and after[:3].mean() - before[-3:].mean() >= 3.0:
            score += 0.4
        if score >= 1.0:
            bnds.add(i)
    return bnds


def print_row(label: str, parts: list[dict]) -> None:
    p = pooled_metrics(parts)
    b, pa, pl, te = p["boundary"], p["pause"], p["pause_len"], p["terminal"]
    print(f"| {label:<46} | {b['kappa']:.3f} ({b['f1']:.3f}) | {pa['kappa']:.3f} | "
          f"{pl['kappa']:.3f} | {te['kappa']:.3f} (n={te['n']}) |", flush=True)


def main() -> int:
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(description="Run 6-fold recording-disjoint CV ablation on SBC TUNE.")
    default_sbc = Path(os.environ.get("SBC_DATA", Path.home() / "benchmark-data" / "sbcsae"))
    ap.add_argument("--wav-dir", type=Path, default=default_sbc / "wav16")
    ap.add_argument("--trn-dir", type=Path, default=default_sbc / "TRN")
    ap.add_argument("--cache-dir", type=Path, default=default_sbc / "helgat_cache_v04")
    args = ap.parse_args()

    t0 = time.time()
    records = []
    for sid in TUNE_SIDS:
        for w in load_recording_windows(sid, args.wav_dir, args.trn_dir, args.cache_dir):
            tr = rules.Track(w.pitch, w.f0_ref, w.speaker_range)
            silences = engine.find_silences(w.intensity, 0.13)
            n_w = len(w.words)
            gap = [0.0] * max(n_w - 1, 0)
            for a, b in silences:
                mid = 0.5 * (a + b)
                for i in range(n_w - 1):
                    left = w.words[i].syllables[-1].peak if w.words[i].syllables else w.words[i].end
                    right = w.words[i + 1].syllables[0].peak if w.words[i + 1].syllables else w.words[i + 1].start
                    if left < mid < right:
                        gap[i] += b - a
                        break
            gaps, word_durs = phrasing.gap_features(w.words, tr, w.pitch, w.intensity, w.f0_ref, gap_silences=gap)
            gap_lbls, bnd_finals = align_word_supervision(w.words, w.ref)
            records.append({
                "win": w, "sid": sid, "track": tr, "gap": gap,
                "gaps": gaps, "word_durs": word_durs,
                "gap_lbls": gap_lbls, "bnd_finals": bnd_finals,
            })
    print(f"Loaded {len(records)} SBC TUNE windows ({time.time() - t0:.1f}s)\n", flush=True)

    # Fit 6-fold CV contour models (15-feature convex LogReg vs 15-feature tanh MLP)
    c_rows = []
    for r in records:
        w = r["win"]
        ends = sorted(k for k, v in r["gap_lbls"].items() if v) + [len(w.words) - 1]
        st_k = 0
        for ek in ends:
            ids_s = list(range(st_k, ek + 1))
            if ek in r["bnd_finals"] and ids_s:
                ff = contour.features(r["track"], w.intensity, w.words,
                                      w.words[ids_s[0]].start, w.words[ids_s[-1]].end, rules.final_movement)
                c_rows.append({"sid": r["sid"], "y": r["bnd_finals"][ek], "ff": ff})
            st_k = ek + 1

    logreg_folds, mlp_folds = {}, {}
    for held in TUNE_SIDS:
        tr_c = [row for row in c_rows if row["sid"] != held]
        Xc = np.array([[row["ff"][k] for k in contour.FEATURES] for row in tr_c], float)
        yc = np.array([CLASSES_3.index(row["y"]) for row in tr_c])
        muc, sdc = Xc.mean(0), Xc.std(0) + 1e-9
        logreg_folds[held] = (fit_logreg_multinomial((Xc - muc) / sdc, yc, l2=CONTOUR_L2, iters=CONTOUR_ITERS, lr=CONTOUR_LR), muc, sdc)
        mlp_folds[held] = (fit_mlp_multiclass((Xc - muc) / sdc, yc), muc, sdc)

    def cv_phrasing_probs(feats: list[str], use_stage2: bool):
        oof_s1 = {}
        for held in TUNE_SIDS:
            tr_r = [r for r in records if r["sid"] != held]
            va_r = [r for r in records if r["sid"] == held]
            X1 = np.array([[r["gaps"][k][f] for f in feats] for r in tr_r for k in sorted(r["gap_lbls"])], float)
            y1 = np.array([float(r["gap_lbls"][k]) for r in tr_r for k in sorted(r["gap_lbls"])])
            mu1, sd1 = X1.mean(0), np.maximum(X1.std(0), 1e-4)
            m1 = fit_mlp_binary((X1 - mu1) / sd1, y1, h=S1_HIDDEN, l2=S1_L2, iters=S1_ITERS, lr=MLP_LR, seed=SEED_S1)
            for r in va_r:
                oof_s1[id(r)] = pred_mlp_binary(m1, (np.array([[g[f] for f in feats] for g in r["gaps"]], float) - mu1) / sd1) if r["gaps"] else np.array([])

        y_vec = np.array([float(r["gap_lbls"][k]) for r in records for k in sorted(r["gap_lbls"])])
        gp_vec = np.array([float(r["gap"][k]) for r in records for k in sorted(r["gap_lbls"])])
        if not use_stage2:
            p_vec = np.array([oof_s1[id(r)][k] for r in records for k in sorted(r["gap_lbls"])])
            tk = {float(th): float(kappa([(bool(y > 0.5), bool(gp >= 0.85 or p >= th)) for y, p, gp in zip(y_vec, p_vec, gp_vec)]) or 0.0)
                  for th in np.round(np.linspace(0.38, 0.58, 41), 4)}
            pk = max(tk.values())
            thr = max(th for th, kv in tk.items() if kv >= pk - 0.002)
            return oof_s1, thr

        X2_rows, sids = [], []
        for r in records:
            if not r["gaps"]:
                continue
            S2 = phrasing.stage2_context(oof_s1[id(r)], r["word_durs"])
            for k in sorted(r["gap_lbls"]):
                X2_rows.append(S2[k])
                sids.append(r["sid"])
        X2_all = np.asarray(X2_rows, float)
        sid_arr = np.asarray(sids)
        oof_s2_vec = np.zeros(len(y_vec), dtype=float)
        oof_s2 = {}
        for held in TUNE_SIDS:
            m_tr, m_va = sid_arr != held, sid_arr == held
            mu2, sd2 = X2_all[m_tr].mean(0), np.maximum(X2_all[m_tr].std(0), 1e-4)
            m2 = fit_mlp_binary((X2_all[m_tr] - mu2) / sd2, y_vec[m_tr], h=S2_HIDDEN, l2=S2_L2, iters=S2_ITERS, lr=MLP_LR, seed=SEED_S2)
            oof_s2_vec[m_va] = pred_mlp_binary(m2, (X2_all[m_va] - mu2) / sd2)
            for r in [rec for rec in records if rec["sid"] == held]:
                oof_s2[id(r)] = pred_mlp_binary(m2, (phrasing.stage2_context(oof_s1[id(r)], r["word_durs"]) - mu2) / sd2) if r["gaps"] else np.array([])
        tk2 = {float(th): float(kappa([(bool(y > 0.5), bool(gp >= 0.85 or p >= th)) for y, p, gp in zip(y_vec, oof_s2_vec, gp_vec)]) or 0.0)
               for th in np.round(np.linspace(0.40, 0.58, 37), 4)}
        pk2 = max(tk2.values())
        thr = max(th for th, kv in tk2.items() if kv >= pk2 - 0.002)
        return oof_s2, thr

    def evaluate_variant(label: str, *, pause_stop_gate: bool = False, bnd_probs: dict | None = None,
                         bnd_thr: float = 0.46, contour_mlp: bool = False):
        parts = []
        for r in records:
            w = r["win"]
            words = w.words
            n_w = len(words)
            if pause_stop_gate:
                gap_vec = [0.0] * max(n_w - 1, 0)
                for i, g in enumerate(r["gaps"]):
                    req = 0.21 if g["stop_junc"] > 0.5 else 0.14
                    if g["gs"] >= req:
                        gap_vec[i] = g["gs"]
            else:
                gap_vec = list(r["gap"])

            if bnd_probs is None:
                bnds = heuristic_04_boundaries(words, r["track"], gap_vec)
            else:
                pr = bnd_probs[id(r)]
                bnds = {i for i, p in enumerate(pr) if gap_vec[i] >= 0.85 or p >= bnd_thr}

            phrases, cur = [], []
            for i in range(n_w):
                cur.append(i)
                if i in bnds or i == n_w - 1:
                    phrases.append(cur)
                    cur = []

            from sbc_io import RefWord, normalise
            hyp_stream: list[RefWord] = []
            for ids_s in phrases:
                ek = ids_s[-1]
                best_lk = max(range(len(ids_s)), key=lambda lk: max((s.prominence for s in words[ids_s[lk]].syllables), default=-9.0))
                seg, _ = rules.final_segment(r["track"], words[ids_s[0]].start, words[ek].end, 0.5)
                if len(seg) < 4:
                    fsym = "-"
                else:
                    d_m, end_m = rules.final_movement(seg)
                    h_m = r["track"].height(end_m)
                    if d_m >= 3.5 and h_m >= 0.40:
                        fsym = "?"
                    elif d_m <= -1.5 and h_m <= 0.10:
                        fsym = "."
                    else:
                        ff = contour.features(r["track"], w.intensity, words, words[ids_s[0]].start, words[ek].end, rules.final_movement)
                        if contour_mlp:
                            mf, muc, sdc = mlp_folds[r["sid"]]
                            pr_c = pred_mlp_multiclass(mf, (np.array([[ff[k] for k in contour.FEATURES]], float) - muc) / sdc)[0]
                        else:
                            Wc, muc, sdc = logreg_folds[r["sid"]]
                            xc = (np.array([ff[k] for k in contour.FEATURES], float) - muc) / sdc
                            zc = np.append(xc, 1.0) @ Wc
                            pr_c = np.exp(zc - zc.max())
                        cls_n = contour.CLASSES[int(np.argmax(pr_c))]
                        fsym = "?" if (cls_n == "appeal" and not (d_m <= -1.5)) else ("," if d_m >= 1.5 else ";" if d_m <= -1.5 else "-")
                for lk, wi in enumerate(ids_s):
                    wd = words[wi]
                    ns = normalise(wd.text)
                    for si, nm in enumerate(ns):
                        is_last = (lk == len(ids_s) - 1 and si == len(ns) - 1)
                        pa_val = gap_vec[wi] if (wi < len(gap_vec) and gap_vec[wi] > 0 and si == len(ns) - 1) else None
                        hyp_stream.append(RefWord(text=wd.text, norm=nm, accent=(lk == best_lk and si == 0),
                                                  boundary=is_last, final=fsym if is_last else None, pause_after=pa_val))
            parts.append(compare_streams(w.ref, hyp_stream, DT_CLASS.get, GAT_CLASS_ALT.get))
        print_row(label, parts)

    print("| Configuration (6-fold CV on SBC TUNE)          | Boundary κ (F1) | Pause κ | Pause-len κ | Final pitch κ |")
    print("|------------------------------------------------|-----------------|---------|-------------|---------------|")
    evaluate_variant("0. Baseline 0.4.0 heuristic + LogReg15")
    evaluate_variant("1. + Stop-gated pause filter (dropped)", pause_stop_gate=True)

    p_s1_nocwt, th_s1_nocwt = cv_phrasing_probs(B_NO_CWT, use_stage2=False)
    evaluate_variant("2. Stage-1 phrasing MLP (no CWT, 28 feats)", bnd_probs=p_s1_nocwt, bnd_thr=th_s1_nocwt)

    p_s1_cwt, th_s1_cwt = cv_phrasing_probs(phrasing.B_FEATURES, use_stage2=False)
    evaluate_variant("3. Stage-1 phrasing MLP (+ CWT, 36 feats)", bnd_probs=p_s1_cwt, bnd_thr=th_s1_cwt)

    p_s2_cwt, th_s2_cwt = cv_phrasing_probs(phrasing.B_FEATURES, use_stage2=True)
    evaluate_variant("4. Two-stage phrasing (+ CWT) + LogReg15", bnd_probs=p_s2_cwt, bnd_thr=th_s2_cwt)
    evaluate_variant("5. Two-stage phrasing (+ CWT) + Contour MLP", bnd_probs=p_s2_cwt, bnd_thr=th_s2_cwt, contour_mlp=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
