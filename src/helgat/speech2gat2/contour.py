"""Final pitch movement of an intonation phrase: acoustic features and a small classifier.

The classifier is a multinomial logistic regression over interpretable acoustic features of the
phrase end (pitch movement and slope, end height in the speaker's range, unvoiced tail, loudness
drop, durations). It predicts the end as final / continuing / appeal and was trained on 6 recordings
of the Santa Barbara Corpus of Spoken American English (SBC005, SBC007, SBC025, SBC028, SBC041,
SBC043; Du Bois et al. 2000-2005) and checked on 5 others. It uses no text: punctuation from speech
recognition is deliberately left out, because GAT 2's final symbols describe pitch, not grammar.

`rules.draft` maps the classes to GAT 2 symbols, keeping a clear high rise as `?` and the symbol
consistent with the direction of the measured movement.
"""

from __future__ import annotations

import numpy as np

CLASSES = ("final", "continuing", "appeal")
FEATURES = ["d05", "rise05", "fall05", "h_end", "end_st", "slope02", "slope05", "d02", "end_minus_med", "h_max", "unvoiced_tail", "int_drop", "phrase_dur", "last_syl_dur", "n05"]
MEAN = [-2.435249, 2.268576, -4.837240, 0.362937, -3.076017, -6.613799, -5.083013, -1.003931, -1.929981, 0.704765, 0.110389, -2.864888, 1.443694, 0.350270, 32.600458]
SCALE = [9.942944, 6.315531, 7.004875, 0.336858, 8.299983, 44.723341, 27.554474, 7.162077, 6.847638, 0.272203, 0.254047, 5.274162, 1.228044, 0.335068, 13.672980]
WEIGHTS = [  # one row per feature plus a final bias row; one column per class
    [0.009529, -0.031869, 0.022339],
    [0.269040, -0.158323, -0.110717],
    [-0.231644, 0.423854, -0.192209],
    [-0.776924, -0.374409, 1.151333],
    [0.560395, 0.212256, -0.772651],
    [-0.090852, -0.030352, 0.121204],
    [0.017388, -0.102986, 0.085598],
    [0.068862, 0.015270, -0.084132],
    [-0.286252, -0.215304, 0.501556],
    [0.111285, 0.139146, -0.250431],
    [0.139467, -0.124565, -0.014902],
    [-0.122033, 0.102972, 0.019061],
    [0.067993, -0.165659, 0.097666],
    [-0.096020, 0.117563, -0.021543],
    [-0.172677, 0.135799, 0.036878],
    [0.671477, 0.801539, -1.473016],
]


def _slope(t: np.ndarray, st: np.ndarray) -> float:
    return float(np.polyfit(t - t[0], st, 1)[0]) if len(t) >= 4 else 0.0


def features(track, intensity, words, t0: float, t1: float, movement) -> dict:
    """Acoustic features of the phrase end between t0 and t1 (seconds). `movement(seg)` returns
    (change in st, end value) of the final pitch movement (rules.final_movement)."""
    f = {k: 0.0 for k in FEATURES}
    sel = (track.t >= t0) & (track.t <= t1) & ~np.isnan(track.st)
    t, st = track.t[sel], track.st[sel]
    last = [w for w in words if w.end <= t1 + 1e-6 and w.start >= t0 - 1e-6]
    f["phrase_dur"] = t1 - t0
    if last and last[-1].syllables:
        f["last_syl_dur"] = last[-1].syllables[-1].duration
    ti, db = intensity.xs(), intensity.values[0]
    pm, tail = (ti >= t0) & (ti <= t1), (ti >= t1 - 0.2) & (ti <= t1)
    if pm.any() and tail.any():
        f["int_drop"] = float(db[tail].mean() - db[pm].mean())
    if len(t) < 4:
        f["n05"] = float(len(t))
        return f
    for window, key in ((0.5, "05"), (0.2, "02")):
        keep = t >= t[-1] - window
        seg = st[keep]
        if len(seg) < 4:
            continue
        d, end = movement(seg)
        if key == "05":
            body = seg[:-3] if len(seg) > 4 else seg
            f.update(d05=d, rise05=end - float(np.percentile(body, 5)), fall05=end - float(np.percentile(body, 95)),
                     n05=float(len(seg)), slope05=_slope(t[keep], seg), end_st=end, h_end=track.height(end))
        else:
            f.update(d02=d, slope02=_slope(t[keep], seg))
    f["unvoiced_tail"] = float(t1 - t[-1])
    f["h_max"] = track.height(float(np.percentile(st, 95)))
    f["end_minus_med"] = f["end_st"] - float(np.median(st))
    return f


def classify(f: dict) -> tuple[str, float]:
    """(class, probability) for a feature dict from `features`."""
    x = (np.array([f[k] for k in FEATURES]) - np.array(MEAN)) / np.array(SCALE)
    z = np.append(x, 1.0) @ np.array(WEIGHTS)
    p = np.exp(z - z.max())
    p /= p.sum()
    k = int(p.argmax())
    return CLASSES[k], float(p[k])
