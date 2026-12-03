"""Draft GAT 2 transcript (basic level, plus pitch jumps) from acoustic measurements.

This is an ACOUSTIC approximation of a PERCEPTUAL system. Every symbol carries the
measurement that produced it (`reason`) and an `uncertain` flag, so a human
transcriber can check it by ear. It is a starting point for correction, not a
transcript.

What it marks
  - intonation phrases      one line each; boundaries from a two-stage prosodic
                            model over pauses, phoneme-normalised lengthening,
                            anacrusis, pitch reset and CWT valleys (plus optional
                            ASR punctuation)
  - focus accent            the word with the most prominent syllable of each phrase;
                            CAPS on its dictionary-stressed syllable (CMUdict)
  - final pitch movement    ? , - ; .  from the pitch movement towards the phrase
                            end, speaker-range height and the contour classifier
  - pauses                  (.) (-) (--) (---) (1.4)  from measured silences
  - pitch jumps             ↑ ↓  into the accented word only (strictly a
                            fine-transcript symbol)

What it does not mark (yet): secondary accents, lengthening (:), loudness and
tempo (<<f>>, <<all>> ...), breathing, laughter, overlap. Whisper also drops
fillers ("uh", "um") and hesitations, which GAT 2 would keep.

Boundary and final-pitch models were trained on 6 Santa Barbara Corpus recordings
(see `training/`); the other settings are collected in THRESHOLDS.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field

import numpy as np

from . import contour, phrasing

THRESHOLDS = {
    "min_silence": 0.13,       # s; shorter silences are treated as stop closures
    # boundary settings (prosody only; trained on 6 Santa Barbara Corpus recordings, held-out check: 5 others)
    "long_pause": 0.85,        # s; a pause this long always ends a phrase
    "sure_pause": 1.20,        # s; ... and we are confident about it
    "boundary_prob": phrasing.DEFAULT_THRESHOLD,  # Stage-2 prosodic boundary probability threshold
    "w_punct": 0.0,            # log-odds boost for ASR punctuation after the word (0 = not used; see PUNCTUATION)
    "lengthening": 1.35,       # phone-normalised pre-boundary duration ratio cited in explanations
    "reset": 2.5,              # st; upward pitch reset across a boundary cited in explanations
    "final_window": 0.5,       # s; final pitch is measured over the last this-much of voiced speech
    "level": 1.5,              # st; final movement smaller than this = level (-)
    "rise_high": 3.5,          # st; rise at least this big ...
    "high_end": 0.40,          # ... ending above this share of the range = ?
    "low_end": 0.10,           # a fall ending at or below this share of the range is always . (falling low)
    "declination": 0.0,        # declination correction of accent scores (0 = off; tested, didn't help)
    "final_confidence": 0.55,  # final-pitch classifier probability below this = uncertain
    "jump": 6.0,               # st; step between neighbouring syllables = ↑ / ↓
    "accent_margin": 0.30,     # z; top syllable must beat the runner-up by this
}
# Boundary settings when punctuation from speech recognition is used as an opt-in cue (tuned on the
# 6 Santa Barbara tuning recordings). Punctuation reflects grammar as well as sound, so it is off by default.
PUNCTUATION = {"long_pause": 1.20, "sure_pause": 1.70, "w_punct": 2.35}
PUNCT = re.compile(r"[.,;:!?\"“”„»«()…]+")


# ---------------------------------------------------------------- pitch helpers
class Track:
    """Cleaned F0 track in semitones re. the speaker median (NaN = unvoiced)."""

    def __init__(self, pitch, f0_ref: float, speaker_range: tuple[float, float] | None = None):
        self.t = pitch.xs()
        hz = pitch.selected_array["frequency"].astype(float)
        st = np.where(hz > 0, 12 * np.log2(np.maximum(hz, 1e-9) / f0_ref), np.nan)
        # remove octave jumps / spikes: drop frames far from a running median of
        # the VOICED neighbours (unvoiced frames must not count, or phrase-final
        # frames, exactly where final pitch is measured, get thrown away)
        pad = np.pad(st, 3, constant_values=np.nan)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN windows
            med = np.nanmedian(np.lib.stride_tricks.sliding_window_view(pad, 7), axis=1)
        st[np.abs(st - med) > 4.0] = np.nan
        # creak / tracking errors at the edges of voiced stretches: real pitch
        # moves continuously, so a one-frame break of > 3 st followed (or
        # preceded) by a short fragment that ends the voicing is not a movement.
        dt = float(self.t[1] - self.t[0]) if len(self.t) > 1 else 0.01
        max_frag = max(2, int(round(0.07 / dt)))
        voiced = ~np.isnan(st)
        k = 0
        while k < len(st):
            if not voiced[k]:
                k += 1
                continue
            e = k
            while e + 1 < len(st) and voiced[e + 1]:
                e += 1
            run = np.arange(k, e + 1)  # one voiced stretch
            breaks = [i for i in run[1:] if abs(st[i] - st[i - 1]) > 3.0]
            if breaks:
                if e - breaks[-1] + 1 <= max_frag:  # short fragment at the end
                    st[breaks[-1]:e + 1] = np.nan
                if breaks[0] - k <= max_frag:  # short fragment at the start
                    st[k:breaks[0]] = np.nan
            k = e + 1
        self.st = st
        v = st[~np.isnan(st)]
        self.lo, self.hi = (np.percentile(v, 5), np.percentile(v, 95)) if len(v) else (-1.0, 1.0)
        if self.hi - self.lo < 2:  # avoid dividing by a tiny range on monotone clips
            mid = (self.hi + self.lo) / 2
            self.lo, self.hi = mid - 1, mid + 1
        if speaker_range is not None:  # measured on more speech than this clip (same f0_ref)
            self.lo, self.hi = speaker_range

    def window(self, a: float, b: float) -> np.ndarray:
        sel = (self.t >= a) & (self.t <= b) & ~np.isnan(self.st)
        return self.st[sel]

    def height(self, st: float) -> float:
        """Position in the speaker's range: 0 = bottom (5th pct), 1 = top (95th pct)."""
        return float(np.clip((st - self.lo) / (self.hi - self.lo), 0, 1))


# ---------------------------------------------------------------- orthographic syllables
_PYPHEN: dict = {}


def _vowel_groups(word: str) -> list[str]:
    """Crude split at vowel groups: V-CV and VC-CV."""
    v = "aeiouy"
    groups = [(m.start(), m.end()) for m in re.finditer(f"[{v}]+", word)]
    if len(groups) < 2:
        return [word]
    cuts = []
    for (_, e1), (s2, _) in zip(groups, groups[1:]):
        cons = s2 - e1
        cuts.append(e1 if cons <= 1 else e1 + 1)
    parts, last = [], 0
    for c in cuts:
        parts.append(word[last:c])
        last = c
    parts.append(word[last:])
    return [p for p in parts if p]


def ortho_syllables(word: str, n_acoustic: int) -> tuple[list[str], bool]:
    """Split an English word into n written syllables if we can. Returns (parts, exact_match)."""
    if n_acoustic <= 1 or len(word) <= 2:
        return [word], n_acoustic <= 1
    try:
        import pyphen

        if "en" not in _PYPHEN:
            _PYPHEN["en"] = pyphen.Pyphen(lang="en_US", left=1, right=2)
        hyph = _PYPHEN["en"].inserted(word).split("-")
    except Exception:
        hyph = [word]
    for cand in (hyph, _vowel_groups(word)):
        if len(cand) == n_acoustic:
            return cand, True
    return (hyph if len(hyph) > 1 else _vowel_groups(word)), False


_CMU: dict | None = None


def lexical_stress(word: str) -> tuple[int, int] | None:
    """(number of syllables, index of the primary-stressed one) from the CMU Pronouncing
    Dictionary (first pronunciation listed), or None if the word isn't in it."""
    global _CMU
    if _CMU is None:
        try:
            import cmudict

            _CMU = cmudict.dict()
        except Exception:
            _CMU = {}
    prons = _CMU.get(word.replace("\u2019", "'"))
    if not prons:
        return None
    vowels = [p for p in prons[0] if p[-1].isdigit()]  # vowels carry a stress digit
    if not vowels:
        return None
    for mark in ("1", "2"):
        for k, p in enumerate(vowels):
            if p.endswith(mark):
                return len(vowels), k
    return len(vowels), 0


def split_written(word: str, n: int) -> tuple[list[str], bool]:
    """Split a written word into n syllables. Returns (parts, exact); exact is False when no
    splitter produced exactly n parts."""
    if n <= 1 or len(word) <= 2:
        return [word], n <= 1
    cands = []
    try:
        import pyphen

        for left, right in ((1, 2), (1, 1), (2, 2)):
            key = f"en{left}{right}"
            if key not in _PYPHEN:
                _PYPHEN[key] = pyphen.Pyphen(lang="en_US", left=left, right=right)
            cands.append(_PYPHEN[key].inserted(word).split("-"))
    except Exception:
        pass
    cands.append(_vowel_groups(word))
    for cand in cands:
        if len(cand) == n:
            return cand, True
    return max(cands, key=len), False


def spell_accent(word: str, n_acoustic: int, k_acoustic: int, rel: float) -> tuple[str, bool]:
    """Write `word` with its accented syllable in capitals. Returns (text, exact).

    English focus accents fall on the word's lexically stressed syllable, so the syllable is
    taken from the pronunciation dictionary when the word is in it. Otherwise it falls back
    to the acoustic syllable (index k_acoustic of n_acoustic, at relative position `rel` in
    the word). exact is False when the written split is a guess.
    """
    lex = lexical_stress(word)
    if lex is not None:
        n, k = lex
        parts, exact = split_written(word, n)
        if not exact and len(parts) > 1:
            k = min(round(k * (len(parts) - 1) / max(n - 1, 1)), len(parts) - 1)
        elif not exact:
            k = 0
    else:
        parts, exact = ortho_syllables(word, n_acoustic)
        k = k_acoustic if exact else min(int(len(parts) * rel), len(parts) - 1)
    return "".join(p.upper() if q == k else p for q, p in enumerate(parts)), exact


def final_segment(track: "Track", phrase_start: float, phrase_end: float, window: float):
    """Cleaned voiced F0 (st) over the last `window` seconds of voiced speech in the phrase.
    Returns (frames, time of the first frame)."""
    sel = (track.t >= phrase_start) & (track.t <= phrase_end) & ~np.isnan(track.st)
    t, st = track.t[sel], track.st[sel]
    if not len(t):
        return np.array([]), phrase_end
    keep = t >= t[-1] - window
    return st[keep], float(t[keep][0])


def accent_scores(syls, f0_sd: float) -> dict:
    """Prominence of each syllable in a phrase, corrected for declination.

    Pitch tends to drift down over a phrase, which makes early syllables look more prominent.
    A line is fitted to the syllables' F0 maxima over time (Theil-Sen, robust to the accent
    itself); if it falls, its trend is removed from the F0 part of the prominence score
    (weight WEIGHTS['f0'] from the engine), scaled by `declination`. Returns {id(syllable): score}.
    """
    from .engine import WEIGHTS

    base = {id(s): float(np.nan_to_num(s.prominence, nan=-9.0)) for _, _, s in syls}
    k = THRESHOLDS["declination"]
    pts = [(s.peak, s.f0_st) for _, _, s in syls if np.isfinite(s.f0_st)]
    if k <= 0 or len(pts) < 3 or f0_sd <= 0:
        return base
    t = np.array([p[0] for p in pts]); f = np.array([p[1] for p in pts])
    slopes = [(f[j] - f[i]) / (t[j] - t[i]) for i in range(len(t)) for j in range(i + 1, len(t)) if t[j] > t[i]]
    slope = min(float(np.median(slopes)), 0.0) if slopes else 0.0
    if slope == 0.0:
        return base
    tm = float(np.mean(t))
    for _, _, s in syls:
        if np.isfinite(s.f0_st):
            base[id(s)] -= k * WEIGHTS["f0"] * slope * (s.peak - tm) / f0_sd
    return base


def final_symbol(d: float, h: float, track, intensity, words, t0: float, t1: float) -> tuple[str, str, float]:
    """GAT 2 final symbol for a phrase ending. Returns (symbol, how it was decided, confidence).

    Pitch decides the clear cases: a clear high rise (>= rise_high st, ending at >= high_end of the
    speaker's range) is '?', and a fall ending at the bottom (<= low_end of the range) is '.'.
    Otherwise the contour classifier (contour.py) decides final / continuing / appeal from pitch,
    timing and loudness, and the symbol follows both the class and the measured direction, so it
    keeps its GAT 2 meaning: a 'final' fall that doesn't reach the bottom is ';', an 'appeal' that
    doesn't fall is '?', and anything that neither rises nor falls by `level` st is '-'.
    """
    T = THRESHOLDS
    rising, falling = d >= T["level"], d <= -T["level"]
    if d >= T["rise_high"] and h >= T["high_end"]:
        return "?", "clear high rise", 1.0
    if falling and h <= T["low_end"]:
        return ".", "clear fall to the bottom of the range", 1.0
    cls, p = contour.classify(contour.features(track, intensity, words, t0, t1, final_movement))
    if cls == "appeal" and not falling:
        sym = "?"
    else:
        sym = "," if rising else ";" if falling else "-"
    return sym, f"classified as {cls}", p


def final_movement(seg: np.ndarray, edge: int = 3) -> tuple[float, float]:
    """(change in st, end value) of the final pitch movement.

    The end value is the median of the last `edge` frames. The movement is measured from the
    turning point before it: from the highest pitch for a fall, from the lowest for a rise;
    whichever change is larger wins (5th/95th percentiles, so single stray frames don't count).
    """
    end = float(np.median(seg[-edge:]))
    body = seg[:-edge] if len(seg) > edge + 1 else seg
    fall = end - float(np.percentile(body, 95))
    rise = end - float(np.percentile(body, 5))
    return (rise if abs(rise) >= abs(fall) else fall), end


# ---------------------------------------------------------------- data out
@dataclass
class Token:
    text: str
    kind: str  # word | accent | final | pause | jump
    reason: str | None = None
    uncertain: bool = False
    t0: float | None = None
    t1: float | None = None


@dataclass
class Line:
    tokens: list[Token] = field(default_factory=list)
    t0: float = 0.0
    t1: float = 0.0
    is_pause: bool = False


def _pause_symbol(d: float) -> str:
    if d < 0.2:
        return "(.)"
    if d < 0.5:
        return "(-)"
    if d < 0.8:
        return "(--)"
    if d <= 1.0:
        return "(---)"
    return f"({d:.1f})"


# ---------------------------------------------------------------- main
def draft(words, pitch, intensity, f0_ref: float, speaker_range: tuple[float, float] | None = None,
          use_punctuation: bool = False) -> dict:
    """English only. speaker_range = (low, high) in semitones re. f0_ref, when the speaker's
    pitch range was measured on more speech than this clip (e.g. the whole recording).

    use_punctuation: also use the speech recogniser's punctuation as a phrase-boundary cue
    (with the PUNCTUATION settings). Off by default: punctuation reflects grammar, not sound."""
    T = {**THRESHOLDS, **(PUNCTUATION if use_punctuation else {})}
    track = Track(pitch, f0_ref, speaker_range)
    n = len(words)

    # -- 1. silences from intensity (independent of the aligned word edges)
    from .engine import find_silences

    silences = find_silences(intensity, T["min_silence"])

    # assign each silence to the word boundary it falls in (between the last
    # nucleus of word i and the first nucleus of word i+1)
    gap = [0.0] * max(n - 1, 0)
    for a, b in silences:
        mid = (a + b) / 2
        for i in range(n - 1):
            left = words[i].syllables[-1].peak if words[i].syllables else words[i].end
            right = words[i + 1].syllables[0].peak if words[i + 1].syllables else words[i + 1].start
            if left < mid < right:
                gap[i] += b - a
                break

    # spread of syllable F0 maxima in the clip: the scale of the F0 part of the prominence score
    f0s = np.array([s.f0_st for w in words for s in w.syllables], float)
    f0_sd = float(np.nanstd(f0s)) if np.isfinite(f0s).sum() > 1 else 0.0

    # -- 2. phrase boundaries (two-stage sequential prosodic model; phrasing.py)
    boundaries: dict[int, tuple[bool, str]] = {}  # i -> (uncertain, reason) for boundary after word i
    if n > 1:
        gaps, word_durs = phrasing.gap_features(words, track, pitch, intensity, f0_ref, gap_silences=gap)
        b_probs = phrasing.score_gaps(gaps, word_durs)
        b_thr = T["boundary_prob"]
        for i, (g, pr) in enumerate(zip(gaps, b_probs)):
            if gap[i] >= T["long_pause"]:
                boundaries[i] = (gap[i] < T["sure_pause"], f"pause of {gap[i]:.2f} s")
                continue
            eff_pr = float(pr)
            cues = []
            if gap[i] > 0:
                cues.append(f"pause ({gap[i]:.2f} s)")
            if g["rel_len"] >= T["lengthening"]:
                cues.append(f"final lengthening ×{g['rel_len']:.1f}")
            if g["anacrusis"] >= 0.30:
                cues.append("faster next onset")
            if g["f0_up"] >= T["reset"]:
                cues.append(f"pitch reset +{g['f0_up']:.1f} st")
            if g["cwt_mult"] >= 0.35:
                cues.append("prosodic boundary valley")
            if T["w_punct"] > 0 and PUNCT.search(words[i].text):
                logit = np.log(np.clip(eff_pr, 1e-4, 1.0 - 1e-4) / np.clip(1.0 - eff_pr, 1e-4, 1.0 - 1e-4))
                eff_pr = float(1.0 / (1.0 + np.exp(-(logit + T["w_punct"]))))
                cues.append("punctuation from speech recognition")
            if eff_pr >= b_thr:
                detail = "; ".join(cues) if cues else "prosodic contour discontinuity"
                boundaries[i] = (eff_pr < min(0.88, b_thr + 0.14), f"{detail} (p={eff_pr:.0%})")

    # phrases = runs of word indices
    phrases, cur = [], []
    for i in range(n):
        cur.append(i)
        if i in boundaries or i == n - 1:
            phrases.append(cur)
            cur = []

    # -- 3. build each phrase line
    lines: list[Line] = []
    for p_idx, ids in enumerate(phrases):
        line = Line(t0=words[ids[0]].start, t1=words[ids[-1]].end)
        syls = [(i, j, s) for i in ids for j, s in enumerate(words[i].syllables)]

        # focus accent: most prominent syllable in the phrase (corrected for declination)
        acc = None
        if syls:
            adj = accent_scores(syls, f0_sd)
            ranked = sorted(syls, key=lambda x: -adj[id(x[2])])
            top = ranked[0]
            margin = (float(np.nan_to_num(adj[id(top[2])] - adj[id(ranked[1][2])], nan=0.0))
                      if len(ranked) > 1 else 9.0)  # NaN = can't tell = uncertain
            acc = (top[0], top[1], margin)

        # pitch jump into the focus-accented word (jumps elsewhere are not marked:
        # in lively speech they are too frequent to count as striking)
        jumps: dict[int, tuple[str, float]] = {}  # word index -> (symbol, size)
        prev = None
        for i, j, s in syls:
            seg = track.window(s.start, s.end)
            if len(seg) >= 3:
                val = float(np.median(seg))
                if prev is not None and abs(val - prev) >= T["jump"] and j == 0 and acc and i == acc[0]:
                    jumps[i] = ("↑" if val > prev else "↓", val - prev)
                prev = val

        for i in ids:
            w = words[i]
            text = PUNCT.sub("", w.text).lower()
            if i in jumps:
                sym, size = jumps[i]
                line.tokens.append(Token(sym, "jump", f"pitch jump {size:+.1f} st into the accented word "
                                                      "(fine-transcript symbol)", abs(size) < T["jump"] + 2,
                                         w.start, w.end))
            if acc and acc[0] == i:
                rel = (w.syllables[acc[1]].peak - w.start) / max(w.end - w.start, 1e-6)
                shown, exact = spell_accent(text, len(w.syllables), acc[1], rel)
                s = w.syllables[acc[1]]
                why = (f"focus accent: most prominent syllable in this phrase (z = {s.prominence:+.2f}, "
                       f"F0 max {s.f0_st:+.1f} st, {s.intensity:.0f} dB, {s.duration * 1000:.0f} ms)")
                unsure = []
                if acc[2] < T["accent_margin"]:
                    unsure.append(f"only {acc[2]:.2f} z ahead of the next syllable")
                if not exact:
                    unsure.append("written syllable split is a guess")
                if unsure:
                    why += "; uncertain: " + ", ".join(unsure)
                line.tokens.append(Token(shown, "accent", why, bool(unsure), w.start, w.end))
            else:
                line.tokens.append(Token(text, "word", None, False, w.start, w.end))

            # pause inside the phrase (not a boundary)
            if i != ids[-1] and gap[i] > 0:
                line.tokens.append(Token(_pause_symbol(gap[i]), "pause", f"silence of {gap[i]:.2f} s",
                                         gap[i] < 0.2, w.end, words[i + 1].start))

        # final pitch movement: the last `final_window` seconds of voiced speech in the phrase,
        # measured from the turning point of the movement (highest or lowest pitch) to the end
        last_w = words[ids[-1]]
        seg, t_from = final_segment(track, words[ids[0]].start, last_w.end, T["final_window"])
        if len(seg) >= 4:
            d, b = final_movement(seg)
            h = track.height(b)
            sym, how, p = final_symbol(d, h, track, intensity, words, words[ids[0]].start, last_w.end)
            names = {"?": "rising high", ",": "rising to mid", "-": "level", ";": "falling to mid",
                     ".": "falling low"}
            few = len(seg) < 6
            why = (f"final pitch {names[sym]}: {'rose' if d > 0 else 'fell'} {abs(d):.1f} st towards the end "
                   f"of the phrase, ending at {round(h * 100)}% of the speaker's range ({how})")
            unsure = ([f"classifier only {p:.0%} sure"] if p < T["final_confidence"] else []) +                      ([f"only {len(seg)} pitch frames"] if few else [])
            if unsure:
                why += "; uncertain: " + ", ".join(unsure)
            line.tokens.append(Token(sym, "final", why, bool(unsure), t_from, last_w.end))
        else:
            line.tokens.append(Token("-", "final", "no reliable pitch at the end of the phrase; "
                                                   "level is only a placeholder", True, last_w.end, last_w.end))
        lines.append(line)

        # pause between phrases: its own line
        if p_idx < len(phrases) - 1:
            i = ids[-1]
            unsure, why = boundaries[i]
            if gap[i] > 0:
                pl = Line(t0=words[i].end, t1=words[i + 1].start, is_pause=True)
                pl.tokens.append(Token(_pause_symbol(gap[i]), "pause",
                                       f"silence of {gap[i]:.2f} s between phrases",
                                       gap[i] < 0.2, words[i].end, words[i + 1].start))
                lines.append(pl)
            # remember why the phrase ended, on its final symbol
            fin = line.tokens[-1]
            fin.reason = (fin.reason or "") + f". Phrase boundary: {why}" + (" (uncertain)" if unsure else "")
            fin.uncertain = fin.uncertain or unsure

    return {
        "level": "basic (+ ↑↓ pitch jumps)",
        "lines": [{
            "t0": round(l.t0, 3), "t1": round(l.t1, 3), "pause": l.is_pause,
            "tokens": [{"text": t.text, "kind": t.kind, "reason": t.reason, "uncertain": t.uncertain,
                        "t0": None if t.t0 is None else round(t.t0, 3),
                        "t1": None if t.t1 is None else round(t.t1, 3)} for t in l.tokens],
        } for l in lines],
        "text": to_text(lines),
        "thresholds": T,
    }


def _join(tokens: list[Token]) -> str:
    out = ""
    for t in tokens:
        if t.kind == "final":
            out += t.text  # attached: "car."
        elif t.kind == "jump":
            out += (" " if out else "") + t.text  # attached to the next word: "↑GREAT"
        elif out and not out.endswith(("↑", "↓")):
            out += " " + t.text
        else:
            out += t.text
    return out


def to_text(lines: list[Line], speaker: str = "S") -> str:
    rows = []
    for k, l in enumerate(lines, start=1):
        label = f"{speaker}:" if k == 1 else ""
        rows.append(f"{k:03d}   {label:<4}{_join(l.tokens)}")
    return "\n".join(rows)
