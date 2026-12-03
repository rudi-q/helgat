"""Self-contained Santa Barbara Corpus (SBCSAE) reader, window loader, and scorer for training.

Reads Du Bois discourse-transcription `.trn` files, extracts ~45 s non-spanning intonation-unit
windows, caches (or loads pre-cached) Whisper + MMS word timings, and computes aligned Cohen's
kappa and precision/recall/F1 metrics for phrase boundaries, pauses, pause-length class, and
phrase-final pitch classes.
"""

from __future__ import annotations

import difflib
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Fixed recording-disjoint split (established in 0.3.0; each half contains a phone call,
# a monologue-like recording, and multi-party conversations):
TUNE_SIDS = ["SBC028", "SBC005", "SBC007", "SBC025", "SBC041", "SBC043"]
TEST_SIDS = ["SBC052", "SBC017", "SBC020", "SBC040", "SBC036"]

DT_CLASS = {".": "final/falling", ",": "continuing", "?": "appeal/rising"}
GAT_CLASS = {".": "final/falling", ";": "final/falling", ",": "continuing", "-": "continuing", "?": "appeal/rising"}
GAT_CLASS_ALT = {".": "final/falling", ";": "continuing", ",": "continuing", "-": "continuing", "?": "appeal/rising"}
CLASSES_3 = ["final/falling", "continuing", "appeal/rising"]

NONLEXICAL = {"heh", "huh", "hn", "hnh", "ehh", "ehhh", "ih", "whh", "hh", "h", "m", "th", "d"}
SPELLING = {
    "jus": "just", "an": "and", "abou": "about", "twenny": "twenty", "ril": "real", "evrything": "everything",
    "cuz": "because", "cathlic": "catholic", "sd": "said", "unnerstand": "understand", "presiden": "president",
    "punishmen": "punishment", "don": "dont", "tha": "that", "thiss": "this", "uh": "um",
}
SPLIT = {"yiknow": ["you", "know"], "26": ["twenty", "six"], "hed": ["he", "would"]}
SKIP = re.compile(r"^(?:\(+[A-Z_ ]+\)+|\(H\)|\(Hx\)|\(TSK\)|@+|%+|X+|<[A-Z@%]+|[A-Z@%]+>|&)$")
HYP_PAUSE = {"(.)": 0.1, "(-)": 0.35, "(--)": 0.65, "(---)": 0.9}


@dataclass
class IU:
    start: float
    end: float
    speaker: str
    text: str
    overlap: bool = False
    terminal: str | None = None


@dataclass
class RefWord:
    text: str
    norm: str
    accent: bool = False
    boundary: bool = False
    final: str | None = None
    pause_after: float | None = None


@dataclass
class SBCWindow:
    sid: str
    a: float
    b: float
    words: list           # helgat.speech2gat2.engine.Word (window-relative times)
    pitch: object         # parselmouth.Pitch
    intensity: object     # parselmouth.Intensity (floor-clipped)
    f0_ref: float
    speaker_range: tuple[float, float]
    ref: list[RefWord]


def normalise(token: str) -> list[str]:
    t = token
    if re.match(r"^'at", t):
        t = "th" + t[1:]
    if t in ("'n'", "'n"):
        t = "and"
    t = re.sub(r"[^A-Za-z0-9]", "", t).lower()
    if not t:
        return []
    if t in SPLIT:
        return SPLIT[t]
    return [SPELLING.get(t, t)]


def terminal_of(text: str) -> str | None:
    t = re.sub(r"\[\d*|\d*\]", "", text)
    t = re.sub(r"<[A-Z@%]+|[A-Z@%]+>", "", t)
    t = re.sub(r"\((?:H|Hx|TSK|[A-Z_ ]+)\)", "", t)
    t = re.sub(r"[@%=~]+", "", t).rstrip()
    if t.endswith("--"):
        return "--"
    if t and t[-1] in ".,?":
        if t[-1] == "." and t.endswith(".."):
            return None
        return t[-1]
    return None


def read_trn(path: Path) -> list[IU]:
    raw = path.read_bytes().decode("latin-1").replace("\r", "")
    ius: list[IU] = []
    speaker = ""
    for line in raw.split("\n"):
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) >= 4 and re.fullmatch(r"\s*[\d.]+\s*", parts[0]) and re.fullmatch(r"\s*[\d.]+\s*", parts[1]):
            t0, t1, spk, text = parts[0], parts[1], parts[2], "\t".join(parts[3:])
        elif len(parts) >= 3 and re.fullmatch(r"\s*[\d.]+\s+[\d.]+\s*", parts[0]):
            t0, t1 = parts[0].split()
            spk, text = parts[1], "\t".join(parts[2:])
        else:
            continue
        spk = spk.strip().rstrip(":")
        if spk:
            speaker = spk
        try:
            iu = IU(float(t0), float(t1), speaker, text.strip())
        except ValueError:
            continue
        iu.overlap = "[" in text or "]" in text
        iu.terminal = terminal_of(text)
        ius.append(iu)
    return ius


def sbc_words(ius: list[IU]) -> list[RefWord]:
    words: list[RefWord] = []
    for iu in ius:
        text = re.sub(r"\[\d*|\d*\]", "", iu.text)
        text = re.sub(r"<([A-Z@%]+)\s", " ", text)
        text = re.sub(r"\s([A-Z@%]+)>", " ", text)
        text = re.sub(r"\(\([^)]*\)\)", " ", text)
        line: list[RefWord] = []
        for tok in text.split():
            if tok in ("..", "..."):
                d = 0.1 if tok == ".." else 0.35
                prev = line[-1] if line else (words[-1] if words else None)
                if prev is not None:
                    prev.pause_after = max(prev.pause_after or 0.0, d)
                continue
            if tok == "--" or SKIP.match(tok):
                continue
            core = tok.replace("=", "").replace("@", "").replace("~", "")
            core = re.sub(r"[.,?]+$", "", core)
            for piece in [p for p in core.split("-") if p]:
                for n in normalise(piece):
                    if n in NONLEXICAL or n in ("x",):
                        continue
                    line.append(RefWord(text=piece, norm=n))
        if line:
            line[-1].boundary = True
            line[-1].final = iu.terminal if iu.terminal in DT_CLASS else None
            words.extend(line)
    return words


def cut_windows(ius: list[IU], target: float = 45.0, lo: float = 30.0, hi: float = 60.0,
                max_minutes: float = 15.0) -> list[tuple[float, float]]:
    spans = sorted((i.start, i.end) for i in ius if i.end > i.start)
    cuts, reach = [], 0.0
    for k, (s, e) in enumerate(spans):
        if k and s >= reach - 1e-6:
            cuts.append(s)
        reach = max(reach, e)
    out, t0 = [], spans[0][0]
    for c in cuts:
        if c - t0 >= target:
            out.append((t0, c))
            t0 = c
    if reach - t0 >= lo:
        out.append((t0, reach))
    wins = [w for w in out if lo <= w[1] - w[0] <= 2 * hi]
    total_min = sum(b - a for a, b in wins) / 60.0
    if total_min <= max_minutes:
        return wins
    k = max(1, round(len(wins) * max_minutes / total_min))
    step = len(wins) / k
    return [wins[int(i * step)] for i in range(k)]


def parse_helgat(transcript) -> list[RefWord]:
    words: list[RefWord] = []
    for line in transcript.lines:
        line_words: list[RefWord] = []
        for s in line.symbols:
            if s.kind in ("word", "accent"):
                for k, n in enumerate(normalise(s.text)):
                    line_words.append(RefWord(text=s.text, norm=n, accent=(s.kind == "accent" and k == 0)))
            elif s.kind == "final" and line_words:
                line_words[-1].final = s.text
            elif s.kind == "pause":
                d = HYP_PAUSE.get(s.text) or float(s.text.strip("()"))
                prev = line_words[-1] if line_words else (words[-1] if words else None)
                if prev is not None:
                    prev.pause_after = (prev.pause_after or 0.0) + d
        if line_words:
            line_words[-1].boundary = True
            words.extend(line_words)
    return words


def kappa(pairs: list[tuple]) -> float | None:
    if not pairs:
        return None
    n = len(pairs)
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n ** 2)
    return None if pe == 1 else (po - pe) / (1 - pe)


def binary_metrics(pairs: list[tuple[bool, bool]]) -> dict:
    tp = sum(a and b for a, b in pairs)
    fp = sum((not a) and b for a, b in pairs)
    fn = sum(a and not b for a, b in pairs)
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f = 2 * p * r / (p + r) if p and r else None
    return {"n": len(pairs), "precision": p, "recall": r, "f1": f, "kappa": kappa(pairs)}


def categorical_metrics(pairs: list[tuple[str, str]]) -> dict:
    if not pairs:
        return {"n": 0, "accuracy": 0.0, "kappa": None}
    return {"n": len(pairs), "accuracy": sum(a == b for a, b in pairs) / len(pairs), "kappa": kappa(pairs)}


def compare_streams(ref: list[RefWord], hyp: list[RefWord], ref_class=DT_CLASS.get, hyp_class=GAT_CLASS_ALT.get) -> dict:
    a, b = [w.norm for w in ref], [w.norm for w in hyp]
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    match = {blk.a + k: blk.b + k for blk in sm.get_matching_blocks() for k in range(blk.size)}
    gaps = [(i, j) for i, j in match.items() if match.get(i + 1) == j + 1]
    term = [(ref_class(ref[i].final), hyp_class(hyp[j].final)) for i, j in gaps
            if ref[i].boundary and hyp[j].boundary and ref[i].final and hyp[j].final]
    term = [(x, y) for x, y in term if x and y]
    return {
        "n_ref": len(ref), "n_hyp": len(hyp), "aligned": len(match),
        "boundary": [(ref[i].boundary, hyp[j].boundary) for i, j in gaps],
        "pause": [(ref[i].pause_after is not None, hyp[j].pause_after is not None) for i, j in gaps],
        "pause_len": [("micro" if ref[i].pause_after < 0.2 else "longer",
                       "micro" if hyp[j].pause_after < 0.2 else "longer")
                      for i, j in gaps if ref[i].pause_after is not None and hyp[j].pause_after is not None],
        "terminal": term,
    }


def pooled_metrics(parts: list[dict]) -> dict:
    cat = lambda k: [p for d in parts for p in d[k]]  # noqa: E731
    return {
        "boundary": binary_metrics(cat("boundary")),
        "pause": binary_metrics(cat("pause")),
        "pause_len": categorical_metrics(cat("pause_len")),
        "terminal": categorical_metrics(cat("terminal")),
    }


def align_word_supervision(words: list, ref: list[RefWord]) -> tuple[dict[int, bool], dict[int, str]]:
    """Map aligned word index `k` -> `(is_boundary, terminal_class)` via difflib alignment to `ref`."""
    hyp_norms, w_map = [], []
    for k, wd in enumerate(words):
        ns = normalise(wd.text)
        for si, nm in enumerate(ns):
            hyp_norms.append(nm)
            w_map.append((k, si == len(ns) - 1))
    sm = difflib.SequenceMatcher(None, [rw.norm for rw in ref], hyp_norms, autojunk=False)
    match = {blk.a + q: blk.b + q for blk in sm.get_matching_blocks() for q in range(blk.size)}
    gap_lbls: dict[int, bool] = {}
    bnd_finals: dict[int, str] = {}
    for ri, hj in match.items():
        if match.get(ri + 1) == hj + 1:
            wk, is_end = w_map[hj]
            wk_n, _ = w_map[hj + 1]
            if is_end and wk_n == wk + 1:
                gap_lbls[wk] = bool(ref[ri].boundary)
                if ref[ri].boundary and ref[ri].final in DT_CLASS:
                    bnd_finals[wk] = DT_CLASS[ref[ri].final]
    return gap_lbls, bnd_finals


def _nan(x) -> float:
    return np.nan if x is None else float(x)


def load_recording_windows(sid: str, wav_dir: Path, trn_dir: Path,
                           cache_dir: Path | None = None) -> list[SBCWindow]:
    """Load ~45 s windows for recording `sid`.

    If `cache_dir / sid` contains cached `.json` files (as written by `sbc_bench.py` or a prior run
    of this function), word timings and syllables are loaded directly from JSON without re-running
    Whisper/MMS; otherwise `engine.analyze` is run and cached if `cache_dir` is provided.
    """
    from helgat.speech2gat2 import api, engine, rules

    wav_path = wav_dir / f"{sid}.wav"
    if not wav_path.exists():
        # Case-insensitive fallback
        cands = [p for p in wav_dir.glob("*.wav") if p.stem.upper() == sid.upper()]
        if not cands:
            raise FileNotFoundError(f"WAV file not found for {sid} in {wav_dir}")
        wav_path = cands[0]

    trn_path = trn_dir / f"{sid}.trn"
    if not trn_path.exists():
        cands = [p for p in trn_dir.glob("*.trn") if p.stem.upper() == sid.upper()]
        if not cands:
            raise FileNotFoundError(f"TRN file not found for {sid} in {trn_dir}")
        trn_path = cands[0]

    snd = engine.load_sound(wav_path)
    whole = snd.to_pitch_ac(time_step=0.01, pitch_floor=60, pitch_ceiling=500)
    hz = whole.selected_array["frequency"]
    f0 = float(np.median(hz[hz > 0]))
    tr = rules.Track(whole, f0)
    rng = (float(tr.lo), float(tr.hi))
    ius = read_trn(trn_path)

    sdir = (cache_dir / sid) if cache_dir is not None else None
    json_files = sorted(sdir.glob("*.json")) if (sdir is not None and sdir.exists()) else []

    out: list[SBCWindow] = []
    if json_files:
        for f in json_files:
            a, b = (float(x) for x in f.stem.split("-"))
            d = json.loads(f.read_text(encoding="utf-8"))
            inside = [i for i in ius if i.start >= a - 1e-6 and i.end <= b + 1e-6]
            ref = sbc_words(inside)
            if not ref or not d.get("words"):
                continue
            part = snd.extract_part(from_time=a, to_time=min(b, snd.xmax), preserve_times=False)
            pitch = part.to_pitch_ac(time_step=0.01, pitch_floor=60, pitch_ceiling=500)
            inten = part.to_intensity(minimum_pitch=100, time_step=0.005)
            inten.values = np.maximum(inten.values, inten.values.max() - 50)
            words = [
                engine.Word(w["text"], w["start"] - a, w["end"] - a,
                            [engine.Syllable(s["start"] - a, s["end"] - a, s["peak"] - a,
                                             _nan(s["f0_st"]), _nan(s["intensity_db"]), _nan(s["prominence"]))
                             for s in w["syllables"]])
                for w in d["words"]
            ]
            out.append(SBCWindow(sid, a, b, words, pitch, inten, f0, rng, ref))
        return out

    # Run Whisper + MMS forced alignment from scratch and optionally cache
    if sdir is not None:
        sdir.mkdir(parents=True, exist_ok=True)
    for a, b in cut_windows(ius):
        inside = [i for i in ius if i.start >= a - 1e-6 and i.end <= b + 1e-6]
        ref = sbc_words(inside)
        if not ref:
            continue
        part = snd.extract_part(from_time=a, to_time=min(b, snd.xmax), preserve_times=False)
        try:
            words, pitch, inten, f0_ref = engine.analyze(part, api.WHISPER_MODEL, api.LANGUAGE, engine._noop, f0_ref=f0)
        except ValueError:
            continue
        if sdir is not None:
            g = rules.draft(words, pitch, inten, f0_ref, rng)
            tr_obj = api._build(g, words, f0_ref, a, min(b, snd.duration))
            (sdir / f"{a:08.3f}-{b:08.3f}.json").write_text(
                json.dumps(tr_obj.to_dict(), ensure_ascii=False), encoding="utf-8"
            )
        out.append(SBCWindow(sid, a, b, words, pitch, inten, f0, rng, ref))
    return out
