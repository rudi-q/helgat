"""Acoustic engine: words, timing, syllables and prominence.

Copied verbatim from the reference implementation; see METHOD.md for every parameter.

  1. Words            faster-whisper (word_timestamps=True)
  2. Word timing      MMS forced aligner (torchaudio), plus word-edge fixes
  3. Syllable nuclei  voiced intensity peaks that stand out from the surrounding
                      dips (after de Jong & Wempe 2009)
  4. Features         per syllable: F0 max (semitones re. speaker median),
                      mean intensity (dB), duration (s)
  5. Prominence       weighted sum of z-scores of those three features;
                      word prominence = its strongest syllable
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import tempfile
import warnings

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import parselmouth

WEIGHTS = {"f0": 0.4, "intensity": 0.4, "duration": 0.2}
MIN_DIP_DB = 2.0  # a nucleus must rise this much above the dip before it


@dataclass
class Syllable:
    start: float
    end: float
    peak: float
    f0_st: float = np.nan
    intensity: float = np.nan
    prominence: float = np.nan

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class Word:
    text: str
    start: float
    end: float
    syllables: list[Syllable] = field(default_factory=list)

    @property
    def prominence(self) -> float:
        vals = [s.prominence for s in self.syllables if np.isfinite(s.prominence)]
        return max(vals) if vals else np.nan


_MODELS: dict = {}
LOG = logging.getLogger("helgat")
TARGET_SR = 16000        # every input is resampled to this rate, the same way (see to_mono16k)
ALIGN_CHUNK = 30.0       # s; forced alignment runs on pieces of at most about this length
ALIGN_WHOLE_UP_TO = 45.0  # s; shorter audio is aligned in one piece
NO_SPEECH = 0.6          # drop a recognised segment if Whisper's no-speech probability is above this ...
NO_SPEECH_WORD_P = 0.3   # ... and its mean word probability is below this (tones, noise)
LOW_CONFIDENCE = 0.6     # warn when the mean word probability of the whole result is below this
SEED = 0                 # fixed seed for Whisper's sampling fallback, so repeated runs agree


def to_mono16k(snd: parselmouth.Sound) -> parselmouth.Sound:
    """The single path every input takes: mix to mono, resample to 16 kHz with Praat, start at time 0."""
    if snd.n_channels > 1:
        snd = snd.convert_to_mono()
    if abs(snd.sampling_frequency - TARGET_SR) > 1e-6:
        snd = snd.resample(TARGET_SR)
    return parselmouth.Sound(np.asarray(snd.values, dtype=np.float64).copy(), sampling_frequency=TARGET_SR)


def _model_cached(kind: str, name: str) -> bool:
    try:
        if kind == "whisper":
            from huggingface_hub import try_to_load_from_cache

            return isinstance(try_to_load_from_cache(f"Systran/faster-whisper-{name}", "model.bin"), str)
        import torch

        return (Path(torch.hub.get_dir()) / "checkpoints" / "model.pt").exists()
    except Exception:
        return True  # don't warn if we can't tell


def _noop(*args, **kwargs):
    pass


def default_threads() -> int:
    """CPU threads for Whisper: half the logical cores, between 4 and 8."""
    return max(4, min(8, (os.cpu_count() or 8) // 2))


def recognize_words(snd: parselmouth.Sound, model_name: str, lang: str | None,
               progress=_noop, meta: dict | None = None, cpu_threads: int | None = None) -> list[Word]:
    from faster_whisper import WhisperModel

    threads = cpu_threads or default_threads()
    key = (model_name, threads)
    if key not in _MODELS:
        progress("load_asr", detail=f"Whisper {model_name}")
        if not _model_cached("whisper", model_name):
            LOG.warning("helgat: downloading the speech recogniser (Whisper %s, about 145 MB); first use only",
                        model_name)
        _MODELS[key] = WhisperModel(model_name, device="cpu", compute_type="int8", cpu_threads=threads)
    progress("transcribe", 0.0)
    # pass raw 16 kHz samples, so faster-whisper never has to decode the file itself
    audio = to_mono16k(snd).values[0].astype(np.float32)
    try:  # Whisper falls back to random sampling when greedy decoding fails; a fixed seed keeps runs identical
        import ctranslate2

        ctranslate2.set_random_seed(SEED)
    except Exception:
        pass
    segments, info = _MODELS[key].transcribe(audio, language=lang, word_timestamps=True)
    if meta is not None:
        meta["language"] = info.language  # detected when lang is None
    words, probs, dropped = [], [], 0
    for seg in segments:  # lazy generator: each segment is decoded as we iterate
        seg_words = [w for w in (seg.words or []) if w.word.strip()]
        mean_p = float(np.mean([w.probability for w in seg_words])) if seg_words else 0.0
        if seg.no_speech_prob > NO_SPEECH and mean_p < NO_SPEECH_WORD_P:
            dropped += 1  # a tone, noise or music "recognised" as a word or two
            continue
        for w in seg_words:
            words.append(Word(w.word.strip(), float(w.start), float(w.end)))
            probs.append(float(w.probability))
        progress("transcribe", min(1.0, seg.end / max(snd.duration, 1e-6)),
                 detail=f"{len(words)} words so far")
    confidence = float(np.mean(probs)) if probs else None
    if meta is not None:
        meta["asr_confidence"] = confidence
        meta["dropped_segments"] = dropped
    if confidence is not None and confidence < LOW_CONFIDENCE:
        warnings.warn(f"speech recognition is unsure (mean word probability {confidence:.2f}): the audio may "
                      "not be clear English speech, so the GAT 2 draft is unreliable", UserWarning, stacklevel=3)
    return words


def _romanize(text: str) -> str:
    """Map a word onto the MMS aligner alphabet (a-z and ')."""
    import unicodedata

    text = text.lower().replace("ß", "ss").replace("’", "'")
    text = unicodedata.normalize("NFKD", text)  # ä -> a + combining mark
    return "".join(c for c in text if "a" <= c <= "z" or c == "'")


def align(snd: parselmouth.Sound, words: list[Word], progress=_noop) -> None:
    """Replace Whisper's rough word times with MMS forced-alignment times (in place)."""
    import torch
    from torchaudio.pipelines import MMS_FA

    if "mms" not in _MODELS:
        progress("load_aligner", detail="MMS forced aligner")
        if not _model_cached("mms", ""):
            LOG.warning("helgat: downloading the forced aligner (Meta MMS, about 1.2 GB, licence CC BY-NC 4.0); "
                        "first use only")
        _MODELS["mms"] = (MMS_FA.get_model(with_star=False).eval(),
                          MMS_FA.get_tokenizer(), MMS_FA.get_aligner())
    model, tokenizer, aligner = _MODELS["mms"]
    progress("align", detail=f"{len(words)} words")

    snd16 = to_mono16k(snd)
    samples = snd16.values[0].astype(np.float32)
    # The aligner's memory grows quickly with length, so long audio is aligned in pieces of about
    # ALIGN_CHUNK seconds, cut in the widest gaps between recognised words.
    for t0, t1, idx in _align_chunks(words, snd16.duration):
        idx = [i for i in idx if _romanize(words[i].text)]
        if not idx:
            continue
        audio = torch.from_numpy(samples[int(round(t0 * TARGET_SR)):int(round(t1 * TARGET_SR))])[None]
        try:
            with torch.inference_mode():
                emission, _ = model(audio)
            spans = aligner(emission[0], tokenizer([_romanize(words[i].text) for i in idx]))
        except Exception:  # e.g. more letters than audio frames: keep Whisper's times for this piece
            continue
        sec_per_frame = audio.shape[1] / emission.shape[1] / TARGET_SR
        for i, sp in zip(idx, spans):
            words[i].start = t0 + sp[0].start * sec_per_frame
            words[i].end = t0 + sp[-1].end * sec_per_frame

    # CTC marks short spikes, not full extents: close small gaps between words,
    # and extend the edges of the utterance to where the sound actually is.
    inten = snd.to_intensity(minimum_pitch=100, time_step=0.005)
    t, db = inten.xs(), inten.values[0]
    loud = t[db > db.max() - 25]
    for a, b in zip(words, words[1:]):
        if b.start - a.end < 0.25:  # longer gaps are real pauses
            a.end = b.start
        else:
            sel = (t > a.end) & (t < b.start) & (db > db.max() - 25)
            a.end = float(t[sel].max()) if sel.any() else a.end
    if len(loud):
        words[0].start = max(0.0, min(words[0].start, float(loud.min())))
        words[-1].end = max(words[-1].end, min(float(loud.max()), words[-1].end + 0.6))

    # The aligner sometimes stretches a word across a pause (and onto the next
    # word's onset). Cut words at internal silences and give the sound on the
    # far side of the silence to the neighbouring word.
    silences = find_silences(inten, 0.15)
    for k, w in enumerate(words):
        inside = [(a, b) for a, b in silences if a > w.start + 0.03 and b < w.end - 0.01]
        if not inside:
            continue
        a, b = max(inside, key=lambda s: s[1] - s[0])
        if (w.end - b) <= (a - w.start):  # silence in the tail: trim the end
            w.end = a
            if k + 1 < len(words) and words[k + 1].start > b:
                words[k + 1].start = b
        else:  # silence at the head: trim the start
            w.start = b
            if k > 0 and words[k - 1].end > a:
                words[k - 1].end = a


def _align_chunks(words: list[Word], duration: float) -> list[tuple[float, float, list[int]]]:
    """[(start, end, word indices)]: one piece for short audio, else pieces of at most about
    ALIGN_CHUNK s, each cut in the middle of the widest gap between words in its second half."""
    if duration <= ALIGN_WHOLE_UP_TO or len(words) < 2:
        return [(0.0, duration, list(range(len(words))))]
    groups, cur = [], [0]
    for i in range(1, len(words)):
        if words[i].end - words[cur[0]].start > ALIGN_CHUNK and len(cur) > 1:
            half = cur[len(cur) // 2:]          # cut in the second half, at the widest gap
            k = max(half[:-1] or half, key=lambda j: words[j + 1].start - words[j].end)
            groups.append(cur[:cur.index(k) + 1])
            cur = cur[cur.index(k) + 1:]
        cur.append(i)
    groups.append(cur)
    out, prev_cut = [], 0.0
    for g, nxt in zip(groups, groups[1:] + [None]):
        cut = duration if nxt is None else (words[g[-1]].end + words[nxt[0]].start) / 2
        out.append((prev_cut, cut, g))
        prev_cut = cut
    return out


def find_silences(intensity, min_dur: float = 0.13) -> list[tuple[float, float]]:
    """Stretches quieter than the speech level (relative threshold), at least min_dur long."""
    t, db = intensity.xs(), intensity.values[0]
    thr = max(np.percentile(db, 5) + 6, np.percentile(db, 90) - 25)
    out, start = [], None
    for k, quiet in enumerate(db < thr):
        if quiet and start is None:
            start = float(t[k])
        elif not quiet and start is not None:
            if t[k] - start >= min_dur:
                out.append((start, float(t[k])))
            start = None
    if start is not None and t[-1] - start >= min_dur:
        out.append((start, float(t[-1])))
    return out


def find_nuclei(intensity: parselmouth.Intensity, pitch: parselmouth.Pitch,
                t0: float, t1: float) -> list[float]:
    """Voiced intensity peaks in [t0, t1] separated by dips >= MIN_DIP_DB."""
    t = intensity.xs()
    db = intensity.values[0]
    sel = (t >= t0) & (t <= t1)
    t, db = t[sel], db[sel]
    if len(db) < 3:
        return []
    floor = np.median(db)  # ignore peaks quieter than this word's median intensity
    peaks = [i for i in range(1, len(db) - 1)
             if db[i] >= db[i - 1] and db[i] > db[i + 1] and db[i] > floor]

    nuclei: list[int] = []
    for i in peaks:
        f0 = pitch.get_value_at_time(t[i])
        if not np.isfinite(f0) or f0 <= 0:
            continue  # unvoiced: not a vowel nucleus
        if nuclei:
            prev = nuclei[-1]
            dip = db[prev:i + 1].min()
            if min(db[prev], db[i]) - dip < MIN_DIP_DB:
                if db[i] > db[prev]:
                    nuclei[-1] = i  # same syllable, keep the louder peak
                continue
        nuclei.append(i)
    return [float(t[i]) for i in nuclei]


def syllables_for_word(word: Word, intensity, pitch) -> list[Syllable]:
    peaks = find_nuclei(intensity, pitch, word.start, word.end)
    if not peaks:  # always give a word at least one syllable
        t = intensity.xs()
        sel = (t >= word.start) & (t <= word.end)
        if not sel.any():
            return [Syllable(word.start, word.end, (word.start + word.end) / 2)]
        peaks = [float(t[sel][np.argmax(intensity.values[0][sel])])]

    # boundaries = intensity minima between neighbouring nuclei
    bounds = [word.start]
    t, db = intensity.xs(), intensity.values[0]
    for a, b in zip(peaks, peaks[1:]):
        sel = (t > a) & (t < b)
        bounds.append(float(t[sel][np.argmin(db[sel])]) if sel.any() else (a + b) / 2)
    bounds.append(word.end)
    return [Syllable(bounds[k], bounds[k + 1], p) for k, p in enumerate(peaks)]


def measure(syl: Syllable, intensity, pitch, f0_ref: float) -> None:
    f0 = pitch.selected_array["frequency"]
    tp = pitch.xs()
    sel = (tp >= syl.start) & (tp <= syl.end) & (f0 > 0)
    if sel.any():
        syl.f0_st = 12 * np.log2(f0[sel].max() / f0_ref)
    ti, db = intensity.xs(), intensity.values[0]
    sel = (ti >= syl.start) & (ti <= syl.end)
    if sel.any():
        syl.intensity = float(db[sel].mean())


def zscore(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, float)
    mu, sd = np.nanmean(x), np.nanstd(x)
    z = (x - mu) / sd if sd > 0 else np.zeros_like(x)
    return np.nan_to_num(z, nan=0.0)  # missing F0 counts as average


def score(syls: list[Syllable]) -> None:
    zf = zscore([s.f0_st for s in syls])
    zi = zscore([s.intensity for s in syls])
    zd = zscore([s.duration for s in syls])
    for s, a, b, c in zip(syls, zf, zi, zd):
        s.prominence = WEIGHTS["f0"] * a + WEIGHTS["intensity"] * b + WEIGHTS["duration"] * c


def load_sound(path: Path) -> parselmouth.Sound:
    """Read an audio file as 16 kHz mono. WAV is read directly; anything else (mp3, m4a, flac, ogg, ...)
    is decoded by ffmpeg at its native rate. Both then go through to_mono16k, so the file format
    doesn't change the result (beyond what lossy compression itself changes)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"audio file not found: {path}")
    if path.suffix.lower() in (".wav", ".wave"):
        try:
            return to_mono16k(parselmouth.Sound(str(path)))
        except parselmouth.PraatError as e:
            raise ValueError(f"couldn't read {path.name} as a WAV file: {str(e).strip().splitlines()[0]}") from None
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(f"reading {path.suffix or 'this'} files needs ffmpeg (https://ffmpeg.org), which wasn't "
                           "found on the PATH. Install it, or convert the audio to WAV.")
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp) / "audio.wav"
        # decode at the native rate and channel count; to_mono16k then does exactly what it does for WAV
        r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(path), "-c:a", "pcm_f32le", str(wav)],
                           capture_output=True, text=True)
        if r.returncode != 0 or not wav.exists():
            msg = (r.stderr.strip().splitlines() or ["ffmpeg failed"])[-1]
            raise ValueError(f"couldn't decode {path.name} as audio: {msg}")
        return to_mono16k(parselmouth.Sound(str(wav)))


def analyze(snd: parselmouth.Sound, model: str = "base.en", lang: str | None = "en",
            progress=_noop, meta: dict | None = None, f0_ref: float | None = None,
            cpu_threads: int | None = None):
    """Run the full pipeline. Returns (words, pitch, intensity, f0_ref).
    If given, meta receives {"language": <code>} (useful when lang is None = auto).
    f0_ref: the speaker's median F0 in Hz, if it was measured on more speech than `snd`
    (e.g. the whole recording when `snd` is a window); by default the median of `snd`.

    progress(step, frac=None, detail=None) is called as work proceeds; step is one of
    load_asr, transcribe, load_aligner, align, acoustics, syllables.
    """
    snd = to_mono16k(snd)  # the same path for every input
    progress("acoustics", detail="pitch and loudness")
    pitch = snd.to_pitch_ac(time_step=0.01, pitch_floor=60, pitch_ceiling=500)
    intensity = snd.to_intensity(minimum_pitch=100, time_step=0.005)
    intensity.values = np.maximum(intensity.values, intensity.values.max() - 50)  # silence -> floor
    f0 = pitch.selected_array["frequency"]
    if not (f0 > 0).any():
        raise ValueError("No voiced speech found.")
    if f0_ref is None:
        f0_ref = float(np.median(f0[f0 > 0]))

    words = recognize_words(snd, model, lang, progress, meta, cpu_threads)
    if not words:
        raise ValueError("No words recognised: the audio doesn't seem to contain clear speech "
                         "(tones, noise and music are ignored).")
    align(snd, words, progress)
    for k, w in enumerate(words):
        w.syllables = syllables_for_word(w, intensity, pitch)
        for s in w.syllables:
            measure(s, intensity, pitch, f0_ref)
        progress("syllables", (k + 1) / len(words), detail=f"word {k + 1} of {len(words)}")
    score([s for w in words for s in w.syllables])
    return words, pitch, intensity, f0_ref
