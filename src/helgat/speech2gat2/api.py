"""Public API: transcribe(audio, start=None, end=None) -> Transcript."""

from __future__ import annotations

import html
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import parselmouth

from . import engine, rules

WHISPER_MODEL = "base.en"  # English only
LANGUAGE = "en"


# ---------------------------------------------------------------- result types
@dataclass
class Symbol:
    """One element of a GAT 2 line.

    kind is one of: "word" (plain word), "accent" (word carrying the focus accent,
    with the accented syllable in CAPS), "final" (final pitch movement: ? , - ; .),
    "pause" ((.) (-) (--) (---) or a measured pause like (1.4)) and "jump" (↑ or ↓).
    """

    text: str
    kind: str
    reason: str | None  # the measurement behind the symbol; None for plain words
    uncertain: bool  # True when the decision was close to a threshold
    start: float | None  # seconds in the source audio
    end: float | None


@dataclass
class Line:
    """One line of the transcript: an intonation phrase, or a pause between phrases."""

    number: int
    text: str  # the line's content without number and speaker, e.g. "pizza again toNIGHT?"
    start: float  # seconds in the source audio
    end: float
    is_pause: bool
    symbols: list[Symbol] = field(default_factory=list)


@dataclass
class SyllableInfo:
    """Acoustic measurements of one syllable."""

    start: float
    end: float
    peak: float  # time of the syllable nucleus
    f0_st: float | None  # maximum F0 in semitones relative to the speaker's median
    intensity_db: float | None  # mean intensity
    prominence: float | None  # weighted z-score (see WEIGHTS)


@dataclass
class WordInfo:
    """A recognised word with its timing, prominence and syllables."""

    text: str
    start: float
    end: float
    prominence: float | None  # the word's strongest syllable
    syllables: list[SyllableInfo] = field(default_factory=list)


@dataclass
class Transcript:
    """A draft GAT 2 transcript. All times are seconds in the source audio."""

    text: str  # the full transcript, one numbered line per intonation phrase or pause
    lines: list[Line]
    words: list[WordInfo]
    start: float  # analysed window in the source audio
    end: float
    speaker_f0_hz: float  # the speaker's median F0 over the whole recording
    thresholds: dict[str, float]
    weights: dict[str, float]
    asr_confidence: float | None = None  # mean word probability from speech recognition (0-1)

    def __str__(self) -> str:
        return self.text

    def __repr__(self) -> str:
        return (f"<Transcript: {len(self.lines)} lines, {len(self.words)} words, "
                f"{self.start:.2f}–{self.end:.2f} s>\n{self.text}")

    def to_dict(self) -> dict[str, Any]:
        """Everything as plain Python types (JSON-serialisable)."""
        return asdict(self)

    def to_json(self, path: str | Path | None = None, indent: int = 2) -> str:
        """The result as JSON; also written to `path` if given."""
        s = json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)
        if path is not None:
            Path(path).write_text(s, encoding="utf-8")
        return s

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Transcript:
        """Rebuild a transcript from `to_dict()` output."""
        d = dict(d)
        lines = [Line(**{**ln, "symbols": [Symbol(**s) for s in ln.get("symbols", [])]}) for ln in d.pop("lines")]
        words = [WordInfo(**{**w, "syllables": [SyllableInfo(**y) for y in w.get("syllables", [])]})
                 for w in d.pop("words")]
        return cls(lines=lines, words=words, **d)

    @classmethod
    def from_json(cls, source: str | Path) -> Transcript:
        """Load a transcript saved with `to_json`: a file path or a JSON string.

        A stored transcript stays exactly as it was transcribed, which matters because separate
        sessions can recognise a few words differently (see the README).
        """
        if isinstance(source, str) and source.lstrip().startswith("{"):
            text = source
        else:
            text = Path(source).read_text(encoding="utf-8")
        return cls.from_dict(json.loads(text))

    def explain(self) -> None:
        """Print the transcript, then every symbol with the measurement behind it."""
        print(self.text)
        print()
        for line in self.lines:
            for s in line.symbols:
                if s.reason:
                    flag = "(?) " if s.uncertain else ""
                    print(f"{line.number:03d}  {s.text:<9} {flag}{s.reason}")

    def _repr_html_(self) -> str:
        rows = []
        for line in self.lines:
            parts = []
            for k, s in enumerate(line.symbols):
                style = []
                if s.kind == "accent":
                    style.append("font-weight:700")
                if s.kind in ("final", "jump"):
                    style.append("font-weight:700;color:#3b6ff5")
                if s.kind == "pause":
                    style.append("opacity:.7")
                if s.uncertain:
                    style.append("text-decoration:underline dotted #d97706 2px;text-underline-offset:4px")
                title = ""
                if s.reason:
                    style.append("cursor:help")
                    title = f' title="{html.escape(s.reason, quote=True)}"'
                space = "" if _glued(line.symbols, k) else " "
                parts.append(f'{space}<span style="{";".join(style)}"{title}>{html.escape(s.text)}</span>')
            label = "S:" if line.number == 1 else ""
            rows.append(f'<div style="white-space:pre"><span style="opacity:.55">'
                        f'{line.number:03d}   {label:<4}</span>{"".join(parts)}</div>')
        return ('<div style="font-family:ui-monospace,SFMono-Regular,Consolas,monospace;'
                'font-size:14px;line-height:1.9">' + "".join(rows) + "</div>"
                '<div style="font-size:12px;opacity:.65;margin-top:4px">Hover a symbol to see the '
                "measurement behind it · dotted underline = uncertain, check by ear</div>")


# ---------------------------------------------------------------- transcribe
def transcribe(audio: str | Path | np.ndarray | parselmouth.Sound,
               start: float | None = None,
               end: float | None = None,
               *,
               sample_rate: int | None = None,
               progress: Callable[..., None] | None = None,
               cpu_threads: int | None = None,
               use_punctuation: bool = False) -> Transcript:
    """Draft a basic-level GAT 2 transcript of English speech.

    Parameters
    ----------
    audio
        A path to an audio file (WAV directly; other formats such as MP3, M4A,
        FLAC or OGG need ffmpeg), a NumPy array of samples (then `sample_rate`
        is required; floats are expected in [-1, 1], integer arrays are scaled
        from their type's full range), or a `parselmouth.Sound`. Every input is
        mixed to mono and resampled to 16 kHz the same way.
    start, end
        Optional window in seconds. Only this part of the audio is transcribed;
        all times in the result are still seconds in the source audio. `end`
        beyond the end of the audio is clamped. The speaker's median pitch and
        pitch range are still measured on the whole recording, so "high" and
        "low" mean the same in every window.
    sample_rate
        Sampling rate in Hz, required when `audio` is a NumPy array.
    progress
        Optional callback `progress(step, frac=None, detail=None)`, called as the
        work proceeds (steps: acoustics, load_asr, transcribe, load_aligner,
        align, syllables).
    cpu_threads
        CPU threads for speech recognition. Default: half the logical cores, between 4 and 8.
    use_punctuation
        Also use the speech recogniser's punctuation as a phrase-boundary cue. Off by default:
        punctuation reflects grammar, not only sound, so the default transcript is based on
        prosody alone. With it on, boundaries agree better with human transcribers.

    Returns
    -------
    Transcript

    Raises
    ------
    FileNotFoundError
        The audio file doesn't exist.
    ValueError
        Invalid window, missing `sample_rate`, a file that can't be decoded, no
        voiced speech, or no words recognised (pure tones and noise are
        dropped as non-speech; music can still produce a transcript).
    RuntimeError
        ffmpeg is needed for a non-WAV file but isn't installed.

    Warns
    -----
    UserWarning
        Speech recognition is unsure (mean word probability below 0.6), e.g. for
        non-English or very unclear speech. The draft is then unreliable.
    """
    snd, base = _load(audio, sample_rate)
    total = snd.duration
    t0 = 0.0 if start is None else float(start)
    t1 = total if end is None else min(float(end), total)
    if t0 < 0:
        raise ValueError(f"start must be 0 or more, got {t0}")
    if t0 >= t1:
        raise ValueError(f"start ({t0:g} s) must be before end ({t1:g} s); the audio is {total:.2f} s long")
    f0_whole = speaker_range = None
    if t0 > 0 or t1 < total:
        # judge pitch height against the speaker's range in the WHOLE recording, not just the window
        whole = snd.to_pitch_ac(time_step=0.01, pitch_floor=60, pitch_ceiling=500)
        hz = whole.selected_array["frequency"]
        if (hz > 0).any():
            f0_whole = float(np.median(hz[hz > 0]))
            ref = rules.Track(whole, f0_whole)
            speaker_range = (float(ref.lo), float(ref.hi))
        snd = snd.extract_part(from_time=t0, to_time=t1, preserve_times=False)

    meta: dict = {}
    words, pitch, intensity, f0_ref = engine.analyze(snd, WHISPER_MODEL, LANGUAGE, progress or engine._noop,
                                                     meta=meta, f0_ref=f0_whole, cpu_threads=cpu_threads)
    g = rules.draft(words, pitch, intensity, f0_ref, speaker_range, use_punctuation=use_punctuation)
    t = _build(g, words, f0_ref, base + t0, base + t1)
    c = meta.get("asr_confidence")
    t.asr_confidence = None if c is None else round(float(c), 3)
    return t


def _load(audio, sample_rate: int | None) -> tuple[parselmouth.Sound, float]:
    """Return a mono Sound starting at time 0, plus the offset of its time 0 in the source."""
    if isinstance(audio, (str, Path)):
        path = Path(audio)
        if not path.exists():
            raise FileNotFoundError(f"audio file not found: {path}")
        return engine.load_sound(path), 0.0
    if isinstance(audio, parselmouth.Sound):
        return engine.to_mono16k(audio), float(audio.xmin)
    if isinstance(audio, np.ndarray):
        if sample_rate is None:
            raise ValueError("sample_rate is required when audio is a NumPy array")
        x = np.asarray(audio)
        if np.issubdtype(x.dtype, np.unsignedinteger):    # e.g. uint8 PCM: centred on half the range
            half = (np.iinfo(x.dtype).max + 1) / 2
            x = (x.astype(np.float64) - half) / half
        elif np.issubdtype(x.dtype, np.integer):          # int16 / int32 PCM
            x = x.astype(np.float64) / (np.iinfo(x.dtype).max + 1)
        else:
            x = x.astype(np.float64)
        if x.ndim == 2:  # (samples, channels) or (channels, samples)
            x = x.mean(axis=1) if x.shape[0] > x.shape[1] else x.mean(axis=0)
        elif x.ndim != 1:
            raise ValueError(f"expected a 1-D or 2-D array, got shape {x.shape}")
        return engine.to_mono16k(parselmouth.Sound(x, sampling_frequency=float(sample_rate))), 0.0
    raise TypeError(f"unsupported audio type: {type(audio).__name__}")


def _num(x, nd: int = 3) -> float | None:
    if x is None:
        return None
    x = float(x)
    return round(x, nd) if np.isfinite(x) else None


def _glued(symbols: list[Symbol], k: int) -> bool:
    """Same spacing rule as rules._join: the final symbol and anything after ↑/↓ attach."""
    return k == 0 or symbols[k].kind == "final" or symbols[k - 1].kind == "jump"


def _build(g: dict, words, f0_ref: float, offset: float, end: float) -> Transcript:
    def sh(t):
        return None if t is None else round(float(t) + offset, 3)

    lines = []
    for n, ln in enumerate(g["lines"], start=1):
        syms = [Symbol(t["text"], t["kind"], t["reason"], t["uncertain"], sh(t["t0"]), sh(t["t1"]))
                for t in ln["tokens"]]
        text = "".join(("" if _glued(syms, k) else " ") + s.text for k, s in enumerate(syms))
        lines.append(Line(n, text, sh(ln["t0"]), sh(ln["t1"]), bool(ln["pause"]), syms))

    winfo = [WordInfo(w.text, sh(w.start), sh(w.end), _num(w.prominence),
                      [SyllableInfo(sh(s.start), sh(s.end), sh(s.peak), _num(s.f0_st, 2), _num(s.intensity, 2),
                                    _num(s.prominence)) for s in w.syllables])
             for w in words]
    return Transcript(text=g["text"], lines=lines, words=winfo, start=round(offset, 3), end=round(end, 3),
                      speaker_f0_hz=round(float(f0_ref), 1), thresholds=dict(g["thresholds"]),
                      weights=dict(engine.WEIGHTS))
