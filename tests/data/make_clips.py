"""Rebuild the test clips in this folder from public-domain LibriVox recordings.

    python tests/data/make_clips.py

Needs network access, ffmpeg and helgat installed. Sources and licences: CREDITS.md.

Real speech, cut and converted to 16 kHz mono WAV:
  bet_execution.wav    The Bet (read by William Kuhn), 81.45-94.25 s
  bet_why.wav          The Bet, 203.65-214.35 s
  letter.wav           Long Distance (LibriVox volunteer, file code ehb), 217.35-232.95 s
Praat-manipulated versions of "Execution kills instantly." (The Bet, 81.6-83.45 s), so that
the right answer is known:
  execution_rise.wav   the last 0.45 s of voiced speech rises 8 semitones
  execution_fall.wav   the last 0.45 s of voiced speech falls 8 semitones
  degrees_boost.wav    "Life imprisonment kills by degrees." (The Bet, 83.42-85.7 s) with "degrees" boosted:
                       pitch x1.42 (+6 st), +6 dB, 30 % longer
"""

from __future__ import annotations

import subprocess
import tempfile
import urllib.request
from pathlib import Path

import numpy as np
import parselmouth
from parselmouth.praat import call

HERE = Path(__file__).parent
SOURCES = {
    "bet": "https://archive.org/download/stories_004_librivox/bet_chekhov_wsc_64kb.mp3",
    "long_distance": "https://archive.org/download/stories_004_librivox/long_distance_ferber_ehb_64kb.mp3",
}
CUTS = {  # name: (source, start s, end s)
    "bet_execution": ("bet", 81.45, 94.25),
    "bet_why": ("bet", 203.65, 214.35),
    "letter": ("long_distance", 217.35, 232.95),
    "_execution": ("bet", 81.6, 83.45),
    "_degrees": ("bet", 83.42, 85.7),
}


def cut(src_mp3: Path, a: float, b: float) -> parselmouth.Sound:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "cut.wav"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{a}", "-to", f"{b}", "-i", str(src_mp3),
                        "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(out)], check=True)
        return parselmouth.Sound(str(out))


def save(snd: parselmouth.Sound, name: str) -> None:
    peak = float(np.abs(snd.values).max())
    if peak > 0.99:  # avoid clipping after manipulation
        snd = parselmouth.Sound(snd.values * (0.95 / peak), sampling_frequency=snd.sampling_frequency)
    snd.save(str(HERE / f"{name}.wav"), "WAV")
    print("wrote", name + ".wav", f"{snd.duration:.1f} s")


def voiced_span(snd: parselmouth.Sound) -> tuple[float, float]:
    p = snd.to_pitch_ac(time_step=0.01, pitch_floor=60, pitch_ceiling=500)
    t = p.xs()[p.selected_array["frequency"] > 0]
    return float(t.min()), float(t.max())


def final_contour(snd: parselmouth.Sound, semitones: float, last: float = 0.45) -> parselmouth.Sound:
    """Keep the original pitch, then over the last `last` s of voicing glide `semitones` up or down."""
    p = snd.to_pitch_ac(time_step=0.01, pitch_floor=60, pitch_ceiling=500)
    t, f = p.xs(), p.selected_array["frequency"]
    v0, v1 = voiced_span(snd)
    t_start = v1 - last
    manip = call(snd, "To Manipulation", 0.01, 60, 500)
    tier = call("Create PitchTier", "new", snd.xmin, snd.xmax)
    for ti, fi in zip(t, f):
        if fi > 0 and ti < t_start:
            call(tier, "Add point", float(ti), float(fi))
    before = f[(t <= t_start) & (f > 0)]
    f_start = float(np.median(before[-5:])) if len(before) else float(np.median(f[f > 0]))
    for k in np.linspace(0, 1, 10):
        call(tier, "Add point", t_start + k * last, f_start * 2 ** (semitones * k / 12))
    call([tier, manip], "Replace pitch tier")
    return call(manip, "Get resynthesis (overlap-add)")


def boost(snd: parselmouth.Sound, t0: float, t1: float, pitch=1.42, gain=2.0, stretch=1.3) -> parselmouth.Sound:
    manip = call(snd, "To Manipulation", 0.01, 60, 500)
    pt = call(manip, "Extract pitch tier")
    call(pt, "Multiply frequencies", t0, t1, pitch)
    call([pt, manip], "Replace pitch tier")
    dt = call(manip, "Extract duration tier")
    for t, v in ((t0 - 0.001, 1), (t0, stretch), (t1, stretch), (t1 + 0.001, 1)):
        call(dt, "Add point", t, v)
    call([manip, dt], "Replace duration tier")
    out = call(manip, "Get resynthesis (overlap-add)")
    t1s = t0 + (t1 - t0) * stretch
    x, tt = out.values[0].copy(), out.xs()
    env = np.interp(tt, [t0 - 0.03, t0, t1s, t1s + 0.03], [1, gain, gain, 1], left=1, right=1)
    return parselmouth.Sound((x * env)[None], sampling_frequency=out.sampling_frequency)


def main() -> None:
    from helgat import speech2gat2

    with tempfile.TemporaryDirectory() as tmp:
        mp3 = {}
        for key, url in SOURCES.items():
            mp3[key] = Path(tmp) / f"{key}.mp3"
            urllib.request.urlretrieve(url, mp3[key])
        clips = {name: cut(mp3[src], a, b) for name, (src, a, b) in CUTS.items()}
    for name in ("bet_execution", "bet_why", "letter"):
        save(clips[name], name)
    save(final_contour(clips["_execution"], +8), "execution_rise")
    save(final_contour(clips["_execution"], -8), "execution_fall")
    # boost the last word, found with helgat's own word timing
    deg = clips["_degrees"]
    w = speech2gat2.transcribe(deg.values[0], sample_rate=int(deg.sampling_frequency)).words[-1]
    save(boost(deg, w.start, w.end), "degrees_boost")


if __name__ == "__main__":
    main()
