"""Tests on real, public-domain speech (LibriVox; see tests/data/CREDITS.md).

Expected transcripts are regression values: they were verified by running the code and listening,
and they pin today's behaviour so changes are noticed. They are not claims of accuracy.
Most tests load the full models (~1.35 GB download on first use)."""

import json
import shutil
import subprocess
import warnings
from pathlib import Path

import numpy as np
import parselmouth
import pytest

from helgat import speech2gat2
from helgat.speech2gat2 import engine

DATA = Path(__file__).parent / "data"
SPEECH = DATA / "bet_execution.wav"    # several phrases and pauses, one reader
RISE = DATA / "execution_rise.wav"     # "Execution kills instantly" with an 8-semitone final rise imposed
FALL = DATA / "execution_fall.wav"     # the same with an 8-semitone final fall
STRESS = DATA / "degrees_boost.wav"    # "Life imprisonment kills by degrees" with "degrees" boosted


@pytest.fixture(scope="module")
def speech():
    return speech2gat2.transcribe(SPEECH)


# ---------------------------------------------------------------- transcripts
def test_lines_and_pauses(speech):
    assert [line.text for line in speech.lines] == [
        "execution KILLS instantly?", "(-)", "LIFE imprisonment kills by degrees.", "(--)",
        "who is the more huMANE executioner.", "(-)", "one who kills you in a few SEConds?", "(-)",
        "or one who DRAWS the life out of you incessantly.", "(-)", "for YEARS."]
    assert [line.is_pause for line in speech.lines] == [False, True] * 5 + [False]
    assert str(speech).startswith("001   S:")
    assert [line.number for line in speech.lines] == list(range(1, 12))


def test_final_rise_and_fall():
    rise, fall = speech2gat2.transcribe(RISE), speech2gat2.transcribe(FALL)
    assert [line.text for line in rise.lines] == ["execution kills INstantly?"]
    assert [line.text for line in fall.lines] == ["execution KILLS instantly."]
    assert "rose" in rise.lines[0].symbols[-1].reason and "fell" in fall.lines[0].symbols[-1].reason


def test_boosted_word_gets_the_accent():
    t = speech2gat2.transcribe(STRESS)
    accents = [s.text for line in t.lines for s in line.symbols if s.kind == "accent"]
    assert accents == ["deGREES"]


def test_window_times_are_in_source_seconds(speech):
    t = speech2gat2.transcribe(SPEECH, start=2.0, end=4.0)
    assert [line.text for line in t.lines] == ["LIFE imprisonment kills by degrees."]
    assert t.start == 2.0 and t.end == 4.0
    assert all(2.0 <= w.start <= w.end <= 4.0 for w in t.words)
    assert t.speaker_f0_hz == speech.speaker_f0_hz   # pitch reference from the whole recording


def test_repeated_runs_are_identical():
    assert speech2gat2.transcribe(SPEECH, start=0.5, end=7.3).text == \
        speech2gat2.transcribe(SPEECH, start=0.5, end=7.3).text


def test_asr_confidence(speech):
    assert 0.8 < speech.asr_confidence <= 1.0


# ---------------------------------------------------------------- inputs
def test_numpy_int_float_and_sound_inputs_match_file():
    expected = [line.text for line in speech2gat2.transcribe(RISE).lines]
    snd = parselmouth.Sound(str(RISE))
    x, sr = snd.values[0], int(snd.sampling_frequency)
    for audio in (x, x.astype(np.float32), (x * 32767).astype(np.int16)):
        assert [line.text for line in speech2gat2.transcribe(audio, sample_rate=sr).lines] == expected
    assert [line.text for line in speech2gat2.transcribe(snd).lines] == expected


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_lossless_formats_give_the_same_result(tmp_path):
    flac = tmp_path / "rise.flac"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(RISE), str(flac)], check=True)
    assert speech2gat2.transcribe(flac).text == speech2gat2.transcribe(RISE).text


def test_non_speech_raises():
    sr = 16000
    tone = 0.3 * np.sin(2 * np.pi * 220 * np.arange(sr) / sr)
    with pytest.raises(ValueError):
        speech2gat2.transcribe(tone, sample_rate=sr)


def test_json_round_trip():
    t = speech2gat2.transcribe(RISE)
    d = json.loads(t.to_json())
    last = d["lines"][0]["symbols"][-1]
    assert last["kind"] == "final" and last["text"] == "?" and last["reason"]
    assert d["thresholds"] == speech2gat2.THRESHOLDS
    assert d["weights"] == speech2gat2.WEIGHTS


def test_saved_transcript_loads_back(speech, tmp_path):
    path = tmp_path / "t.json"
    speech.to_json(path)
    for source in (path, str(path), speech.to_json()):
        loaded = speech2gat2.Transcript.from_json(source)
        assert loaded.to_json() == speech.to_json()
        assert loaded.text == speech.text and isinstance(loaded.lines[0], speech2gat2.Line)
        assert loaded._repr_html_() == speech._repr_html_()


def test_html_rendering(speech):
    html = speech._repr_html_()
    assert "KILLS" in html and "title=" in html and "dotted" in html


@pytest.mark.parametrize("start,end", [(1.0, 0.5), (-1.0, None), (5.0, 5.0)])
def test_bad_windows(start, end):
    with pytest.raises(ValueError):
        speech2gat2.transcribe(RISE, start=start, end=end)


def test_numpy_needs_sample_rate():
    with pytest.raises(ValueError):
        speech2gat2.transcribe(np.zeros(16000))


def test_missing_file():
    with pytest.raises(FileNotFoundError):
        speech2gat2.transcribe(DATA / "does_not_exist.wav")


def test_undecodable_file(tmp_path):
    bad = tmp_path / "not_audio.mp3"
    bad.write_text("this is not audio")
    with pytest.raises((ValueError, RuntimeError)):
        speech2gat2.transcribe(bad)


def test_cli_error_exit_code(capsys):
    from helgat.speech2gat2 import cli

    with pytest.raises(SystemExit) as e:
        cli.main([str(DATA / "does_not_exist.wav")])
    assert e.value.code == 2 and "error" in capsys.readouterr().err


def test_cpu_threads_setting():
    assert [line.text for line in speech2gat2.transcribe(RISE, cpu_threads=2).lines] == ["execution kills INstantly?"]


def test_pitch_jumps_only_on_the_accented_word(speech):
    for line in speech.lines:
        for k, s in enumerate(line.symbols):
            if s.kind == "jump":
                assert line.symbols[k + 1].kind == "accent"


def test_low_confidence_warns(monkeypatch):
    monkeypatch.setattr(engine, "LOW_CONFIDENCE", 1.01)  # every real result is below this
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        speech2gat2.transcribe(RISE)
    assert any("unsure" in str(x.message) for x in w)


# ---------------------------------------------------------------- units (no models)
@pytest.mark.parametrize("word,expected", [
    ("scientist", "SCIentist"), ("inspiring", "inSPIRing"), ("tonight", "toNIGHT"),
    ("okay", "oKAY"), ("minority", "miNORity"), ("didn't", "DIDn't"), ("your", "YOUR"),
])
def test_caps_follow_dictionary_stress(word, expected):
    from helgat.speech2gat2 import rules

    assert rules.spell_accent(word, 2, 0, 0.3) == (expected, True)


def test_unknown_word_falls_back_to_acoustic_syllable():
    from helgat.speech2gat2 import rules

    assert rules.lexical_stress("zzgrmpf") is None
    assert rules.spell_accent("zzgrmpf", 1, 0, 0.5)[0] == "ZZGRMPF"


@pytest.mark.parametrize("change", [-8.0, -4.0, 4.0, 8.0])
def test_final_movement_measures_the_whole_change(change):
    from helgat.speech2gat2 import rules

    d, end = rules.final_movement(np.linspace(0.0, change, 40))
    assert abs(d - change) < 0.15 * abs(change) and abs(end - change) < 0.5


def test_final_movement_after_a_peak_is_a_fall():
    from helgat.speech2gat2 import rules

    d, _ = rules.final_movement(np.concatenate([np.linspace(0, 6, 15), np.linspace(6, 0.5, 25)]))
    assert d < -4


def test_long_audio_is_aligned_in_pieces():
    words = [engine.Word(f"w{i}", 0.5 * i, 0.5 * i + 0.4) for i in range(300)]   # 150 s of speech
    chunks = engine._align_chunks(words, 150.0)
    assert len(chunks) > 1
    assert all(b - a <= engine.ALIGN_CHUNK + 1.0 for a, b, _ in chunks)
    assert sorted(i for _, _, idx in chunks for i in idx) == list(range(300))       # every word once
    assert chunks[0][0] == 0.0 and chunks[-1][1] == 150.0
    assert engine._align_chunks(words[:20], 10.0) == [(0.0, 10.0, list(range(20)))]  # short: one piece


def test_use_punctuation_option():
    """Prosody-only by default; punctuation is an opt-in boundary cue, recorded in the thresholds."""
    from helgat.speech2gat2 import rules

    clip = DATA / "letter.wav"
    plain = speech2gat2.transcribe(clip)
    punct = speech2gat2.transcribe(clip, use_punctuation=True)
    assert plain.thresholds["w_punct"] == 0
    assert punct.thresholds["w_punct"] == rules.PUNCTUATION["w_punct"] > 0
    assert [w.text for w in plain.words] == [w.text for w in punct.words]
