"""Regression tests on bundled synthetic clips (expected outputs verified by running)."""

import json
from pathlib import Path

import numpy as np
import parselmouth
import pytest

from helgat import speech2gat2

DATA = Path(__file__).parent / "data"
DIALOGUE = DATA / "g4_pizza_dialogue.wav"
RISE = DATA / "g5_okay_rise.wav"
STRESS = DATA / "t4_YOUR_boosted.wav"


@pytest.fixture(scope="module")
def dialogue():
    return speech2gat2.transcribe(DIALOGUE)


def test_dialogue_lines(dialogue):
    assert len(dialogue.lines) == 7
    assert dialogue.lines[0].text == "pizza again toNIGHT?"
    assert [line.is_pause for line in dialogue.lines] == [False, True, False, True, False, True, False]
    assert str(dialogue).startswith("001   S:")
    assert [line.number for line in dialogue.lines] == list(range(1, 8))


def test_final_rise():
    assert [line.text for line in speech2gat2.transcribe(RISE).lines] == ["oKAY?"]


def test_contrastive_stress():
    assert [line.text for line in speech2gat2.transcribe(STRESS).lines] == ["i didn't take YOUR car."]


def test_window_times_are_in_source_seconds():
    t = speech2gat2.transcribe(DIALOGUE, start=3.2, end=5.0)
    assert [line.text for line in t.lines] == ["I had pizza yesterday."]
    assert t.start == 3.2 and t.end == 5.0
    assert all(3.2 <= w.start <= w.end <= 5.0 for w in t.words)


def test_numpy_and_sound_inputs_match_file():
    snd = parselmouth.Sound(str(RISE))
    expected = [line.text for line in speech2gat2.transcribe(RISE).lines]
    from_array = speech2gat2.transcribe(snd.values[0], sample_rate=int(snd.sampling_frequency))
    from_sound = speech2gat2.transcribe(snd)
    assert [line.text for line in from_array.lines] == expected
    assert [line.text for line in from_sound.lines] == expected


def test_json_round_trip():
    t = speech2gat2.transcribe(RISE)
    d = json.loads(t.to_json())
    last = d["lines"][0]["symbols"][-1]
    assert last["kind"] == "final" and last["text"] == "?" and last["reason"]
    assert d["thresholds"] == speech2gat2.THRESHOLDS
    assert d["weights"] == speech2gat2.WEIGHTS


def test_html_rendering(dialogue):
    html = dialogue._repr_html_()
    assert "toNIGHT" in html and "title=" in html and "dotted" in html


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


# ---------------------------------------------------------------- 0.2.0
@pytest.mark.parametrize("word,expected", [
    ("scientist", "SCIentist"), ("inspiring", "inSPIRing"), ("tonight", "toNIGHT"),
    ("okay", "oKAY"), ("minority", "miNORity"), ("didn't", "DIDn't"), ("your", "YOUR"),
])
def test_caps_follow_dictionary_stress(word, expected):
    from helgat.speech2gat2 import rules

    # the acoustic guess (syllable 0 of 2) is ignored when the word is in the dictionary
    assert rules.spell_accent(word, 2, 0, 0.3) == (expected, True)


def test_unknown_word_falls_back_to_acoustic_syllable():
    from helgat.speech2gat2 import rules

    assert rules.lexical_stress("zzgrmpf") is None
    text, _ = rules.spell_accent("zzgrmpf", 1, 0, 0.5)
    assert text == "ZZGRMPF"


def test_pitch_jumps_only_on_the_accented_word(dialogue):
    for t in (dialogue, speech2gat2.transcribe(STRESS)):
        for line in t.lines:
            for k, s in enumerate(line.symbols):
                if s.kind == "jump":
                    assert line.symbols[k + 1].kind == "accent"


def test_window_uses_whole_recording_pitch_reference(dialogue):
    t = speech2gat2.transcribe(DIALOGUE, start=3.2, end=5.0)
    assert t.speaker_f0_hz == dialogue.speaker_f0_hz


# ---------------------------------------------------------------- 0.3.0
@pytest.mark.parametrize("change", [-8.0, -4.0, 4.0, 8.0])
def test_final_movement_measures_the_whole_change(change):
    from helgat.speech2gat2 import rules

    seg = np.linspace(0.0, change, 40)                 # a linear rise or fall
    d, end = rules.final_movement(seg)
    assert abs(d - change) < 0.15 * abs(change) and abs(end - change) < 0.5


def test_final_movement_after_a_peak_is_a_fall():
    from helgat.speech2gat2 import rules

    seg = np.concatenate([np.linspace(0, 6, 15), np.linspace(6, 0.5, 25)])   # rise to an accent, then fall
    d, _ = rules.final_movement(seg)
    assert d < -4


def test_cpu_threads_setting():
    t = speech2gat2.transcribe(RISE, cpu_threads=2)
    assert [line.text for line in t.lines] == ["oKAY?"]
