"""Unit tests for prosodic boundary feature extraction and sequential phrasing (no neural models)."""

import numpy as np
import parselmouth

from helgat.speech2gat2 import contour, engine, phrasing, rules


def _synthetic_speech(sr: int = 16000) -> parselmouth.Sound:
    """Two voiced phrases separated by a 0.40 s pause, with pre-pause lengthening and pitch reset."""
    t = np.arange(int(1.7 * sr)) / sr
    f0 = np.where(t < 0.70, 130.0, 175.0)
    phase = 2 * np.pi * np.cumsum(f0) / sr
    sig = 0.22 * np.sin(phase) + 0.08 * np.sin(2 * phase)
    sig[(t >= 0.68) & (t <= 1.08)] = 0.0
    return parselmouth.Sound(sig, sampling_frequency=sr)


def test_phrasing_weight_shapes():
    d1 = len(phrasing.B_FEATURES)
    h1 = len(phrasing.S1_B1)
    h2 = len(phrasing.S2_B1)
    assert len(phrasing.S1_MEAN) == len(phrasing.S1_SCALE) == len(phrasing.S1_W1) == d1
    assert all(len(row) == h1 for row in phrasing.S1_W1) and len(phrasing.S1_W2) == h1
    assert len(phrasing.S2_MEAN) == len(phrasing.S2_SCALE) == len(phrasing.S2_W1) == 11
    assert all(len(row) == h2 for row in phrasing.S2_W1) and len(phrasing.S2_W2) == h2
    assert 0.35 <= phrasing.DEFAULT_THRESHOLD <= 0.60


def test_phone_info_distinguishes_stops_and_syllables():
    u_short, n_short, stop_short, _ = phrasing.phone_info("cat")
    u_long, n_long, stop_long, _ = phrasing.phone_info("imprisonment")
    assert n_short == 1 and stop_short is True
    assert n_long >= 3 and u_long > 2.5 * u_short
    assert stop_long is True


def test_phrasing_scores_pause_gap_above_fluent_gap():
    snd = _synthetic_speech()
    pitch = snd.to_pitch_ac(time_step=0.01, pitch_floor=60, pitch_ceiling=500)
    inten = snd.to_intensity(minimum_pitch=100, time_step=0.005)
    inten.values = np.maximum(inten.values, inten.values.max() - 50.0)
    f0_ref = 140.0

    words = [
        engine.Word("good", 0.05, 0.26, [engine.Syllable(0.05, 0.26, 0.15, -1.2, 70.0, 0.1)]),
        engine.Word("day", 0.26, 0.67, [engine.Syllable(0.26, 0.67, 0.45, -1.2, 70.0, 0.4)]),
        engine.Word("there", 1.10, 1.38, [engine.Syllable(1.10, 1.38, 1.24, 3.8, 71.0, 0.6)]),
    ]
    track = rules.Track(pitch, f0_ref)
    gaps, durs = phrasing.gap_features(words, track, pitch, inten, f0_ref, gap_silences=[0.0, 0.40])
    probs = phrasing.score_gaps(gaps, durs)
    assert len(probs) == 2
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert probs[1] > probs[0] + 0.35
    assert probs[1] >= phrasing.DEFAULT_THRESHOLD


def test_contour_probabilities_sum_to_one():
    snd = _synthetic_speech()
    pitch = snd.to_pitch_ac(time_step=0.01, pitch_floor=60, pitch_ceiling=500)
    inten = snd.to_intensity(minimum_pitch=100, time_step=0.005)
    track = rules.Track(pitch, 140.0)
    words = [engine.Word("hello", 0.05, 0.65, [engine.Syllable(0.05, 0.65, 0.35, 0.0, 70.0, 0.1)])]
    ff = contour.features(track, inten, words, 0.05, 0.65, rules.final_movement)
    cls, prob = contour.classify(ff)
    assert cls in contour.CLASSES
    assert 0.33 <= prob <= 1.0
