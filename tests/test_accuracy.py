"""Tests for the final-pitch classifier and the accent scoring (0.4.0)."""

import numpy as np
import pytest

from helgat.speech2gat2 import contour, rules


def test_model_shapes():
    assert len(contour.MEAN) == len(contour.SCALE) == len(contour.FEATURES)
    assert len(contour.WEIGHTS) == len(contour.FEATURES) + 1
    assert all(len(row) == len(contour.CLASSES) for row in contour.WEIGHTS)


def test_classify_returns_a_class_and_probability():
    f = {k: 0.0 for k in contour.FEATURES}
    cls, p = contour.classify(f)
    assert cls in contour.CLASSES and 1 / 3 <= p <= 1


class _Track:
    """Minimal stand-in for rules.Track: a pitch contour in semitones over 1 s."""

    def __init__(self, st):
        self.t = np.linspace(0, 1, len(st))
        self.st = np.asarray(st, float)

    def height(self, v):
        return float(np.clip((v + 6) / 12, 0, 1))


class _Intensity:
    def xs(self):
        return np.linspace(0, 1, 200)

    @property
    def values(self):
        return np.full((1, 200), 70.0)


@pytest.mark.parametrize("d,h,expected", [(6.0, 0.9, "?"), (-6.0, 0.05, ".")])
def test_clear_cases_are_decided_by_pitch(d, h, expected):
    track = _Track(np.linspace(0, d, 100))
    sym, how, p = rules.final_symbol(d, h, track, _Intensity(), [], 0.0, 1.0)
    assert sym == expected and p == 1.0


@pytest.mark.parametrize("d", [-4.0, -0.5, 2.0])
def test_symbol_follows_the_measured_direction(d):
    track = _Track(np.linspace(0, d, 100))
    sym, _, _ = rules.final_symbol(d, 0.5, track, _Intensity(), [], 0.0, 1.0)
    if d <= -rules.THRESHOLDS["level"]:
        assert sym == ";"                      # a fall that doesn't reach the bottom
    elif d >= rules.THRESHOLDS["level"]:
        assert sym in (",", "?")
    else:
        assert sym in ("-", "?")


def test_declination_correction_off_by_default_and_reorders_when_on():
    from types import SimpleNamespace as S

    syls = [(0, 0, S(peak=0.1, f0_st=4.0, prominence=1.0)), (1, 0, S(peak=0.5, f0_st=2.0, prominence=0.9)),
            (2, 0, S(peak=0.9, f0_st=0.0, prominence=0.2))]
    assert rules.THRESHOLDS["declination"] == 0.0
    off = rules.accent_scores(syls, 2.0)
    assert off[id(syls[0][2])] > off[id(syls[1][2])]          # plain prominence order
    rules.THRESHOLDS["declination"] = 1.0
    try:
        on = rules.accent_scores(syls, 2.0)
    finally:
        rules.THRESHOLDS["declination"] = 0.0
    assert on[id(syls[0][2])] < off[id(syls[0][2])]            # early syllable loses its declination bonus
