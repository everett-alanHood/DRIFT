"""
Tests for drift.detect.vowels (nucleus detection + reference labels).

Synthetic "syllables": vowels built from the MAE reference table itself,
separated by short gaps, so we know exactly how many nuclei there are,
where they are, and which reference vowel each should match.
"""

import numpy as np
import pytest

from drift.detect.formants import extract_formants
from drift.detect.vowels import (
    MAE_REFERENCE, VowelNucleus, find_nuclei, hz_to_bark, nearest_reference,
)
from test_formants import SR, synth_vowel


def syllables(vowels, vowel_s=0.20, gap_s=0.12):
    """Concatenate reference vowels with silent gaps. Returns (audio, vowel center times)."""
    parts, centers, t = [np.zeros(int(gap_s * SR))], [], gap_s
    for i, v in enumerate(vowels):
        f1, f2 = MAE_REFERENCE[v]
        parts.append(synth_vowel((f1, f2, 2800), dur=vowel_s, seed=i))
        centers.append(t + vowel_s / 2)
        parts.append(np.zeros(int(gap_s * SR)))
        t += vowel_s + gap_s
    return np.concatenate(parts), np.array(centers)


def test_nearest_reference_on_exact_values():
    for v, (f1, f2) in MAE_REFERENCE.items():
        label, dist = nearest_reference(f1, f2)
        assert label == v and dist == pytest.approx(0.0)


def test_bark_is_monotonic_and_compressive():
    b = hz_to_bark([200, 1000, 2000, 4000])
    assert np.all(np.diff(b) > 0)
    # Same 100 Hz step counts for more at low frequencies (F1) than high (F2)
    assert hz_to_bark(400) - hz_to_bark(300) > hz_to_bark(2100) - hz_to_bark(2000)


def test_finds_one_nucleus_per_syllable():
    vowels = ["i", "ɑ", "u", "æ"]
    y, centers = syllables(vowels)
    nuclei = find_nuclei(extract_formants(y, SR))
    assert len(nuclei) == len(vowels)
    # Each nucleus sits inside its vowel (within 80 ms of the center)
    for nuc, c in zip(nuclei, centers):
        assert abs(nuc.time_s - c) < 0.08
    assert [n.index for n in nuclei] == [1, 2, 3, 4]


def test_corner_vowels_get_the_right_reference_label():
    vowels = ["i", "ɑ", "u", "æ"]
    y, _ = syllables(vowels)
    labels = [n.ref_vowel for n in find_nuclei(extract_formants(y, SR))]
    assert labels == vowels


def test_silence_and_noise_give_no_nuclei():
    assert find_nuclei(extract_formants(np.zeros(SR), SR)) == []
    noise = 0.1 * np.random.default_rng(0).standard_normal(SR)
    assert len(find_nuclei(extract_formants(noise, SR))) <= 1


def test_short_voicing_dropout_does_not_split_a_vowel():
    """Real CORAAL bug: a one-frame voicing dropout inside "know" produced a
    second nucleus. Knock out single frames mid-vowel and expect one nucleus."""
    y, _ = syllables(["o"], vowel_s=0.30)
    track = extract_formants(y, SR)
    voiced = np.flatnonzero(track.voiced)
    mid = voiced[len(voiced) // 2]
    for k in (mid - 6, mid + 4):          # two isolated dropouts
        track.voiced[k] = False
        track.formants[k] = np.nan
    assert len(find_nuclei(track)) == 1


def test_neutral_vowel_is_schwa_and_far_vowels_are_uncertain():
    label, dist = nearest_reference(550, 1640)
    assert label == "ə" and dist < 0.1
    y, _ = syllables(["ə"])
    (nuc,) = find_nuclei(extract_formants(y, SR))
    assert nuc.ref_vowel == "ə" and nuc.confident and nuc.label == "ə"
    # A point nowhere near any reference vowel keeps its nearest label, flagged "?"
    far = VowelNucleus(1, 0, 0, 0, 300, 3300, np.nan, 0, *nearest_reference(300, 3300))
    assert not far.confident and far.label.endswith("?")
