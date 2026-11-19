"""
Noise-robustness tests, added after the first real CORAAL run (ATL, 120-125 s)
showed "voiced 99%" and nuclei with impossible formants on a quiet recording.

The synthetic stand-in (tests/noisy.py): four vowels placed in the second half
of a 5 s clip, over low-frequency rumble + 60 Hz hum, like a quiet interview
segment that starts with a pause.
"""

import librosa
import numpy as np
import pytest

from drift.detect.formants import extract_formants, periodicity, FormantConfig
from drift.detect.vowels import F1_RANGE, F2_RANGE, find_nuclei
from noisy import noisy_snippet
from test_formants import SR, synth_vowel

VOWELS = ("ɑ", "i", "u", "æ")


def test_noise_only_pause_is_not_voiced():
    """The first ~2 s is pure noise. Before the fix, ~100% of it was 'voiced'."""
    for seed in range(3):
        y, _ = noisy_snippet(snr_db=10, seed=seed)
        track = extract_formants(y, SR)
        pause = track.times < 2.0
        assert track.voiced[pause].mean() < 0.03


def test_real_vowels_still_pass_the_gate():
    for snr in (5, 10, 20):
        y, spans = noisy_snippet(snr_db=snr, seed=0)
        track = extract_formants(y, SR)
        inside = np.zeros(len(track.times), bool)
        for a, b in spans:
            inside |= (track.times > a + 0.03) & (track.times < b - 0.03)
        assert track.voiced[inside].mean() > 0.9, f"SNR {snr}"


def test_no_false_nuclei_and_no_impossible_values():
    for seed in range(3):
        for snr in (5, 10, 20):
            y, spans = noisy_snippet(snr_db=snr, seed=seed)
            for n in find_nuclei(extract_formants(y, SR)):
                assert any(a - 0.03 <= n.time_s <= b + 0.03 for a, b in spans)
                assert F1_RANGE[0] <= n.f1 <= F1_RANGE[1]
                assert F2_RANGE[0] <= n.f2 <= F2_RANGE[1]
                assert np.isnan(n.f3) or n.f3 > n.f2


def labels_correct(snr, seeds=range(5)):
    correct = 0
    for seed in seeds:
        y, spans = noisy_snippet(vowels=VOWELS, snr_db=snr, seed=seed)
        nuclei = find_nuclei(extract_formants(y, SR))
        for v, (a, b) in zip(VOWELS, spans):
            n = next((n for n in nuclei if a <= n.time_s <= b), None)
            correct += bool(n and n.ref_vowel == v)
    return correct


def test_labels_mostly_correct_at_20db():
    assert labels_correct(20) >= 18          # currently 19/20


def test_open_vowels_hold_up_at_10db():
    """/ɑ/ and /æ/ have strong F1/F2 energy, so they survive moderate noise."""
    correct = {v: 0 for v in ("ɑ", "æ")}
    for seed in range(5):
        y, spans = noisy_snippet(vowels=VOWELS, snr_db=10, seed=seed)
        nuclei = find_nuclei(extract_formants(y, SR))
        for v, (a, b) in zip(VOWELS, spans):
            if v in correct:
                n = next((n for n in nuclei if a <= n.time_s <= b), None)
                correct[v] += bool(n and n.ref_vowel == v)
    assert correct["ɑ"] >= 5 and correct["æ"] >= 3


@pytest.mark.xfail(reason="Known limitation: /u/ has little energy near F2, so in "
                          "10 dB noise its F2 is usually lost and F3 takes its slot. "
                          "Candidate fix: continuity-based formant tracking.",
                   strict=False)
def test_u_at_10db_known_limitation():
    correct = 0
    for seed in range(5):
        y, spans = noisy_snippet(vowels=VOWELS, snr_db=10, seed=seed)
        nuclei = find_nuclei(extract_formants(y, SR))
        a, b = spans[VOWELS.index("u")]
        n = next((n for n in nuclei if a <= n.time_s <= b), None)
        correct += bool(n and n.ref_vowel == "u")
    assert correct >= 4


def test_periodicity_separates_voice_from_rumble():
    cfg = FormantConfig()
    sr, hop = cfg.analysis_sr, 110
    vowel = librosa.resample(synth_vowel((700, 1200, 2500), dur=0.5), orig_sr=SR, target_sr=sr)
    rumble = np.cumsum(np.random.default_rng(0).standard_normal(len(vowel)))
    n = len(vowel) // hop
    pv = periodicity(vowel, sr, hop, n, cfg)[5:-5]
    pr = periodicity(rumble, sr, hop, n, cfg)[5:-5]
    assert np.median(pv) > 0.8
    # Rumble sits just under the voicing threshold (median ~0.41 vs 0.45), so
    # periodicity alone is a weak separator for strong rumble. The energy-floor
    # test and the minimum voiced-run length do the rest; see the noise-only
    # tests above for the end-to-end behavior.
    assert np.median(pr) < cfg.min_periodicity
    assert np.median(pv) - np.median(pr) > 0.3
