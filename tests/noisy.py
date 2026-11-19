"""Shared helper: quiet syllables in room-like noise (low-frequency rumble +
60 Hz mains hum), roughly like a CORAAL interview segment with pauses."""
import numpy as np
import scipy.signal

from drift.detect.vowels import MAE_REFERENCE
from test_formants import SR, synth_vowel


def noisy_snippet(vowels=("ɑ", "i", "u", "æ"), snr_db=10.0, dur=5.0, seed=0):
    """Returns (audio, list of (start_s, end_s) for each vowel)."""
    rng = np.random.default_rng(seed)
    n = int(dur * SR)
    # Rumble: brown-ish noise (energy piled up below ~1 kHz) like room/HVAC noise
    rumble = np.cumsum(rng.standard_normal(n))
    rumble = scipy.signal.sosfilt(scipy.signal.butter(2, 40, "hp", fs=SR, output="sos"), rumble)
    t = np.arange(n) / SR
    hum = sum(a * np.sin(2 * np.pi * f * t) for f, a in [(60, 1.0), (120, 0.5), (180, 0.3)])
    noise = rumble / np.std(rumble) + 0.3 * hum / np.std(hum)
    noise /= np.std(noise)

    speech = np.zeros(n)
    spans = []
    # Vowels in the second half only; first half is a pause (noise only)
    t0 = dur * 0.45
    for i, v in enumerate(vowels):
        f1, f2 = MAE_REFERENCE[v]
        vd = 0.18
        y = synth_vowel((f1, f2, 2800), f0=110 + 15 * i, dur=vd, seed=i)
        y *= np.hanning(len(y)) ** 0.5
        s = int(t0 * SR)
        speech[s:s + len(y)] += y
        spans.append((t0, t0 + vd))
        t0 += vd + 0.15
    # Scale speech so vowel frames sit snr_db above the noise
    voiced = speech != 0
    speech *= np.sqrt(10 ** (snr_db / 10)) / np.std(speech[voiced])
    return (0.02 * (speech + noise)).astype(np.float64), spans
