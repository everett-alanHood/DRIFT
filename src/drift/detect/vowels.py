"""
Stage 1 (Detect) - vowel nuclei: find WHERE the vowels are in a formant track.

PROTOTYPE (transcript-free half of the planned hybrid approach). This is enough
to explore real audio and build visualizations; it is not yet validated
against forced alignment.

How nuclei are found (after de Jong & Wempe 2009, "Praat script to detect
syllable nuclei"):
    Every syllable has one vowel at its core, and the vowel is the loudest part
    of the syllable. So we look for peaks in the frame energy curve that
    (a) stand out from the surrounding dips by at least `min_prominence_db`,
    (b) are at least `min_gap_s` apart (syllables can't be closer than that), and
    (c) fall on voiced frames with valid F1/F2.
    The formants of a nucleus are the median over a short window around the peak,
    which is the vowel's most stable, least coarticulated part.

Plausibility checks (added after the first real-CORAAL run, where noisy frames
produced values like F1 = 1950 Hz or F3 < F2):
    - per frame: F1, F2 inside adult vowel ranges and F1 < F2 < F3. Frames that
      fail are ignored, so one bad frame can't drag a nucleus's median.
    - per nucleus: the final F1/F2 must also be inside those ranges.
    Ranges are wide and pooled across all adult voices (no demographics, NFR3).
    They are set for adults; CORAAL's youngest speakers (teens) fit inside them,
    but young children would need wider ranges.

Reference labels:
    Each nucleus also gets the *nearest* vowel from an MAE reference table
    (Hillenbrand et al. 1995). Treat that label as "sounds closest to MAE vowel X",
    never as "this IS vowel X":
      - The reference speakers are MAE (mostly Michigan). For an AAVE speaker, a
        "wrong" nearest label can be the dialect difference itself, which is
        exactly what DRIFT measures, not an error by the speaker.
      - Raw Hz depends on vocal tract size. Without speaker normalization (e.g.
        Lobanov z-scoring, which needs a longer sample than a snippet and no
        demographics), labels for higher or lower voices will drift. Planned.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import scipy.signal

from drift.detect.formants import FormantTrack


# ---------------------------------------------------------------------------
# Reference vowels
# ---------------------------------------------------------------------------

# Hillenbrand, Getty, Clark & Wheeler (1995), JASA 97(5), Table V: mean F1/F2 (Hz)
# for adult men and women. Verify against the paper before citing numbers.
_HILLENBRAND_1995 = {
    #       men (F1, F2)   women (F1, F2)   example word
    "i": ((342, 2322), (437, 2761)),   # heed
    "ɪ": ((427, 2034), (483, 2365)),   # hid
    "e": ((476, 2089), (536, 2530)),   # hayed
    "ɛ": ((580, 1799), (731, 2058)),   # head
    "æ": ((588, 1952), (669, 2349)),   # had
    "ɑ": ((768, 1333), (936, 1551)),   # hod
    "ɔ": ((652, 997),  (781, 1136)),   # hawed
    "o": ((497, 910),  (555, 1035)),   # hoed
    "ʊ": ((469, 1122), (519, 1225)),   # hood
    "u": ((378, 997),  (459, 1105)),   # who'd
    "ʌ": ((623, 1200), (753, 1426)),   # hud
    "ɝ": ((474, 1379), (523, 1588)),   # heard
}

# Pooled across men and women, so no sex/gender input is ever needed (NFR3).
MAE_REFERENCE: dict[str, tuple[float, float]] = {
    v: ((m[0] + w[0]) / 2, (m[1] + w[1]) / 2) for v, (m, w) in _HILLENBRAND_1995.items()
}

# Schwa (the reduced vowel in "the", "sofa", unstressed "-er" in non-rhotic
# speech). Hillenbrand measured only stressed vowels in careful "hVd" words, so
# it has no schwa, and conversational speech is full of them: without this
# entry, every reduced vowel got labeled ɝ (the only central reference).
# Values come from acoustic theory, not a dialect sample: a uniform tube of
# length L resonates at F_n = (2n - 1) * c / 4L (Fant 1960; Stevens 1998).
# L = 16 cm (mid-range for adult vocal tracts) gives 547 / 1641 Hz, which
# also lands on the centroid of the pooled Hillenbrand vowels (~569 / 1636 Hz).
_SPEED_OF_SOUND_CM_S = 35_000.0
_NEUTRAL_TRACT_CM = 16.0
MAE_REFERENCE["ə"] = (
    _SPEED_OF_SOUND_CM_S / (4 * _NEUTRAL_TRACT_CM),        # F1 ~547 Hz
    3 * _SPEED_OF_SOUND_CM_S / (4 * _NEUTRAL_TRACT_CM),    # F2 ~1641 Hz
)

# Reference vowels sit ~1 Bark apart (median nearest-neighbor spacing). A
# nucleus farther than half of that from its nearest reference isn't clearly
# "near" any of them, so its label is marked uncertain.
CONFIDENT_WITHIN_BARK = 0.5

EXAMPLE_WORDS = {
    "i": "heed", "ɪ": "hid", "e": "hayed", "ɛ": "head", "æ": "had", "ɑ": "hod",
    "ɔ": "hawed", "o": "hoed", "ʊ": "hood", "u": "who'd", "ʌ": "hud", "ɝ": "heard",
    "ə": "sofa",
}


def hz_to_bark(f):
    """Traunmüller (1990) Bark scale. Distances in Bark track perceived
    differences better than raw Hz (100 Hz matters far more for F1 than F2)."""
    f = np.asarray(f, dtype=float)
    return 26.81 * f / (1960.0 + f) - 0.53


def nearest_reference(f1: float, f2: float) -> tuple[str, float]:
    """Return (closest MAE reference vowel, distance in Bark)."""
    p = hz_to_bark([f1, f2])
    best, best_d = "", np.inf
    for v, (r1, r2) in MAE_REFERENCE.items():
        d = float(np.linalg.norm(p - hz_to_bark([r1, r2])))
        if d < best_d:
            best, best_d = v, d
    return best, best_d


# ---------------------------------------------------------------------------
# Nucleus detection
# ---------------------------------------------------------------------------

@dataclass
class VowelNucleus:
    index: int            # 1-based, in time order (matches the numbers on plots)
    time_s: float         # energy peak
    start_s: float        # measurement window
    end_s: float
    f1: float
    f2: float
    f3: float
    energy_db: float
    ref_vowel: str        # nearest MAE reference vowel (see module notes!)
    ref_dist_bark: float  # how far from that reference; large = poor match

    @property
    def confident(self) -> bool:
        """True if the nucleus is clearly near its reference vowel."""
        return self.ref_dist_bark <= CONFIDENT_WITHIN_BARK

    @property
    def label(self) -> str:
        """Reference vowel, with "?" appended when the match is uncertain."""
        return self.ref_vowel if self.confident else self.ref_vowel + "?"


# Plausible adult vowel formant ranges (Hz), wide enough for all adult voices.
F1_RANGE = (150.0, 1200.0)
F2_RANGE = (500.0, 3500.0)


def plausible_frames(track: FormantTrack) -> np.ndarray:
    """Frames whose F1/F2 (and F3, if present) look like a real vowel."""
    f1, f2 = track.f1, track.f2
    ok = (track.voiced & np.isfinite(f1) & np.isfinite(f2)
          & (f1 >= F1_RANGE[0]) & (f1 <= F1_RANGE[1])
          & (f2 >= F2_RANGE[0]) & (f2 <= F2_RANGE[1])
          & (f2 > f1))
    if track.formants.shape[1] > 2:
        f3 = track.formants[:, 2]
        ok &= ~(np.isfinite(f3) & (f3 <= f2))
    return ok


def close_gaps(mask: np.ndarray, max_gap: int) -> np.ndarray:
    """Fill False-runs of at most `max_gap` frames that have True on both sides."""
    out = mask.copy()
    edges = np.diff(np.concatenate([[1], mask.astype(int), [1]]))
    for start, stop in zip(np.flatnonzero(edges == -1), np.flatnonzero(edges == 1)):
        if 0 < start and stop < len(mask) and stop - start <= max_gap:
            out[start:stop] = True
    return out


def find_nuclei(
    track: FormantTrack,
    min_prominence_db: float = 2.0,
    min_gap_s: float = 0.10,
    window_s: float = 0.05,
    smooth_frames: int = 3,
    bridge_s: float = 0.04,
) -> list[VowelNucleus]:
    """Locate vowel nuclei in a FormantTrack (see module docstring)."""
    n = len(track.times)
    if n < 3:
        return []
    hop_s = float(np.median(np.diff(track.times)))

    valid = plausible_frames(track)
    if not valid.any():
        return []

    # Smooth energy a little so one jittery frame doesn't create a fake peak
    energy = np.convolve(track.energy_db, np.ones(smooth_frames) / smooth_frames, mode="same")
    # Frames outside vowels get pushed to the floor so peaks can only land on
    # vowels. Gaps shorter than `bridge_s` are bridged first: a one-frame
    # voicing dropout inside a vowel is not a syllable boundary (on real
    # CORAAL audio, unbridged dropouts split "know" into two nuclei).
    in_vowel = close_gaps(valid, max(1, int(round(bridge_s / hop_s))))
    energy = np.where(in_vowel, energy, energy[valid].min() - 10.0)

    peaks, _ = scipy.signal.find_peaks(
        energy,
        prominence=min_prominence_db,
        distance=max(1, int(round(min_gap_s / hop_s))),
    )

    half = max(1, int(round(window_s / 2 / hop_s)))
    nuclei: list[VowelNucleus] = []
    for p in peaks:
        lo, hi = max(0, p - half), min(n, p + half + 1)
        win = slice(lo, hi)
        if valid[win].sum() < 3:          # too few good frames to trust
            continue
        with warnings.catch_warnings():   # an all-NaN F3 column is fine; F3 just stays NaN
            warnings.simplefilter("ignore", RuntimeWarning)
            f = np.nanmedian(np.where(valid[win, None], track.formants[win], np.nan), axis=0)
        if not (F1_RANGE[0] <= f[0] <= F1_RANGE[1] and F2_RANGE[0] <= f[1] <= F2_RANGE[1]):
            continue
        f3 = f[2] if len(f) > 2 else np.nan
        ref, dist = nearest_reference(f[0], f[1])
        nuclei.append(VowelNucleus(
            index=len(nuclei) + 1,
            time_s=float(track.times[p]),
            start_s=float(track.times[lo]),
            end_s=float(track.times[hi - 1]),
            f1=float(f[0]), f2=float(f[1]), f3=float(f3),
            energy_db=float(track.energy_db[p]),
            ref_vowel=ref, ref_dist_bark=dist,
        ))
    return nuclei
