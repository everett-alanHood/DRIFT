"""
Stage 1 (Detect) - FR1: Extract F1/F2 formant frequencies via LPC + STFT.

How it works, in short:
    1. Resample the audio so the Nyquist frequency equals the formant ceiling.
       LPC then only "spends" its poles on the 0..ceiling band, where F1-F3 live.
    2. Pre-emphasize to flatten the natural spectral tilt of voiced speech
       (otherwise LPC over-fits the low frequencies and misses F2/F3).
    3. Gate frames so only voiced, vowel-like ones are analyzed. Three tests:
         - periodicity (autocorrelation): vowels repeat with every glottal
           pulse; room noise, rumble, and fricatives don't. This is the main test.
         - energy above the *noise floor* (not just "near the loudest frame",
           which fails on quiet recordings where the noise floor is close to
           the speech level).
         - STFT spectral flatness: rejects white-noise-like frames.
       Everything else gets NaN instead of garbage formants.
    4. Noise compensation: the quietest frames (pauses) give an estimate of the
       background noise spectrum, which is subtracted from each voiced frame's
       power spectrum (spectral subtraction). Without this, room noise shows up
       as extra or smeared resonances and F2 is often lost.
    5. LPC per gated frame, fit to the cleaned spectrum (autocorrelation method):
       an all-pole model of the vocal tract. Each complex root of the polynomial
       is a resonance (frequency + bandwidth); the lowest plausible ones are
       F1, F2, F3.

Design constraints this module respects:
    - NFR2: pure function of an in-memory array. Nothing is written to disk.
    - NFR3: no speaker metadata is taken as input. In particular, the formant
      ceiling is a single configurable value rather than the usual
      "5000 Hz for male / 5500 Hz for female" rule, which would require sex as an
      input. A speaker-adaptive ceiling (e.g., Escudero et al. 2009's
      optimal-ceiling method, chosen from the audio alone) is a planned upgrade.

This module finds formants in *frames*. Picking out which frames belong to
which vowel (via transcripts / forced alignment) happens in vowels.py.
"""

from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np
import scipy.linalg
import scipy.signal


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FormantConfig:
    """Analysis parameters. Defaults follow common phonetics practice (Praat-like)."""

    max_formant_hz: float = 5500.0   # formant ceiling; analysis sr = 2x this
    n_formants: int = 3              # how many formants to report (F1..F3)
    lpc_order: int | None = None     # None -> rule of thumb (see `order`)
    frame_ms: float = 25.0           # analysis window length
    hop_ms: float = 10.0             # step between frames
    preemph_from_hz: float = 50.0    # pre-emphasis corner (Praat default)

    # Resonance plausibility filters
    min_formant_hz: float = 90.0     # below this is usually the glottal source, not a formant
    max_bandwidth_hz: float = 400.0  # broader peaks are rarely true formants

    # Frame gating
    energy_floor_db: float = -35.0   # frames this far below the loudest frame are skipped
    min_snr_db: float = 6.0          # ...and frames must be this far above the noise floor,
    always_pass_db: float = -12.0    # ...except frames this close to the loudest always pass
                                     #    (a clip with no pauses has no real "noise floor")
    noise_percentile: float = 10.0   # noise floor = this percentile of frame energies
    max_flatness: float = 0.3        # high spectral flatness = noise-like (fricatives, silence)
    min_periodicity: float = 0.45    # voicing threshold (Praat's default is also 0.45)
    pitch_floor_hz: float = 70.0     # periodicity is searched between these pitches
    pitch_ceiling_hz: float = 400.0
    periodicity_ms: float = 40.0     # longer window: needs ~3 periods of a low voice
    min_voiced_ms: float = 30.0      # drop voiced runs shorter than this (stray noise frames)

    # Noise compensation (spectral subtraction before LPC)
    noise_subtraction: bool = True
    oversubtraction: float = 2.0     # remove 2x the noise estimate (Berouti et al. 1979 range)
    spectral_floor: float = 0.05     # never remove more than 95% of a bin's power

    @property
    def analysis_sr(self) -> int:
        return int(round(2 * self.max_formant_hz))

    @property
    def order(self) -> int:
        # Classic rule: (sample rate in kHz) + 2. Roughly one resonance per kHz
        # of bandwidth (2 poles each), plus 2 poles to absorb glottal/radiation
        # shape. With the default 5500 Hz ceiling: 11 kHz -> order 13.
        if self.lpc_order is not None:
            return self.lpc_order
        return int(round(self.analysis_sr / 1000)) + 2


# ---------------------------------------------------------------------------
# Output container
# ---------------------------------------------------------------------------

@dataclass
class FormantTrack:
    """Frame-by-frame formant estimates.

    Arrays all have shape (n_frames,) except `formants` / `bandwidths`,
    which are (n_frames, n_formants). Frames that were gated out or had no
    plausible resonances hold NaN.
    """

    times: np.ndarray        # frame centers, seconds
    formants: np.ndarray     # Hz, column k = F(k+1)
    bandwidths: np.ndarray   # Hz
    voiced: np.ndarray       # bool, frame passed the STFT gate
    energy_db: np.ndarray    # frame energy relative to the loudest frame (0 dB = loudest)
    periodicity: np.ndarray  # 0..1, how strongly the frame repeats at a pitch period

    @property
    def f1(self) -> np.ndarray:
        return self.formants[:, 0]

    @property
    def f2(self) -> np.ndarray:
        return self.formants[:, 1]

    def median(self) -> np.ndarray:
        """Median of each formant over voiced frames (NaN-safe). Handy for quick checks."""
        return np.nanmedian(self.formants, axis=0)


# ---------------------------------------------------------------------------
# Core pieces
# ---------------------------------------------------------------------------

def preemphasize(y: np.ndarray, sr: int, from_hz: float) -> np.ndarray:
    """First-order high-pass that boosts ~6 dB/octave above `from_hz`."""
    alpha = np.exp(-2.0 * np.pi * from_hz / sr)
    return scipy.signal.lfilter([1.0, -alpha], [1.0], y)


def stft_gate(
    y: np.ndarray, frame_len: int, hop: int, cfg: FormantConfig
) -> tuple[np.ndarray, np.ndarray]:
    """STFT energy and flatness tests (periodicity is checked separately).

    A frame passes if it is (a) within `energy_floor_db` of the loudest frame,
    (b) at least `min_snr_db` above the noise floor, and (c) "peaky" rather
    than noise-like (low spectral flatness).

    Returns (mask, per-frame energy in dB). The energy is reused by vowels.py
    to find syllable nuclei.
    """
    S = np.abs(librosa.stft(y, n_fft=frame_len, hop_length=hop,
                            win_length=frame_len, center=True)) ** 2
    energy_db = librosa.power_to_db(S.sum(axis=0), ref=np.max)
    flatness = librosa.feature.spectral_flatness(S=S, power=1.0)[0]
    noise_floor = np.percentile(energy_db, cfg.noise_percentile)
    threshold = max(cfg.energy_floor_db, min(noise_floor + cfg.min_snr_db, cfg.always_pass_db))
    mask = (energy_db > threshold) & (flatness < cfg.max_flatness)
    return mask, energy_db


def periodicity(y: np.ndarray, sr: int, hop: int, n_frames: int, cfg: FormantConfig) -> np.ndarray:
    """Per-frame voicing strength in 0..1 via normalized autocorrelation.

    For each frame, the autocorrelation is divided by the window's own
    autocorrelation (Boersma 1993), which undoes the taper of the window. A
    voiced frame then shows a clear *peak* at its pitch period (e.g. 8 ms for
    a 125 Hz voice). Room rumble also correlates at short lags, but it decays
    smoothly with no peak, so only interior local maxima count.

    The signal is high-passed at the pitch floor first so mains hum (50/60 Hz)
    doesn't register as a voice.
    """
    sos = scipy.signal.butter(4, cfg.pitch_floor_hz, "hp", fs=sr, output="sos")
    y = scipy.signal.sosfiltfilt(sos, y)

    L = int(round(cfg.periodicity_ms * sr / 1000))
    win = np.hanning(L)
    nfft = int(2 ** np.ceil(np.log2(2 * L)))
    r_win = np.fft.irfft(np.abs(np.fft.rfft(win, nfft)) ** 2)[:L]
    r_win /= r_win[0]

    lag_lo = int(np.floor(sr / cfg.pitch_ceiling_hz))
    lag_hi = min(int(np.ceil(sr / cfg.pitch_floor_hz)), L // 2)  # keep r_win reliable

    # Frames centered at i*hop, same as the STFT
    y_pad = np.pad(y, L // 2)
    frames = np.lib.stride_tricks.sliding_window_view(y_pad, L)[::hop][:n_frames] * win
    r = np.fft.irfft(np.abs(np.fft.rfft(frames, nfft, axis=1)) ** 2, axis=1)
    energy = np.maximum(r[:, :1], 1e-12)          # lag-0 = frame energy
    lags = slice(lag_lo - 1, lag_hi + 2)          # only the pitch range (+1 each side)
    seg = (r[:, lags] / energy) / r_win[lags]
    seg[r[:, 0] <= 1e-12] = 0.0                   # silent frames: no periodicity

    interior = seg[:, 1:-1]
    is_peak = (interior > seg[:, :-2]) & (interior >= seg[:, 2:])
    strength = np.where(is_peak, interior, 0.0).max(axis=1)
    out = np.zeros(n_frames)
    out[: len(strength)] = np.clip(strength, 0.0, 1.0)
    return out


def drop_short_runs(mask: np.ndarray, min_len: int) -> np.ndarray:
    """Set True-runs shorter than `min_len` frames to False. Real vowels last
    tens of milliseconds; isolated "voiced" frames are usually noise."""
    if min_len <= 1 or not mask.any():
        return mask
    out = mask.copy()
    edges = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    for start, stop in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        if stop - start < min_len:
            out[start:stop] = False
    return out


def lpc_from_power(power: np.ndarray, order: int) -> np.ndarray:
    """LPC coefficients from one frame's power spectrum (autocorrelation method).

    The autocorrelation is the inverse FFT of the power spectrum, so working in
    the spectral domain lets us clean the spectrum first and then fit LPC to it.
    Solves the Yule-Walker equations R c = r for the predictor c.
    """
    r = np.fft.irfft(power)[: order + 1]
    if r[0] <= 0:
        raise ValueError("empty frame")
    r = r / r[0]
    r[0] *= 1.0 + 1e-9                        # tiny ridge keeps the solve stable
    c = scipy.linalg.solve_toeplitz(r[:order], r[1: order + 1])
    return np.concatenate([[1.0], -c])        # A(z) = 1 - sum c_k z^-k


def lpc_resonances(a: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Turn LPC coefficients into resonances: (frequencies, bandwidths), sorted.

    Each complex-conjugate root pair r of the LPC polynomial is one resonance:
        frequency = angle(r) * sr / (2*pi)
        bandwidth = -ln|r| * sr / pi
    Roots near the unit circle (|r| ~ 1) are sharp peaks -> likely formants.
    """
    roots = np.roots(a)
    roots = roots[np.imag(roots) > 0]         # keep one of each conjugate pair
    freqs = np.angle(roots) * sr / (2 * np.pi)
    bws = -np.log(np.abs(roots)) * sr / np.pi
    idx = np.argsort(freqs)
    return freqs[idx], bws[idx]


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_formants(y: np.ndarray, sr: int, cfg: FormantConfig | None = None) -> FormantTrack:
    """Estimate F1..Fn for every frame of a mono speech signal.

    Args:
        y:   mono audio, float, any sample rate.
        sr:  sample rate of `y`.
        cfg: analysis settings (defaults are fine for adult conversational speech).

    Returns:
        FormantTrack with per-frame estimates (NaN where nothing reliable was found).
    """
    cfg = cfg or FormantConfig()
    y = np.asarray(y, dtype=np.float64)
    if y.ndim != 1:
        raise ValueError("extract_formants expects mono audio (1-D array).")

    # 1. Resample to 2x the formant ceiling
    target_sr = cfg.analysis_sr
    if sr != target_sr:
        y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
    sr = target_sr

    frame_len = int(round(cfg.frame_ms * sr / 1000))
    hop = int(round(cfg.hop_ms * sr / 1000))

    # 2. Gating (frame i is centered at i*hop).
    #    Done BEFORE pre-emphasis: pre-emphasis tilts a flat noise spectrum,
    #    which would make noise look "peaky" and slip through the flatness test.
    loud_and_peaky, energy_db = stft_gate(y, frame_len, hop, cfg)
    n_frames = len(loud_and_peaky)
    period = periodicity(y, sr, hop, n_frames, cfg)
    voiced = loud_and_peaky & (period >= cfg.min_periodicity)
    voiced = drop_short_runs(voiced, int(round(cfg.min_voiced_ms / cfg.hop_ms)))

    # 3. Pre-emphasis (only affects what LPC sees)
    y = preemphasize(y, sr, cfg.preemph_from_hz)

    # Power spectrum of every frame (same centering as the gate's STFT)
    n_fft = int(2 ** np.ceil(np.log2(2 * frame_len)))   # zero-pad: no circular wrap in irfft
    P = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop, win_length=frame_len,
                            window="hamming", center=True, pad_mode="constant")) ** 2
    P = P[:, :n_frames]

    # 4. Noise compensation: average spectrum of the quiet, aperiodic frames
    #    (pauses) = noise estimate. If the clip has no real pauses, skip it
    #    rather than subtract speech from speech.
    if cfg.noise_subtraction:
        quiet = energy_db <= np.percentile(energy_db, cfg.noise_percentile)
        noise_frames = quiet & (period < cfg.min_periodicity) & ~voiced
        if noise_frames.sum() >= 5:
            noise = P[:, noise_frames].mean(axis=1, keepdims=True)
            P = np.maximum(P - cfg.oversubtraction * noise, cfg.spectral_floor * P)

    formants = np.full((n_frames, cfg.n_formants), np.nan)
    bandwidths = np.full((n_frames, cfg.n_formants), np.nan)

    # 5. LPC on each voiced frame
    for i in np.flatnonzero(voiced):
        try:
            freqs, bws = lpc_resonances(lpc_from_power(P[:, i], cfg.order), sr)
        except (FloatingPointError, ValueError, np.linalg.LinAlgError):
            continue  # ill-conditioned frame (e.g., near-silent); leave NaN

        keep = (freqs > cfg.min_formant_hz) & (bws < cfg.max_bandwidth_hz)
        freqs, bws = freqs[keep][: cfg.n_formants], bws[keep][: cfg.n_formants]
        formants[i, : len(freqs)] = freqs
        bandwidths[i, : len(bws)] = bws

    times = np.arange(n_frames) * hop / sr
    return FormantTrack(times=times, formants=formants, bandwidths=bandwidths,
                        voiced=voiced, energy_db=energy_db, periodicity=period)
