"""
Visualization helpers for exploring Stage 1 output on short snippets.

plot_snippet() draws three linked views of the same audio:
    1. Waveform, with each detected vowel nucleus shaded and numbered.
    2. Wideband spectrogram (0-5.5 kHz) with the F1/F2/F3 tracks on top and
       each nucleus labeled with its number and nearest MAE reference vowel.
    3. Vowel chart (F2 vs F1, axes reversed the way phoneticians draw it, so
       it lines up with the vowel quadrilateral: front vowels left, high
       vowels on top), with the MAE reference vowels in gray for comparison.

Numbers and colors match across all three panels.
"""

from __future__ import annotations

import csv
from pathlib import Path

import librosa
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from drift.detect.formants import FormantTrack
from drift.detect.vowels import EXAMPLE_WORDS, MAE_REFERENCE, VowelNucleus


FORMANT_COLORS = ("#d62728", "#1f77b4", "#2ca02c")   # F1 red, F2 blue, F3 green
QUAD_CORNERS = ["i", "æ", "ɑ", "ɔ", "u"]               # outline of the vowel space


def _nucleus_colors(n: int):
    return plt.cm.plasma(np.linspace(0.05, 0.85, max(n, 1)))


def plot_snippet(
    y: np.ndarray,
    sr: int,
    track: FormantTrack,
    nuclei: list[VowelNucleus],
    start_s: float = 0.0,
    title: str = "",
    max_hz: float = 5500.0,
) -> Figure:
    """Draw waveform + spectrogram/formants + vowel chart. Times are shown
    relative to the full recording (snippet times + `start_s`)."""
    fig = plt.figure(figsize=(15, 8.5), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[2.1, 1], height_ratios=[1, 2.6])
    ax_wave = fig.add_subplot(gs[0, 0])
    ax_spec = fig.add_subplot(gs[1, 0], sharex=ax_wave)
    ax_vow = fig.add_subplot(gs[:, 1])
    colors = _nucleus_colors(len(nuclei))
    t_end = start_s + len(y) / sr

    # --- 1. Waveform -------------------------------------------------------
    t = start_s + np.arange(len(y)) / sr
    ax_wave.plot(t, y, color="0.35", lw=0.5)
    peak = float(np.max(np.abs(y))) or 1.0
    for nuc, c in zip(nuclei, colors):
        ax_wave.axvspan(start_s + nuc.start_s, start_s + nuc.end_s, color=c, alpha=0.35, lw=0)
        ax_wave.text(start_s + nuc.time_s, peak * 1.02, str(nuc.index),
                     ha="center", va="bottom", fontsize=8, color=c, weight="bold")
    ax_wave.set_ylim(-peak * 1.1, peak * 1.25)
    ax_wave.set_ylabel("amplitude")
    ax_wave.set_xlim(start_s, t_end)
    ax_wave.tick_params(labelbottom=False)
    ax_wave.set_title("Waveform  (shaded = vowel nucleus measurement window)", fontsize=10, loc="left")

    # --- 2. Wideband spectrogram + formants -------------------------------
    # A short (5 ms) window smears harmonics together so formants show up as
    # dark horizontal bands, which is the standard view for formant analysis.
    win = int(0.005 * sr)
    hop = max(1, int(0.002 * sr))
    S = np.abs(librosa.stft(y, n_fft=512, hop_length=hop, win_length=win))
    S_db = librosa.amplitude_to_db(S, ref=np.max)
    ax_spec.imshow(S_db, origin="lower", aspect="auto", cmap="Greys", vmin=-70, vmax=0,
                   extent=[start_s, t_end, 0, sr / 2], interpolation="antialiased")

    tt = start_s + track.times
    for k in range(min(3, track.formants.shape[1])):
        ax_spec.plot(tt, track.formants[:, k], ".", ms=2.5, color=FORMANT_COLORS[k],
                     label=f"F{k + 1}", alpha=0.85)
    for nuc, c in zip(nuclei, colors):
        x = start_s + nuc.time_s
        ax_spec.axvline(x, color=c, lw=1, alpha=0.6)
        ax_spec.text(x, max_hz * 0.985, f"{nuc.index}\n{nuc.label}", ha="center", va="top",
                     fontsize=9, color="black", weight="bold",
                     bbox=dict(boxstyle="round,pad=0.15", fc=c, alpha=0.75, lw=0))
    ax_spec.set_ylim(0, max_hz)
    ax_spec.set_xlabel("time in recording (s)")
    ax_spec.set_ylabel("frequency (Hz)")
    ax_spec.legend(loc="upper right", bbox_to_anchor=(1.0, 0.86), markerscale=4, fontsize=8)
    ax_spec.set_title("Spectrogram + LPC formant tracks  (label = nearest MAE reference vowel; ? = no close match)",
                      fontsize=10, loc="left")

    # --- 3. Vowel chart ----------------------------------------------------
    ref_f1 = {v: f[0] for v, f in MAE_REFERENCE.items()}
    ref_f2 = {v: f[1] for v, f in MAE_REFERENCE.items()}
    quad = QUAD_CORNERS + QUAD_CORNERS[:1]
    ax_vow.plot([ref_f2[v] for v in quad], [ref_f1[v] for v in quad],
                color="0.8", lw=1.5, zorder=0)
    for v in MAE_REFERENCE:
        ax_vow.text(ref_f2[v], ref_f1[v], v, fontsize=13, color="0.55",
                    ha="center", va="center", zorder=1)

    for nuc, c in zip(nuclei, colors):
        ax_vow.scatter(nuc.f2, nuc.f1, s=110, color=c, edgecolor="black", lw=0.6, zorder=3,
                       linestyle="-" if nuc.confident else "--")
        ax_vow.text(nuc.f2, nuc.f1, str(nuc.index), fontsize=7, ha="center", va="center",
                    color="white" if nuc.index / max(len(nuclei), 1) < 0.5 else "black",
                    weight="bold", zorder=4)

    f2_vals = [n.f2 for n in nuclei] + list(ref_f2.values())
    f1_vals = [n.f1 for n in nuclei] + list(ref_f1.values())
    ax_vow.set_xlim(max(f2_vals) + 200, min(f2_vals) - 200)   # reversed: front vowels on the left
    ax_vow.set_ylim(max(f1_vals) + 100, min(f1_vals) - 100)   # reversed: high vowels on top
    ax_vow.set_xlabel("F2 (Hz)   ← front        back →")
    ax_vow.set_ylabel("F1 (Hz)   ← low        high →")   # rotated: ← points down
    ax_vow.grid(alpha=0.25)
    ax_vow.set_title("Vowel space  (gray = MAE reference,\nHillenbrand et al. 1995, pooled)",
                     fontsize=10, loc="left")

    if title:
        fig.suptitle(title, fontsize=12, x=0.01, ha="left")
    return fig


def nuclei_table(nuclei: list[VowelNucleus], start_s: float = 0.0) -> str:
    """Plain-text table for the console."""
    head = f"{'#':>3} {'time (s)':>9} {'F1':>6} {'F2':>6} {'F3':>6}  {'nearest MAE ref':<18}{'dist (Bark)':>11}"
    rows = [head, "-" * len(head)]
    for n in nuclei:
        ref = f"{n.label} ({EXAMPLE_WORDS.get(n.ref_vowel, '')})"
        f3 = "  -" if np.isnan(n.f3) else f"{n.f3:6.0f}"
        rows.append(f"{n.index:>3} {start_s + n.time_s:9.2f} {n.f1:6.0f} {n.f2:6.0f} {f3:>6}  "
                    f"{ref:<18}{n.ref_dist_bark:11.2f}")
    if not nuclei:
        rows.append("  (no vowel nuclei found)")
    return "\n".join(rows)


def write_nuclei_csv(nuclei: list[VowelNucleus], path: Path | str, start_s: float = 0.0) -> None:
    """One row per nucleus, times relative to the full recording."""
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["index", "time_s", "window_start_s", "window_end_s",
                    "f1_hz", "f2_hz", "f3_hz", "energy_db", "nearest_mae_ref", "ref_dist_bark",
                    "confident"])
        for n in nuclei:
            w.writerow([n.index, round(start_s + n.time_s, 3), round(start_s + n.start_s, 3),
                        round(start_s + n.end_s, 3), round(n.f1), round(n.f2),
                        "" if np.isnan(n.f3) else round(n.f3), round(n.energy_db, 1),
                        n.ref_vowel, round(n.ref_dist_bark, 3), n.confident])
