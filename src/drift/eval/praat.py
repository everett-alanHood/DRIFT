"""
Validate DRIFT's formant measurements against Praat.

Praat (Boersma & Weenink) is the standard tool for formant analysis in
phonetics, so agreement with it is the natural sanity check for Stage 1 (FR1).
We call Praat through `parselmouth` (Jadoul, Thompson & de Boer 2018), with the
same settings DRIFT uses: Burg LPC, 5500 Hz ceiling, 25 ms window, 10 ms step,
pre-emphasis from 50 Hz.

Praat is a *reference*, not ground truth: on fast transitions or very noisy
frames, both trackers can be wrong. Large disagreements are places to listen
and look, not automatic errors on DRIFT's side.

Two comparisons:
    - frames: every frame DRIFT treats as a usable vowel frame
    - nuclei: each vowel nucleus, using the same +-25 ms median window

Requires the dev extra:  pip install -e ".[dev]"
"""

from __future__ import annotations

import csv
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from drift.detect.formants import FormantConfig, FormantTrack, extract_formants
from drift.detect.vowels import VowelNucleus, find_nuclei, plausible_frames

AGREE_WITHIN = 0.10   # a measurement "agrees" if it's within 10% of Praat's


@dataclass
class PraatComparison:
    track: FormantTrack
    nuclei: list[VowelNucleus]
    praat_frames: np.ndarray            # (n_frames, 3) Praat F1-F3 at DRIFT's frame times
    praat_nuclei: np.ndarray            # (n_nuclei, 3) Praat F1-F3 per nucleus window
    compared: np.ndarray                # bool (n_frames,): frames used in the frame comparison
    summary: dict = field(default_factory=dict)


def praat_formants(y: np.ndarray, sr: int, times: np.ndarray,
                   cfg: FormantConfig | None = None) -> np.ndarray:
    """Praat's F1-F3 (Hz) at the given times, using DRIFT-equivalent settings."""
    import parselmouth   # dev-only dependency, imported here so the pipeline never needs it

    cfg = cfg or FormantConfig()
    snd = parselmouth.Sound(np.asarray(y, dtype=np.float64), sampling_frequency=sr)
    fm = snd.to_formant_burg(
        time_step=cfg.hop_ms / 1000,
        max_number_of_formants=5,
        maximum_formant=cfg.max_formant_hz,
        window_length=cfg.frame_ms / 1000,
        pre_emphasis_from=cfg.preemph_from_hz,
    )
    return np.array([[fm.get_value_at_time(k, t) for k in (1, 2, 3)] for t in times])


def _pct_diff(ours: np.ndarray, ref: np.ndarray) -> np.ndarray:
    return np.abs(ours / ref - 1.0)


def compare_with_praat(y: np.ndarray, sr: int, cfg: FormantConfig | None = None) -> PraatComparison:
    cfg = cfg or FormantConfig()
    track = extract_formants(y, sr, cfg)
    nuclei = find_nuclei(track)
    praat = praat_formants(y, sr, track.times, cfg)

    usable = plausible_frames(track)
    compared = usable & np.isfinite(praat[:, 0]) & np.isfinite(praat[:, 1])

    # Per nucleus: Praat median over the same window DRIFT measured
    praat_nuc = np.full((len(nuclei), 3), np.nan)
    for i, n in enumerate(nuclei):
        win = (track.times >= n.start_s) & (track.times <= n.end_s)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN F3 is fine
            praat_nuc[i] = np.nanmedian(praat[win], axis=0)

    s: dict = {"frames_compared": int(compared.sum()), "nuclei": len(nuclei)}
    for k, name in ((0, "f1"), (1, "f2")):
        d = _pct_diff(track.formants[compared, k], praat[compared, k])
        s[f"frames_{name}_median_diff"] = float(np.median(d)) if len(d) else np.nan
        s[f"frames_{name}_agree"] = float(np.mean(d <= AGREE_WITHIN)) if len(d) else np.nan
        if nuclei:
            ours = np.array([n.f1 if k == 0 else n.f2 for n in nuclei])
            dn = _pct_diff(ours, praat_nuc[:, k])
            s[f"nuclei_{name}_median_diff"] = float(np.nanmedian(dn))
            s[f"nuclei_{name}_agree"] = float(np.nanmean(dn <= AGREE_WITHIN))
    return PraatComparison(track, nuclei, praat, praat_nuc, compared, s)


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def comparison_table(cmp: PraatComparison, start_s: float = 0.0) -> str:
    head = (f"{'#':>3} {'time (s)':>9} | {'DRIFT F1/F2':>11} | {'Praat F1/F2':>11} | "
            f"{'diff F1':>7} {'diff F2':>7}  label")
    rows = [head, "-" * len(head)]
    for n, p in zip(cmp.nuclei, cmp.praat_nuclei):
        d1, d2 = abs(n.f1 / p[0] - 1), abs(n.f2 / p[1] - 1)
        flag = "  <-- check" if max(d1, d2) > AGREE_WITHIN else ""
        rows.append(f"{n.index:>3} {start_s + n.time_s:9.2f} | {n.f1:4.0f}/{n.f2:4.0f}   | "
                    f"{p[0]:4.0f}/{p[1]:4.0f}   | {d1:7.1%} {d2:7.1%}  {n.label}{flag}")
    s = cmp.summary
    rows += ["",
             f"Nuclei ({s['nuclei']}): median diff F1 {s.get('nuclei_f1_median_diff', np.nan):.1%}, "
             f"F2 {s.get('nuclei_f2_median_diff', np.nan):.1%} | within 10%: "
             f"F1 {s.get('nuclei_f1_agree', np.nan):.0%}, F2 {s.get('nuclei_f2_agree', np.nan):.0%}",
             f"Frames ({s['frames_compared']}): median diff F1 {s['frames_f1_median_diff']:.1%}, "
             f"F2 {s['frames_f2_median_diff']:.1%} | within 10%: "
             f"F1 {s['frames_f1_agree']:.0%}, F2 {s['frames_f2_agree']:.0%}"]
    return "\n".join(rows)


def write_comparison_csv(cmp: PraatComparison, path: Path | str, start_s: float = 0.0) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["index", "time_s", "drift_f1", "drift_f2", "praat_f1", "praat_f2",
                    "diff_f1", "diff_f2", "label"])
        for n, p in zip(cmp.nuclei, cmp.praat_nuclei):
            w.writerow([n.index, round(start_s + n.time_s, 3), round(n.f1), round(n.f2),
                        round(p[0]), round(p[1]), round(abs(n.f1 / p[0] - 1), 4),
                        round(abs(n.f2 / p[1] - 1), 4), n.label])


def plot_comparison(cmp: PraatComparison, start_s: float = 0.0, title: str = "") -> Figure:
    """Top: F1/F2 over time (Praat = gray line, DRIFT = dots). Bottom: DRIFT vs
    Praat scatter for every compared frame, with a +-10% agreement band."""
    tr, pf, m = cmp.track, cmp.praat_frames, cmp.compared
    t = start_s + tr.times
    fig = plt.figure(figsize=(14, 8), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.3, 1])
    ax_t = fig.add_subplot(gs[0, :])
    colors = ("#d62728", "#1f77b4")

    for k, c in enumerate(colors):
        ax_t.plot(t, pf[:, k], color="0.55", lw=1.2, label="Praat" if k == 0 else None)
        ax_t.plot(t[m], tr.formants[m, k], ".", ms=4, color=c, label=f"DRIFT F{k + 1}")
    for n in cmp.nuclei:
        ax_t.axvline(start_s + n.time_s, color="0.8", lw=1, zorder=0)
        ax_t.text(start_s + n.time_s, 0.98, str(n.index), transform=ax_t.get_xaxis_transform(),
                  ha="center", va="top", fontsize=8)
    ax_t.set_ylim(0, 3200)
    ax_t.set_xlim(t[0], t[-1])
    ax_t.set_xlabel("time in recording (s)")
    ax_t.set_ylabel("Hz")
    ax_t.legend(loc="upper right", fontsize=8, ncol=3)
    ax_t.set_title("F1/F2 over time  (gray = Praat, which also tracks pauses/noise; dots = DRIFT vowel frames; "
                   "numbers = nuclei)", fontsize=10, loc="left")

    for k, (lo, hi) in enumerate(((150, 1200), (500, 3500))):
        ax = fig.add_subplot(gs[1, k])
        x, y = pf[m, k], tr.formants[m, k]
        ref = np.array([lo, hi])
        ax.fill_between(ref, ref * (1 - AGREE_WITHIN), ref * (1 + AGREE_WITHIN),
                        color="0.9", label="within 10%")
        ax.plot(ref, ref, color="0.5", lw=1)
        ax.scatter(x, y, s=10, color=colors[k], alpha=0.6, label="frames")
        nx = cmp.praat_nuclei[:, k]
        ny = np.array([n.f1 if k == 0 else n.f2 for n in cmp.nuclei])
        ax.scatter(nx, ny, s=70, facecolor="none", edgecolor="black", lw=1.2, label="nuclei")
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_xlabel(f"Praat F{k + 1} (Hz)"); ax.set_ylabel(f"DRIFT F{k + 1} (Hz)")
        agree = cmp.summary[f"frames_f{k + 1}_agree"]
        ax.set_title(f"F{k + 1}: {agree:.0%} of frames within 10% of Praat", fontsize=10, loc="left")
        ax.legend(loc="upper left", fontsize=8)

    if title:
        fig.suptitle(title, fontsize=12, x=0.01, ha="left")
    return fig
