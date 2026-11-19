"""
Compare DRIFT's formant measurements with Praat's on a WAV clip.

Examples (run from the repo root):
    python scripts/compare_praat.py                       # uses outputs/sample.wav
    python scripts/compare_praat.py --start 120           # show times as 120 s + clip time
    python scripts/compare_praat.py --wav some_clip.wav --show

Typical workflow: run visualize_snippet.py to cut a clip (outputs/sample.wav),
then run this on it. Writes to outputs/, overwriting the previous run:
    praat_compare.png   F1/F2 over time + DRIFT-vs-Praat scatter plots
    praat_compare.csv   per-nucleus measurements and differences

Needs the dev extra (Praat via parselmouth):  pip install -e ".[dev]"
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--wav", default="outputs/sample.wav", help="clip to check (default: outputs/sample.wav)")
    ap.add_argument("--start", type=float, default=0.0,
                    help="where the clip starts in its recording, for display only (seconds)")
    ap.add_argument("--out", default="outputs", help="output folder (default: outputs/)")
    ap.add_argument("--show", action="store_true", help="open the figure in a window too")
    args = ap.parse_args()

    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import soundfile as sf

    try:
        import parselmouth  # noqa: F401
    except ImportError:
        raise SystemExit('Praat isn\'t installed. Run:  pip install -e ".[dev]"')

    from drift.eval.praat import comparison_table, compare_with_praat, plot_comparison, write_comparison_csv

    wav = Path(args.wav)
    if not wav.exists():
        raise SystemExit(f"{wav} not found. Run scripts/visualize_snippet.py first, or pass --wav.")
    y, sr = sf.read(str(wav), always_2d=True)
    y = y.mean(axis=1)

    cmp = compare_with_praat(y, sr)
    title = (f"DRIFT vs Praat · {wav.name} · {len(cmp.nuclei)} nuclei · "
             f"{cmp.summary['frames_compared']} vowel frames compared")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    plot_comparison(cmp, start_s=args.start, title=title).savefig(out / "praat_compare.png", dpi=150)
    write_comparison_csv(cmp, out / "praat_compare.csv", start_s=args.start)

    print(title)
    print(comparison_table(cmp, start_s=args.start))
    print(f"\nSaved to {out}/: praat_compare.png, praat_compare.csv")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
