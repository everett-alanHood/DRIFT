"""
Visualize the formants and vowel nuclei Stage 1 finds in a short CORAAL snippet.

Examples (run from the repo root):
    python scripts/visualize_snippet.py --list
    python scripts/visualize_snippet.py                          # 1st ATL recording, 60-65 s
    python scripts/visualize_snippet.py --component DCA --index 2 --start 300 --dur 4
    python scripts/visualize_snippet.py --show                   # also open a window

Writes three files to outputs/, overwriting the previous run:
    sample.wav   the exact clip that was analyzed (mono, 16 kHz)
    sample.png   the figure
    sample.csv   the detected vowel nuclei
and prints the same table to the console. Recordings are picked by component +
index and shown by opaque ID, so filenames never appear in the figures (NFR3).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data/coraal", help="corpus root (default: data/coraal)")
    ap.add_argument("--component", default=None, help="subfolder, e.g. ATL (default: first one)")
    ap.add_argument("--index", type=int, default=0, help="which recording within the component")
    ap.add_argument("--start", type=float, default=60.0, help="snippet start, seconds")
    ap.add_argument("--dur", type=float, default=5.0, help="snippet length, seconds (keep it short: 3-8 s)")
    ap.add_argument("--out", default="outputs", help="output folder (default: outputs/)")
    ap.add_argument("--list", action="store_true", help="list recordings and exit")
    ap.add_argument("--show", action="store_true", help="open the figure in a window too")
    args = ap.parse_args()

    if not args.show:
        matplotlib.use("Agg")   # no window needed; just save the PNG
    import matplotlib.pyplot as plt
    import soundfile as sf

    from drift.corpora.coraal import find_recordings, load_snippet
    from drift.detect.formants import extract_formants
    from drift.detect.vowels import find_nuclei
    from drift.viz import nuclei_table, plot_snippet, write_nuclei_csv

    recs = find_recordings(args.root)
    components = sorted({r.component for r in recs})

    if args.list:
        for comp in components:
            for i, r in enumerate(r for r in recs if r.component == comp):
                print(f"{comp:<6} --index {i:<3} id={r.id}  {r.duration_s / 60:5.1f} min")
        return

    comp = args.component or components[0]
    in_comp = [r for r in recs if r.component == comp]
    if not in_comp:
        raise SystemExit(f"No recordings in component '{comp}'. Options: {components}")
    if not 0 <= args.index < len(in_comp):
        raise SystemExit(f"--index must be 0..{len(in_comp) - 1} for {comp}")
    rec = in_comp[args.index]

    sr = 16_000
    y = load_snippet(rec, args.start, args.dur, sr=sr)
    track = extract_formants(y, sr)
    nuclei = find_nuclei(track)

    label = f"{comp}_{rec.id}_{args.start:g}s"
    title = (f"{comp} · recording {rec.id} · {args.start:g}–{args.start + len(y) / sr:g} s · "
             f"{len(nuclei)} vowel nuclei · voiced {track.voiced.mean():.0%}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fig = plot_snippet(y, sr, track, nuclei, start_s=args.start, title=title)
    fig.savefig(out / "sample.png", dpi=150)
    write_nuclei_csv(nuclei, out / "sample.csv", start_s=args.start)
    # The exact audio that was analyzed (mono, 16 kHz), so you can listen
    # along with the figure. Dev/exploration only: the pipeline itself never
    # writes audio (NFR2), and *.wav is gitignored.
    sf.write(out / "sample.wav", y, sr)

    print(title)
    print(nuclei_table(nuclei, start_s=args.start))
    print(f"\nSaved to {out}/: sample.wav, sample.png, sample.csv  ({label})")

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
