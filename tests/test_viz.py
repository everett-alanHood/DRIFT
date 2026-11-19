"""
Smoke tests for drift.viz: the figure and CSV get produced without errors
and contain what they should. (Whether the plot *looks* right is checked by eye.)
"""

import csv

import matplotlib
matplotlib.use("Agg")  # no display needed

from drift.detect.formants import extract_formants
from drift.detect.vowels import find_nuclei
from drift.viz import nuclei_table, plot_snippet, write_nuclei_csv
from test_formants import SR
from test_vowels import syllables


def test_figure_csv_and_table(tmp_path):
    y, _ = syllables(["i", "ɑ", "u"])
    track = extract_formants(y, SR)
    nuclei = find_nuclei(track)

    fig = plot_snippet(y, SR, track, nuclei, start_s=60.0, title="test")
    fig.savefig(tmp_path / "fig.png")
    assert (tmp_path / "fig.png").stat().st_size > 10_000
    assert len(fig.axes) == 3

    write_nuclei_csv(nuclei, tmp_path / "n.csv", start_s=60.0)
    with open(tmp_path / "n.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["nearest_mae_ref"] for r in rows] == ["i", "ɑ", "u"]
    assert all(float(r["time_s"]) >= 60.0 for r in rows)   # absolute recording times

    table = nuclei_table(nuclei, start_s=60.0)
    assert "heed" in table and "who'd" in table


def test_empty_snippet_still_plots(tmp_path):
    import numpy as np
    y = np.zeros(SR)
    track = extract_formants(y, SR)
    fig = plot_snippet(y, SR, track, find_nuclei(track))
    fig.savefig(tmp_path / "empty.png")
    assert "no vowel nuclei" in nuclei_table([])
