"""
Tests for drift.eval.praat. Skipped automatically if Praat (parselmouth)
isn't installed, since it's a dev-only dependency.
"""

import matplotlib
import pytest

matplotlib.use("Agg")
pytest.importorskip("parselmouth")

from drift.eval.praat import comparison_table, compare_with_praat, plot_comparison, write_comparison_csv
from test_formants import SR
from test_vowels import syllables


def test_drift_agrees_with_praat_on_clean_vowels():
    y, _ = syllables(["i", "ɑ", "u", "æ"])
    cmp = compare_with_praat(y, SR)
    assert len(cmp.nuclei) == 4
    # Same signal, same settings: the two trackers should agree closely
    assert cmp.summary["nuclei_f1_agree"] == 1.0
    assert cmp.summary["nuclei_f2_agree"] == 1.0
    assert cmp.summary["frames_f1_median_diff"] < 0.05


def test_report_outputs(tmp_path):
    y, _ = syllables(["ɑ", "i"])
    cmp = compare_with_praat(y, SR)
    table = comparison_table(cmp, start_s=60)
    assert "Nuclei (2)" in table and "Frames" in table
    write_comparison_csv(cmp, tmp_path / "c.csv", start_s=60)
    assert (tmp_path / "c.csv").read_text(encoding="utf-8").count("\n") == 3
    plot_comparison(cmp, start_s=60, title="t").savefig(tmp_path / "c.png")
    assert (tmp_path / "c.png").stat().st_size > 10_000
