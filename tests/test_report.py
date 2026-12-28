"""Result writing, intervals in points, and the regime switch for targets."""

import json

import numpy as np
import pytest

from weight_space.core.data import MnistSplits
from weight_space.stats.bootstrap import Interval
from weight_space.stats.report import fmt_points, md_table, write_report
from weight_space.training.targets import load_targets


def test_interval_in_points() -> None:
    iv = Interval(mean=0.0026, low=0.0021, high=0.0032, n_resamples=10)
    assert iv.points() == pytest.approx({"mean": 0.26, "low": 0.21, "high": 0.32})
    assert iv.text() == "+0.26 [+0.21, +0.32]"
    assert fmt_points(iv.points()) == iv.text()
    assert fmt_points(None) == ""


def test_md_table_has_header_rule_and_rows() -> None:
    lines = md_table(("a", "b"), [("1", "2"), ("3", "4")])
    assert lines == ["| a | b |", "| --- | --- |", "| 1 | 2 |", "| 3 | 4 |"]


def test_write_report_creates_both_files(tmp_path) -> None:
    out = tmp_path / "nested" / "dir"
    js, md = write_report(out, "tag", {"x": 1}, ["# title", "body"])
    assert json.loads(js.read_text()) == {"x": 1}
    assert md.read_text() == "# title\nbody\n"


def test_unknown_regime_is_rejected(tmp_path) -> None:
    with pytest.raises(ValueError, match="unknown regime"):
        splits = MnistSplits(*(np.zeros(1) for _ in MnistSplits._fields))
        load_targets("bogus", tmp_path, np.zeros((2, 3)), np.arange(2), splits, 1)


def test_averaged_targets_are_for_continuations_only(tmp_path) -> None:
    splits = MnistSplits(*(np.zeros(1) for _ in MnistSplits._fields))
    with pytest.raises(ValueError, match="continuations only"):
        load_targets("retrain", tmp_path, np.zeros((2, 3)), np.arange(2), splits, 1, draws=4)
