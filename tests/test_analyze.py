import json
from pathlib import Path

from polarity_bench.analyze import compute_gaps


def _write(tmp_path, rows):
    p = tmp_path / "results.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return p


def test_compute_gaps_reports_positive_minus_negative(tmp_path):
    # model m1, family f: 2/2 positives pass, 0/2 negatives pass -> gap = 1.0
    rows = [
        {"family": "f", "polarity": "positive", "model": "m1", "passed": True, "status": "ok"},
        {"family": "f", "polarity": "positive", "model": "m1", "passed": True, "status": "ok"},
        {"family": "f", "polarity": "negative", "model": "m1", "passed": False, "status": "ok"},
        {"family": "f", "polarity": "negative", "model": "m1", "passed": False, "status": "ok"},
    ]
    path = _write(tmp_path, rows)
    gaps = compute_gaps(path)
    cell = gaps[("m1", "f")]
    assert cell["positive_rate"] == 1.0
    assert cell["negative_rate"] == 0.0
    assert cell["gap"] == 1.0
    assert cell["n_positive"] == 2 and cell["n_negative"] == 2


def test_compute_gaps_excludes_nonok_rows_from_rates(tmp_path):
    rows = [
        {"family": "f", "polarity": "positive", "model": "m1", "passed": True, "status": "ok"},
        {"family": "f", "polarity": "positive", "model": "m1", "passed": False, "status": "generation_failed"},
    ]
    path = _write(tmp_path, rows)
    gaps = compute_gaps(path)
    cell = gaps[("m1", "f")]
    assert cell["positive_rate"] == 1.0     # the failed row is excluded
    assert cell["n_positive"] == 1
    assert cell["n_excluded"] == 1
