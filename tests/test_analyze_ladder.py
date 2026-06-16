import json

from polarity_bench.analyze_ladder import compute_gap_curve


def _write(tmp_path, rows):
    p = tmp_path / "ladder.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return str(p)


def test_compute_gap_curve(tmp_path):
    # model m1: at N=1 both polarities pass; at N=2 negated fails half -> gap 0.5
    rows = [
        {"model": "m1", "n": 1, "polarity_set": "positive", "passed": True, "status": "ok"},
        {"model": "m1", "n": 1, "polarity_set": "negative", "passed": True, "status": "ok"},
        {"model": "m1", "n": 2, "polarity_set": "positive", "passed": True, "status": "ok"},
        {"model": "m1", "n": 2, "polarity_set": "positive", "passed": True, "status": "ok"},
        {"model": "m1", "n": 2, "polarity_set": "negative", "passed": True, "status": "ok"},
        {"model": "m1", "n": 2, "polarity_set": "negative", "passed": False, "status": "ok"},
    ]
    curve = compute_gap_curve(_write(tmp_path, rows))
    assert curve[("m1", 1)]["gap"] == 0.0
    assert curve[("m1", 2)]["positive_rate"] == 1.0
    assert curve[("m1", 2)]["negative_rate"] == 0.5
    assert curve[("m1", 2)]["gap"] == 0.5


def test_excludes_non_ok_rows(tmp_path):
    rows = [
        {"model": "m1", "n": 1, "polarity_set": "positive", "passed": False,
         "status": "generation_failed"},
        {"model": "m1", "n": 1, "polarity_set": "negative", "passed": True, "status": "ok"},
    ]
    curve = compute_gap_curve(_write(tmp_path, rows))
    # the failed positive row is excluded -> pos_n 0
    assert curve[("m1", 1)]["n_positive"] == 0
    assert curve[("m1", 1)]["negative_rate"] == 1.0
