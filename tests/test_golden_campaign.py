"""The multi-run campaign's bookkeeping (offline, no Claude): rate-limited attempts
are merged into the same run, and the report counts only finished runs."""
from evals.golden_campaign import build_report, merge_attempt, summarize_run


def _case(cid, passed, score=1.0):
    return {"id": cid, "passed": passed, "checks": {"found": True, "files": passed, "facts": True},
            "judge": {"correctness": score, "missing": [] if passed else ["the file"]}}


def _run(n, **kw):
    return {"run": n, "file": f"golden_{n}.json", "started": "s", "finished": "f", "model": "m",
            "code": "abc", "checks": ["a", "b", "c"], "pending": ["a", "b", "c"],
            "complete": False, "cases": [], "attempts": [], **kw}


def test_merge_attempt_finishes_a_run_split_by_the_rate_limit():
    run = merge_attempt(_run(1), {"cases": [_case("a", True)]})
    assert run["pending"] == ["b", "c"] and not run["complete"]
    run = merge_attempt(run, {"cases": [_case("c", False), _case("b", True)]})
    assert run["complete"] and run["pending"] == []
    assert [c["id"] for c in run["cases"]] == ["a", "b", "c"]  # kept in check order


def test_summarize_and_report():
    r1 = merge_attempt(_run(1), {"cases": [_case("a", True), _case("b", True), _case("c", True)]})
    r2 = merge_attempt(_run(2), {"cases": [_case("a", True), _case("b", False, 0.4), _case("c", True)]})
    unfinished = merge_attempt(_run(3), {"cases": [_case("a", True)]})

    s = summarize_run(r2)
    assert (s["passed"], s["total"], s["failed"]) == (2, 3, ["b"])
    assert s["accuracy"] == 0.667 and s["avg_correctness"] == 0.8

    report = build_report([r1, r2, unfinished])
    assert "2 finished run(s) · 1 in progress" in report
    assert "5/6 checks = 83.3%" in report
    assert "| b ⚠ | 1/2 |" in report
    assert "Run 2: failed files; judge 0.4" in report
    assert "all runs on the same code" in report


def test_report_with_no_finished_runs():
    assert "No finished runs yet." in build_report([_run(1)])
