"""Run the golden eval many times and track accuracy across runs.

    python -m evals.golden_campaign                # 10 runs (default)
    python -m evals.golden_campaign --runs 7
    python -m evals.golden_campaign --wait-minutes 45
    python -m evals.golden_campaign --report       # only rebuild the report

Each run is one full golden eval (29 questions + tour + walkthrough, judged). The
subscription's rate limit will interrupt runs, so the campaign is built for that:

  * When a run hits the rate limit, the golden eval stops and lists the checks it
    did not run. The campaign WAITS (--wait-minutes, default 60) and re-runs only
    those checks, merging them into the SAME run — so a rate limit never counts
    as a failure.
  * It is resumable: everything is on disk. If the process stops (PC sleeps, the
    window closes), running the same command again continues where it left off.

Files, all in evals/runs/:
  golden_<YYYY-MM-DD_HHMMSS>.json  one per run: every check, answers, judge scores
  golden_runs.jsonl                the log — one line per finished run
  golden_report.md                 the summary report, rebuilt after every run

Every run records the model and a fingerprint of the code under test, so the
report can show that all runs tested the same version.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import statistics
from collections import Counter
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "evals" / "runs"
LOG = RUNS_DIR / "golden_runs.jsonl"
REPORT = RUNS_DIR / "golden_report.md"


def all_checks() -> list[str]:
    from evals.golden_cases import CASES
    return [c["id"] for c in CASES] + ["tour_entry_point", "walkthrough_coverage"]


def code_fingerprint() -> str:
    """Short hash of the code under test: the agents + the golden set."""
    h = hashlib.sha256()
    files = sorted((ROOT / "cortex").rglob("*.py")) + [ROOT / "evals" / "golden_cases.py"]
    for f in files:
        h.update(f.relative_to(ROOT).as_posix().encode())
        h.update(f.read_bytes())
    return h.hexdigest()[:12]


def rest(minutes: float) -> None:
    """Wait by the wall clock, in short steps: time.sleep alone doesn't count time the
    PC spends asleep on Windows, so one long sleep can stall for hours."""
    deadline = time.time() + minutes * 60
    while time.time() < deadline:
        time.sleep(min(30, max(0, deadline - time.time())))


def now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


# ── pure helpers (unit-tested offline) ───────────────────────────────────────

def merge_attempt(run: dict, attempt: dict) -> dict:
    """Fold one golden_eval output into a run: newer results replace older ones
    for the same check; 'pending' is what still has to run."""
    cases = {c["id"]: c for c in run.get("cases", [])}
    for c in attempt.get("cases", []):
        cases[c["id"]] = c
    run["cases"] = [cases[i] for i in run["checks"] if i in cases]
    run["pending"] = [i for i in run["checks"] if i not in cases]
    run["complete"] = not run["pending"]
    return run


def summarize_run(run: dict) -> dict:
    cases = run.get("cases", [])
    passed = [c["id"] for c in cases if c.get("passed")]
    scores = [c["judge"]["correctness"] for c in cases
              if isinstance(c.get("judge", {}).get("correctness"), (int, float))]
    return {
        "run": run["run"], "started": run["started"], "finished": run.get("finished"),
        "model": run["model"], "code": run["code"],
        "passed": len(passed), "total": len(cases),
        "accuracy": round(len(passed) / len(cases), 3) if cases else None,
        "avg_correctness": round(sum(scores) / len(scores), 3) if scores else None,
        "failed": [c["id"] for c in cases if not c.get("passed")],
        "attempts": len(run.get("attempts", [])),
    }


def _score(c: dict):
    s = c.get("judge", {}).get("correctness")
    return s if isinstance(s, (int, float)) else None


def answer_quality(done: list[dict]) -> list[str]:
    """How closely answers MATCH the expected answers — graded, not just pass/fail.
    Pass/fail uses a 0.7 bar, so answers that vary between 0.90 and 1.00 all show
    as 100%; these numbers show that variation."""
    cases = [c for r in done for c in r["cases"] if _score(c) is not None]
    if not cases:
        return []
    sc = [_score(c) for c in cases]
    n = len(cases)

    def share(k: int) -> str:
        return f"{k}/{n} = {k / n:.1%}"

    def matched(key: str) -> int:
        return sum(1 for c in cases if (c.get("checks") or {}).get(key))

    dist = sorted(Counter(round(s, 2) for s in sc).items(), reverse=True)
    return [
        "## Answer quality (how closely answers match the expected answer)", "",
        "Pass/fail uses a judge bar of 0.7. These numbers grade each answer against its preset "
        "reference answer, so normal run-to-run variation is visible.", "",
        "| Metric | Value |", "|---|---|",
        f"| Answers judged | {n} (the question checks; tour/walkthrough have no reference answer) |",
        f"| **Perfect match** (judge 1.0) | **{share(sum(1 for s in sc if s >= 1.0))}** |",
        f"| Near-perfect (judge ≥ 0.95) | {share(sum(1 for s in sc if s >= 0.95))} |",
        f"| Correct and nearly complete (judge ≥ 0.9) | {share(sum(1 for s in sc if s >= 0.9))} |",
        f"| Correct (judge ≥ 0.7, the pass bar) | {share(sum(1 for s in sc if s >= 0.7))} |",
        f"| Judge score | mean {statistics.mean(sc):.3f} · median {statistics.median(sc):.2f} · "
        f"min {min(sc):.2f} · max {max(sc):.2f}"
        + (f" · std dev {statistics.stdev(sc):.3f}" if n > 1 else "") + " |",
        f"| Score distribution | {' · '.join(f'{s:.2f}: {k}' for s, k in dist)} |",
        f"| Found / not-found matched expected | {share(matched('found'))} |",
        f"| All expected source files cited | {share(matched('files'))} |",
        f"| All required facts present | {share(matched('facts'))} |",
        f"| Facts the judge marked missing | {sum(len(c['judge'].get('missing', [])) for c in cases)} |",
        f"| Claims the judge marked wrong | {sum(len(c['judge'].get('wrong', [])) for c in cases)} |",
        "",
    ]


def build_report(runs: list[dict]) -> str:
    """The Markdown report over all finished runs."""
    done = [r for r in runs if r.get("complete")]
    lines = ["# Cortex golden-set accuracy", "",
             f"Generated {now()} · {len(done)} finished run(s)"
             + (f" · {len(runs) - len(done)} in progress" if len(runs) > len(done) else ""), ""]
    if not done:
        return "\n".join(lines + ["No finished runs yet."]) + "\n"

    sums = [summarize_run(r) for r in done]
    accs = [s["accuracy"] for s in sums]
    corr = [s["avg_correctness"] for s in sums if s["avg_correctness"] is not None]
    total_checks = sum(s["total"] for s in sums)
    total_passed = sum(s["passed"] for s in sums)
    codes = sorted({s["code"] for s in sums})
    models = sorted({s["model"] for s in sums})

    lines += ["## Summary", "",
              "| Metric | Value |", "|---|---|",
              f"| Runs | {len(done)} |",
              f"| Overall accuracy | **{total_passed}/{total_checks} checks = {total_passed / total_checks:.1%}** |",
              f"| Accuracy per run | mean {statistics.mean(accs):.1%} · min {min(accs):.1%} · max {max(accs):.1%}"
              + (f" · std dev {statistics.stdev(accs):.1%}" if len(accs) > 1 else "") + " |",
              f"| Judge correctness (avg) | {f'{statistics.mean(corr):.3f}' if corr else 'n/a'} |",
              f"| Runs with every check passing | {sum(1 for s in sums if not s['failed'])}/{len(done)} |",
              f"| Model | {', '.join(models)} |",
              f"| Code version | {', '.join(codes)}"
              + (" (all runs on the same code)" if len(codes) == 1 else " (**code changed between runs**)") + " |",
              ""]
    lines += answer_quality(done)
    lines += ["## Runs", "",
              "| Run | Started | Finished | Accuracy | Avg correctness | Failed checks | Attempts* |",
              "|---|---|---|---|---|---|---|"]
    for s in sums:
        lines.append(f"| {s['run']} | {s['started']} | {s['finished']} | {s['passed']}/{s['total']} "
                     f"({s['accuracy']:.0%}) | {s['avg_correctness']} | {', '.join(s['failed']) or '—'} "
                     f"| {s['attempts']} |")
    lines += ["", "\\* Attempts > 1 means the run was split by the subscription's rate limit and "
                  "resumed; rate-limited checks are re-run, never counted as failures.", "",
              "## Per check (stability across runs)", "",
              "| Check | Passed | Avg correctness | Min–max | Perfect (1.0) |", "|---|---|---|---|---|"]
    for cid in done[0]["checks"]:
        rows = [c for r in done for c in r["cases"] if c["id"] == cid]
        if not rows:
            continue
        ok = sum(1 for c in rows if c.get("passed"))
        sc = [s for s in map(_score, rows) if s is not None]
        flag = "" if ok == len(rows) else " ⚠"
        spread = f"{min(sc):.2f}–{max(sc):.2f}" if sc else "—"
        perfect = f"{sum(1 for s in sc if s >= 1.0)}/{len(sc)}" if sc else "—"
        lines.append(f"| {cid}{flag} | {ok}/{len(rows)} | {round(sum(sc) / len(sc), 3) if sc else '—'} "
                     f"| {spread} | {perfect} |")
    flaky = [cid for cid in done[0]["checks"]
             if 0 < sum(1 for r in done for c in r["cases"] if c["id"] == cid and not c.get("passed"))]
    lines += ["", "## Failures", ""]
    if not flaky:
        lines.append("None: every check passed in every run.")
    for cid in flaky:
        lines.append(f"### {cid}")
        for r in done:
            for c in r["cases"]:
                if c["id"] == cid and not c.get("passed"):
                    why = [k for k, v in (c.get("checks") or {}).items() if not v]
                    j = c.get("judge", {})
                    lines.append(f"- Run {r['run']}: failed {', '.join(why) or 'judge'}"
                                 + (f"; judge {j.get('correctness')}" if "correctness" in j else "")
                                 + (f"; missing: {'; '.join(j.get('missing', [])[:2])}" if j.get("missing") else "")
                                 + (f"; error: {c['error']}" if c.get("error") else ""))
        lines.append("")
    return "\n".join(lines) + "\n"


# ── the campaign ─────────────────────────────────────────────────────────────

def load_runs() -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(RUNS_DIR.glob("golden_2*.json"))]


def save_run(run: dict) -> None:
    (RUNS_DIR / run["file"]).write_text(json.dumps(run, indent=2), encoding="utf-8")


def attempt(run: dict, pace_seconds: float = 0) -> dict:
    """One golden_eval invocation for this run's pending checks."""
    out = RUNS_DIR / f".attempt_{run['file']}"
    if out.exists():  # left by an attempt that was killed: keep what it finished
        merge_attempt(run, json.loads(out.read_text(encoding="utf-8")))
        out.unlink()
    env = {**os.environ, "GOLDEN_OUT": str(out), "PYTHONUTF8": "1", "GOLDEN_PACE_S": str(pace_seconds)}
    if run["pending"] != run["checks"]:
        env["GOLDEN_ONLY"] = ",".join(run["pending"])
    started = now()
    proc = subprocess.run([sys.executable, "-m", "evals.golden_eval"], cwd=ROOT, env=env,
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    result = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {"cases": []}
    out.unlink(missing_ok=True)
    run.setdefault("attempts", []).append({
        "started": started, "finished": now(), "exit_code": proc.returncode,
        "ran": [c["id"] for c in result.get("cases", [])],
        "not_run": result.get("summary", {}).get("not_run", []),
        "tail": proc.stdout[-600:] if proc.returncode not in (0, 1, 2) else "",
    })
    return merge_attempt(run, result)


def new_run(number: int) -> dict:
    from cortex.config import get_settings
    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    checks = all_checks()
    return {"run": number, "file": f"golden_{stamp}.json", "started": now(), "finished": None,
            "model": get_settings().model_used, "code": code_fingerprint(),
            "checks": checks, "pending": checks, "complete": False, "cases": [], "attempts": []}


def campaign(total_runs: int, wait_minutes: float, pace_seconds: float, gap_minutes: float) -> None:
    """Deliberately slow, to spread subscription use: pace_seconds between checks,
    gap_minutes between runs, wait_minutes after any rate limit."""
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[{now()}] campaign: {total_runs} runs, {pace_seconds:g}s between checks, "
          f"{gap_minutes:g} min between runs, {wait_minutes:g} min wait on rate limit", flush=True)
    while True:
        runs = load_runs()
        done = [r for r in runs if r["complete"]]
        if len(done) >= total_runs:
            print(f"Campaign finished: {len(done)} runs. Report: {REPORT}")
            return
        run = next((r for r in runs if not r["complete"]), None) or new_run(len(runs) + 1)
        print(f"[{now()}] run {run['run']}/{total_runs}: {len(run['pending'])} check(s) to go", flush=True)
        save_run(run)  # on disk before any work, so a killed attempt can be resumed
        run = attempt(run, pace_seconds)
        save_run(run)
        last = run["attempts"][-1]
        if run["complete"]:
            run["finished"] = now()
            save_run(run)
            s = summarize_run(run)
            with LOG.open("a", encoding="utf-8") as f:
                f.write(json.dumps(s) + "\n")
            REPORT.write_text(build_report(load_runs()), encoding="utf-8")
            print(f"[{now()}] run {run['run']} done: {s['passed']}/{s['total']} "
                  f"(accuracy {s['accuracy']:.0%}, correctness {s['avg_correctness']})", flush=True)
            if len(done) + 1 < total_runs:
                print(f"[{now()}] resting {gap_minutes:g} min before the next run", flush=True)
                rest(gap_minutes)
        else:  # stopped early (rate limit or error): finished checks are kept; wait, then resume
            print(f"[{now()}] run {run['run']} stopped (exit {last['exit_code']}) after "
                  f"{len(last['ran'])} check(s); {len(run['pending'])} still to go. "
                  f"Waiting {wait_minutes:g} min", flush=True)
            REPORT.write_text(build_report(load_runs()), encoding="utf-8")
            rest(wait_minutes)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--wait-minutes", type=float, default=60, help="wait after a rate limit")
    ap.add_argument("--pace-seconds", type=float, default=90, help="pause between checks")
    ap.add_argument("--gap-minutes", type=float, default=0, help="rest between runs")
    ap.add_argument("--report", action="store_true", help="only rebuild the report")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if a.report:
        REPORT.parent.mkdir(parents=True, exist_ok=True)
        REPORT.write_text(build_report(load_runs()), encoding="utf-8")
        print(REPORT)
    else:
        campaign(a.runs, a.wait_minutes, a.pace_seconds, a.gap_minutes)


if __name__ == "__main__":
    main()
