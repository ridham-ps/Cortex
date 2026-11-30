"""The golden set itself must be correct, or the golden eval reports false failures.
These checks run offline (no Claude): every expected file exists in the golden repo,
every required fact can be found in the repo (or its git history), and the scoring
functions behave as intended."""
import pytest

from cortex.contract import ChatTurn
from evals.golden_cases import CASES, COMMITS, REPO, TOUR_EXPECTED_ENTRY, WALKTHROUGH_MUST_COVER
from evals.golden_eval import check_case, walkthrough_check

# everything an answer could legitimately draw on: the final code + every commit
SEARCHABLE = "\n".join([*REPO.values(),
                        *(msg + "\n" + "\n".join(files.values()) for msg, files in COMMITS)]).lower()


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_golden_case_is_answerable_from_the_repo(case):
    for f in case["files"]:
        assert f in REPO, f"{case['id']}: expected file {f} is not in the golden repo"
    for group in case["must_include"]:
        assert any(alt.lower() in SEARCHABLE for alt in group), \
            f"{case['id']}: no spelling of {group} appears in the repo or its history"
    assert case["reference"].strip()
    if case["expect_found"] is False:  # a "not found" trap can't require files or facts
        assert not case["files"] and not case["must_include"]
    for turn in case.get("history", []):
        ChatTurn(**turn)  # valid chat-history shape


def test_golden_ids_unique_and_extra_checks_point_at_real_code():
    ids = [c["id"] for c in CASES]
    assert len(ids) == len(set(ids))
    assert TOUR_EXPECTED_ENTRY in REPO
    text = "\n".join(REPO.values()).lower()
    for group in WALKTHROUGH_MUST_COVER:
        assert any(t in text for t in group)


def test_commit_history_ends_at_the_final_repo():
    state: dict[str, str] = {}
    for _msg, files in COMMITS:
        state.update(files)
    assert state == REPO
    assert "max_cart_items: int = 25" in COMMITS[0][1]["app/config.py"]


def test_check_case_scoring():
    case = next(c for c in CASES if c["id"] == "token_lifetime")
    good = check_case(case, True, "Tokens last 30 minutes (token_ttl_minutes).", ["app/config.py"])
    assert good["passed"]

    no_source = check_case(case, True, "Tokens last 30 minutes.", ["app/services/auth.py"])
    assert not no_source["passed"] and no_source["missing_files"] == ["app/config.py"]

    wrong_fact = check_case(case, True, "Tokens last one hour.", ["app/config.py"])
    assert not wrong_fact["passed"] and wrong_fact["missing_facts"] == ["30", "minute"]

    trap = next(c for c in CASES if c["id"] == "trap_payments")
    assert check_case(trap, False, "I couldn't find this in the indexed code.", [])["passed"]
    assert not check_case(trap, True, "It uses Stripe.", ["app/main.py"])["passed"]

    either = next(c for c in CASES if c["id"] == "trap_refunds")   # expect_found None
    assert check_case(either, True, "No, there is no refund endpoint.", ["app/routes/orders.py"])["passed"]
    assert check_case(either, False, "I couldn't find this in the indexed code.", [])["passed"]


def test_walkthrough_check():
    ok = {"sections": [
        {"key": "a", "title": "Login and auth", "body": "..."},
        {"key": "b", "title": "Orders", "body": "..."},
        {"key": "c", "title": "Storage", "body": "Orders are saved in SQLite."}]}
    assert walkthrough_check(ok)["passed"]

    failed = {"sections": ok["sections"][:2] + [
        {"key": "c", "title": "Storage", "body": "_The writer agent could not complete this section."}]}
    result = walkthrough_check(failed)
    assert not result["passed"] and result["failed_sections"] == ["c"] and result["uncovered"] == ["sqlite"]


def test_rate_limit_stops_the_run_and_marks_the_rest_not_run(monkeypatch, tmp_path):
    """A rate-limited answer is not a real answer: the run stops, and the remaining
    cases are reported as 'not run' instead of being counted as failures."""
    import evals.golden_eval as ge
    from cortex.contract import AskResponse, Trace

    calls = []

    def fake_ask(request, settings=None):
        calls.append(request.question)
        limited = len(calls) > 1
        return AskResponse(
            answer="Tokens last 30 minutes (token_ttl_minutes)." if not limited else "",
            sources=[] if limited else [], grounded=False,
            trace=Trace(trace_id="t", agent_id="a", model_used="m", duration_ms=0,
                        errors=["sdk_error:rate_limit", "no_answer"] if limited else [],
                        grounding={"call_log": []}))

    monkeypatch.setattr(ge, "chat_ask", fake_ask)
    monkeypatch.setattr(ge, "USE_JUDGE", False)
    monkeypatch.setattr(ge, "ONLY", {"token_lifetime", "storage", "cart_limit"})
    monkeypatch.setattr(ge, "OUT", tmp_path / "golden.json")
    summary = ge.run()

    assert summary["complete"] is False
    assert summary["cases"] == 1                         # only the first case has a real result
    assert summary["not_run"] == ["cart_limit", "storage"]   # CASES order; cart_limit hit the limit
    assert len(calls) == 2                               # stopped at the first rate limit


def test_outages_count_as_not_run_not_as_failures():
    """An Anthropic outage or rate limit says nothing about the agent: such checks
    are re-run later instead of being scored."""
    from evals.golden_eval import _rate_limited
    for err in ("sdk_error:rate_limit", "sdk_error:server_error", "Overloaded (529)",
                "agent_failed:agent_timeout: no reply within 600s"):
        assert _rate_limited(err)
    assert not _rate_limited("no_answer", "invalid path")
