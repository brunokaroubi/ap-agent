"""Tests for the context experiment: design, resumable runner, analysis. No API calls."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from eval import context_study as cs
from eval.judge import _PairwiseJudgeReply
from eval.llm_cache import LLMCache
from scripts import context_experiment as ce
from src.schemas import VendorRecord

GOLD, STORE = cs.load_gold(), cs.load_store()
M120, M20 = cs.JUDGES


# ---------- design ----------


def test_published_cache_keys_are_unchanged():
    data = json.loads(cs.OCTOBER_CACHE.read_text(encoding="utf-8"))
    types = {"_PairwiseJudgeReply": _PairwiseJudgeReply}
    for key, e in data.items():
        kind = types.get(e["output_type"]) or type(e["output_type"], (), {})
        assert LLMCache._key(e["model"], kind, e["prompt"]) == key


def test_c0_prompts_are_the_october_prompts():
    october = cs.october_verdicts(GOLD)
    assert len(october[M120, "C0", 0, "ab"]) == len(october[M120, "C0", 0, "ba"]) == 36
    assert len(october[M20, "C0", 0, "ab"]) == 36


def test_october_verdicts_match_the_published_file():
    path = cs.REPO / "results" / "judge_calibration.json"
    published = json.loads(path.read_text(encoding="utf-8"))["raw_verdicts_per_judge"]
    october = cs.october_verdicts(GOLD)
    for m in cs.JUDGES:
        assert [5 if p == "a" else 1 for p in october[m, "C0", 0, "ab"].values()] == published[m]


def test_schedule_is_complete_unique_and_ordered():
    calls = cs.schedule(M120, GOLD, STORE)
    assert len(calls) == 648 == len({c.key for c in calls})
    assert {c.condition for c in calls[:144]} == {"C1", "C2"}
    assert {c.repeat for c in calls[:144]} == {1}
    assert {c.order for c in calls[:72]} == {"ab"}
    assert {c.condition for c in calls[144:360]} == {"C0"}


def test_schema_matches_the_store():
    assert [n for n, _ in cs.SCHEMA] == list(VendorRecord.model_fields)
    assert all(list(r) == [n for n, _ in cs.SCHEMA] for r in STORE)
    values = {str(x) for r in STORE for x in r.values() if x is not None}
    assert not any(x in cs.schema_context() for x in values)


def test_records_depend_on_the_question_only():
    sizes = [len(cs.select_records(x["question"], STORE)[0]) for x in GOLD]
    assert sizes.count(5) == 24 and sizes.count(60) == 12
    assert [sizes[i] for i in (18, 19, 20)] == [60, 60, 60]
    assert sizes[16] == 5  # names an invoice, not a vendor


# ---------- runner ----------


def _reply(choice="A", bad=False):
    args = {"rationale": "r", "choice": choice, "confidence": 0.5}
    if bad:
        args.pop("choice")
    call = {
        "id": "t",
        "type": "function",
        "function": {"name": "final_result", "arguments": json.dumps(args)},
    }
    return {
        "id": "x",
        "object": "chat.completion",
        "created": 0,
        "model": "m",
        "system_fingerprint": "fp",
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {"role": "assistant", "tool_calls": [call]},
            }
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


@pytest.fixture
def rig(tmp_path, monkeypatch):
    """Run the real runner and agent against a scripted server and a fake clock."""
    monkeypatch.setenv("GROQ_API_KEY", "test")
    clock = {"now": 1_000_000.0}

    async def fake_sleep(seconds):
        clock["now"] += seconds

    monkeypatch.setattr(ce.time, "time", lambda: clock["now"])
    monkeypatch.setattr(ce.asyncio, "sleep", fake_sleep)
    seen: list[float] = []

    def go(responses, n_calls, default=None):
        script = list(responses)

        def handler(_request):
            seen.append(clock["now"])
            r = script.pop(0) if script else (default or httpx.Response(200, json=_reply()))
            if isinstance(r, Exception):
                raise r
            return r

        store = cs.CallStore(tmp_path / "c.jsonl")
        calls = cs.schedule(M120, GOLD, STORE)[:n_calls]
        job = ce.run_judge(M120, calls, store, tmp_path / "log.jsonl", httpx.MockTransport(handler))
        asyncio.run(job)
        return store

    go.seen, go.path, go.log = seen, tmp_path / "c.jsonl", tmp_path / "log.jsonl"
    return go


def test_429_waits_for_retry_after_then_continues(rig):
    limited = httpx.Response(429, headers={"retry-after": "500"}, json={"error": {"message": "x"}})
    store = rig([limited], 2)
    assert len(store.entries) == 2
    assert len(rig.seen) == 3  # one 429, then exactly one request per call
    assert rig.seen[1] - rig.seen[0] >= 500


def test_daily_quota_header_is_respected(rig):
    spent = {"x-ratelimit-remaining-requests": "0", "x-ratelimit-reset-requests": "2h0m1s"}
    rig([httpx.Response(200, headers=spent, json=_reply())], 2)
    assert rig.seen[1] - rig.seen[0] >= 7201


def test_requests_are_spaced(rig):
    rig([], 5)
    gaps = [b - a for a, b in zip(rig.seen, rig.seen[1:], strict=False)]
    assert min(gaps) >= ce.MIN_INTERVAL_S


def test_resume_does_not_redo_or_double_count(rig):
    rig([], 3)
    with rig.path.open("a", encoding="utf-8") as f:
        f.write('{"key": "cut sho')  # crash in the middle of a write
    store = rig([], 5)
    assert len(rig.seen) == 5
    assert len(store.entries) == len(cs.CallStore(rig.path).entries) == 5


def test_network_and_server_errors_are_retried_with_a_wait(rig):
    store = rig([httpx.ConnectError("down"), httpx.Response(503, json={})], 1)
    assert len(store.entries) == 1
    assert rig.seen[1] - rig.seen[0] >= 60


def test_invalid_replies_are_given_up_and_stay_given_up(rig):
    bad = httpx.Response(200, json=_reply(bad=True))
    assert rig([], 1, default=bad).entries == {}
    n = len(rig.seen)
    rig([], 1, default=bad)
    assert len(rig.seen) == n


def test_paid_plan_limits_stop_the_run(rig):
    paid = httpx.Response(200, headers={"x-ratelimit-limit-tokens": "250000"}, json=_reply())
    with pytest.raises(ce.StopRun):
        rig([paid], 2)
    assert len(rig.seen) == 1


def test_log_holds_no_secret(rig):
    rig([httpx.Response(200, headers={"x-groq-region": "z"}, json=_reply())], 1)
    text = rig.log.read_text(encoding="utf-8").lower()
    assert "authorization" not in text and "region" not in text


@pytest.mark.parametrize(
    ("text", "seconds"),
    [
        ("7.66s", 7.66),
        ("2m59.56s", 179.56),
        ("1h2m3s", 3723),
        ("120ms", 0.12),
        ("2", 2),
        (None, None),
    ],
)
def test_parse_duration(text, seconds):
    assert ce.parse_duration(text) == pytest.approx(seconds)


# ---------- analysis ----------


def _verdicts(rule):
    """rule(model, cond, repeat, order, item) -> candidate picked."""
    return {
        (m, c, r, o): {i: rule(m, c, r, o, i) for i in range(36)}
        for m in cs.JUDGES
        for c in cs.CONDITIONS
        for r in cs.REPEATS
        for o in cs.ORDERS
    }


def _gold(i):
    return GOLD[i]["gold_choice"].lower()


def _wrong(i):
    return "b" if _gold(i) == "a" else "a"


def test_analysis_recovers_a_planted_effect():
    def rule(m, c, r, o, i):
        return _wrong(i) if i in cs.HARD and c != "C2" else _gold(i)

    res = cs.analyse(_verdicts(rule), cs.october_verdicts(GOLD), GOLD)
    assert res["accuracy"][f"{M120}|C0"]["hard"]["k"] == 0
    assert res["accuracy"][f"{M120}|C2"]["hard"]["k"] == 7
    t = res["mcnemar_conditions"][f"{M120}|C0->C2"]
    assert t["hard"]["gained"] == list(cs.HARD) and t["hard"]["p_value"] == pytest.approx(2 / 2**7)
    assert t["other"]["gained"] == t["other"]["lost"] == []
    assert res["kappa"]["C2"]["kappa"] == 1.0
    assert res["stability"][f"{M120}|C0|ab"]["k"] == 0
    d = res["verdict_changes"]["condition_minus_judge"]["C2"]
    assert d["difference"] == pytest.approx(7 / 36)


def test_majority_and_stability():
    v = _verdicts(lambda m, c, r, o, i: "b" if (r == 3 and i < 4) else "a")
    assert set(cs.majority(v, M120, "C0").values()) == {"a"}
    res = cs.analyse(v, {}, GOLD)
    assert res["stability"][f"{M120}|C0|ab"]["items"] == [0, 1, 2, 3]


def test_ties_are_left_out_while_incomplete():
    v = _verdicts(lambda m, c, r, o, i: "a" if r == 1 else "b")
    for key in [k for k in v if k[2] == 3]:
        del v[key]
    assert cs.majority(v, M120, "C0") == {}
    cs.analyse(v, {}, GOLD)  # must not fail on partial data


def test_position_bias_direction():
    always_first = cs.position_bias(dict.fromkeys(range(8), "a"), dict.fromkeys(range(8), "b"))
    assert always_first["follows_first"] == 8 and always_first["prefer_first_rate"] == 1.0
    same_answer = cs.position_bias(dict.fromkeys(range(8), "a"), dict.fromkeys(range(8), "a"))
    assert same_answer["prefer_first_rate"] == 0.5 and same_answer["p_value"] == 1.0


def test_october_position_bias_favours_the_first_answer():
    october = cs.october_verdicts(GOLD)
    b = cs.position_bias(october[M120, "C0", 0, "ab"], october[M120, "C0", 0, "ba"])
    assert (b["follows_first"], b["follows_second"]) == (11, 1)


def _assert_close(got, want, path="results"):
    if isinstance(want, dict):
        assert got.keys() == want.keys(), path
        for k in want:
            _assert_close(got[k], want[k], f"{path}.{k}")
    elif isinstance(want, list):
        assert len(got) == len(want), path
        for i, (g, w) in enumerate(zip(got, want, strict=True)):
            _assert_close(g, w, f"{path}[{i}]")
    elif isinstance(want, float):
        assert got == pytest.approx(want, abs=1e-9), path
    else:
        assert got == want, path


def test_committed_results_match_the_replayed_cache():
    calls = [c for judge_calls in ce.all_calls().values() for c in judge_calls]
    entries = cs.CallStore(ce.CACHE_PATH).entries
    assert len(entries) == len(calls) == 1296
    res = cs.analyse(cs.collect(calls, entries), cs.october_verdicts(GOLD), GOLD)
    _assert_close(res, json.loads(ce.RESULTS_PATH.read_text(encoding="utf-8")))
