"""Context experiment runner: do judges change their verdict when shown the data?

    uv run python -m scripts.context_experiment --run      # start or resume (needs GROQ_API_KEY)
    uv run python -m scripts.context_experiment --status   # progress and days left (no API call)
    uv run python -m scripts.context_experiment --replay   # analysis from the cache (no key)

Built for Groq's free tier. Every reply is written to disk as it arrives, so the
run can be stopped at any time and resumed with the same command. Pace follows
the x-ratelimit-* headers; a 429 waits for its retry-after.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import re
import socket
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import httpx
from dotenv import load_dotenv

from eval.context_study import (
    CONDITIONS,
    JUDGES,
    REPO,
    CallStore,
    analyse,
    append_jsonl,
    collect,
    load_gold,
    load_store,
    october_verdicts,
    schedule,
)

CACHE_PATH = REPO / "results" / "context_cache.jsonl"
LOG_PATH = REPO / "results" / "context_run_log.jsonl"  # one line per HTTP request
RESULTS_PATH = REPO / "results" / "context_experiment.json"

MIN_INTERVAL_S = 6.5  # documented free tier: 10 requests/minute (not in the headers)
DOC_REQUESTS_PER_DAY = 100  # used by --status until a header has been seen
DOC_TOKENS_PER_DAY = 200_000  # not in the headers either
FREE_TIER_MAX_TPM = 30_000  # free tier is 8K, the paid plan 250K: above this, stop
TOKENS_NEEDED = 3_500  # wait for this much per-minute allowance before a call
MAX_FAILURES = 3  # invalid replies before a call is given up and reported missing
LOCK_PORT = 48_761  # held while running, so two runners never share the quota


class StopRun(Exception):
    """The run cannot continue without the user."""


def parse_duration(text: str | None) -> float | None:
    """Seconds in a Groq duration: '7.66s', '2m59.56s', '1h2m3s', '120ms' or '2'."""
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        pass
    parts = re.findall(r"([\d.]+)(ms|h|m|s|d)", text)
    unit = {"ms": 0.001, "s": 1, "m": 60, "h": 3600, "d": 86400}
    return sum(float(n) * unit[u] for n, u in parts) if parts else None


def as_int(text: str | None) -> int | None:
    try:
        return int(float(text)) if text is not None else None
    except ValueError:
        return None


async def sleep_until(deadline: float) -> None:
    """Sleep on the wall clock, so time the computer spends asleep counts."""
    while (left := deadline - time.time()) > 0:
        await asyncio.sleep(min(left, 30))


class Pacer:
    """Decides when the next request may go out, from the last response headers."""

    def __init__(self) -> None:
        self.next_at = 0.0
        self.stop: str | None = None

    def observe(self, status: int, headers: httpx.Headers) -> None:
        now = time.time()
        tpm = as_int(headers.get("x-ratelimit-limit-tokens"))
        if tpm is not None and tpm > FREE_TIER_MAX_TPM:
            # Not raised here: the Groq client turns exceptions from hooks into
            # connection errors. run_judge checks it after each call.
            self.stop = (
                f"This key has {tpm} tokens/minute, which looks like a paid Groq plan. "
                "Stopped so that nothing is billed."
            )
        waits = [MIN_INTERVAL_S]
        if status == 429:
            waits.append((parse_duration(headers.get("retry-after")) or 60.0) + 1.0)
        left = as_int(headers.get("x-ratelimit-remaining-tokens"))
        if left is not None and left < TOKENS_NEEDED:
            waits.append((parse_duration(headers.get("x-ratelimit-reset-tokens")) or 60.0) + 0.5)
        if as_int(headers.get("x-ratelimit-remaining-requests")) == 0:
            waits.append((parse_duration(headers.get("x-ratelimit-reset-requests")) or 3600) + 1.0)
        self.next_at = max(self.next_at, now + max(waits))


def build_agent(model: str, on_request, on_response, transport=None):
    """The published pairwise judge, over an HTTP client we can observe."""
    from groq import AsyncGroq
    from pydantic_ai.models.groq import GroqModel
    from pydantic_ai.providers.groq import GroqProvider

    from eval.judge import build_pairwise_judge

    client = AsyncGroq(
        max_retries=0,  # the SDK's own retries would spend quota behind the pacer
        http_client=httpx.AsyncClient(
            transport=transport,
            timeout=120,
            event_hooks={"request": [on_request], "response": [on_response]},
        ),
    )
    name = model.split(":", 1)[1]
    return build_pairwise_judge(GroqModel(name, provider=GroqProvider(groq_client=client)))


async def run_judge(model, calls, store: CallStore, log_path: Path, transport=None) -> None:
    from pydantic_ai.exceptions import ModelAPIError, ModelHTTPError, UnexpectedModelBehavior

    short = model.rsplit("/", 1)[1]
    pacer = Pacer()
    trace: list[dict] = []  # HTTP requests made by the current call
    current: list[str] = [""]
    failures = Counter(e["key"] for e in read_log(log_path) if e.get("event") == "invalid_reply")

    async def on_request(_request) -> None:
        # Also reached by pydantic-ai's retry after an invalid reply, so those
        # requests are paced like any other.
        if pacer.next_at - time.time() > 120:
            until = datetime.fromtimestamp(pacer.next_at)
            print(f"[{short}] quota used; waiting until {until:%a %H:%M}", flush=True)
        await sleep_until(pacer.next_at)

    async def on_response(response: httpx.Response) -> None:
        await response.aread()
        body = {}
        if response.status_code == 200:
            body = response.json()
        rec = {
            "event": "http",
            "time": datetime.now().astimezone().isoformat(timespec="seconds"),
            "model": model,
            "key": current[0],
            "status": response.status_code,
            "usage": {k: n for k, n in (body.get("usage") or {}).items() if k.endswith("_tokens")},
            "system_fingerprint": body.get("system_fingerprint"),
            "headers": {
                k: h
                for k, h in response.headers.items()
                if k.startswith("x-ratelimit-") or k == "retry-after"
            },
        }
        trace.append(rec)
        append_jsonl(log_path, rec)
        pacer.observe(response.status_code, response.headers)

    agent = build_agent(model, on_request, on_response, transport)
    todo = [c for c in calls if c.key not in store.entries and failures[c.key] < MAX_FAILURES]
    print(f"[{short}] {len(calls) - len(todo)}/{len(calls)} done or given up", flush=True)
    server_errors = 0
    while todo:
        if pacer.stop:
            raise StopRun(pacer.stop)
        call = todo.pop(0)
        current[0] = call.key
        trace.clear()
        try:
            reply = (await agent.run(call.prompt)).output
        except ModelHTTPError as e:
            if e.status_code in (401, 402, 403, 404):
                raise StopRun(f"Groq answered HTTP {e.status_code} for {short}.") from e
            if e.status_code == 429:
                todo.insert(0, call)  # the pacer already holds the retry-after
                continue
            if e.status_code >= 500:
                server_errors += 1
                pacer.next_at = time.time() + min(30 * 2**server_errors, 1800)
                todo.insert(0, call)
                continue
            error = f"HTTP {e.status_code}"
        except ModelAPIError:  # no connection, e.g. the network is down
            server_errors += 1
            pacer.next_at = time.time() + min(30 * 2**server_errors, 1800)
            todo.insert(0, call)
            continue
        except UnexpectedModelBehavior as e:
            error = type(e).__name__
        else:
            server_errors = 0
            store.add(
                call,
                reply.model_dump(mode="json"),
                time=trace[-1]["time"],
                requests=len(trace),
                usage=trace[-1]["usage"],
                system_fingerprint=trace[-1]["system_fingerprint"],
            )
            print(
                f"[{short}] {call.condition} r{call.repeat} {call.order} item {call.item:>2}: "
                f"{reply.choice}  ({len(todo)} left)",
                flush=True,
            )
            continue
        failures[call.key] += 1
        append_jsonl(log_path, {"event": "invalid_reply", "key": call.key, "error": error})
        if failures[call.key] < MAX_FAILURES:
            todo.append(call)  # try again later, not straight away
        print(f"[{short}] {call.condition} item {call.item}: {error}", flush=True)


def read_log(path: Path) -> list[dict]:
    out = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def all_calls() -> dict[str, list]:
    gold, store = load_gold(), load_store()
    return {m: schedule(m, gold, store) for m in JUDGES}


async def _run_all(plan, store, log_path) -> None:
    async with asyncio.TaskGroup() as tg:  # limits are per model, so run side by side
        for m, calls in plan.items():
            tg.create_task(run_judge(m, calls, store, log_path))


def cmd_run() -> None:
    load_dotenv()
    if not os.getenv("GROQ_API_KEY"):
        raise SystemExit("GROQ_API_KEY is not set in this terminal.")
    with socket.socket() as lock:
        try:
            lock.bind(("127.0.0.1", LOCK_PORT))
        except OSError:
            raise SystemExit("The experiment is already running in another process.") from None
        try:
            asyncio.run(_run_all(all_calls(), CallStore(CACHE_PATH), LOG_PATH))
        except* StopRun as group:
            raise SystemExit(f"STOPPED: {group.exceptions[0]}") from None
        except* KeyboardInterrupt:
            raise SystemExit("Stopped. Run the same command to resume.") from None
    cmd_status()


def cmd_status() -> None:
    done, log = CallStore(CACHE_PATH).entries, read_log(LOG_PATH)
    failures = Counter(e["key"] for e in log if e.get("event") == "invalid_reply")
    worst = 0.0
    for m, calls in all_calls().items():
        finished = [c for c in calls if c.key in done]
        given_up = [c for c in calls if c.key not in done and failures[c.key] >= MAX_FAILURES]
        left = len(calls) - len(finished) - len(given_up)
        http = [e for e in log if e.get("event") == "http" and e["model"] == m]
        limits = [e["headers"].get("x-ratelimit-limit-requests") for e in http]
        per_day = next((n for x in reversed(limits) if (n := as_int(x))), DOC_REQUESTS_PER_DAY)
        answered = [e for e in http if e["status"] == 200]
        tokens = sum(e["usage"].get("total_tokens", 0) for e in answered)
        n = max(len(finished), 1)
        requests_per_call = max(len(answered) / n, 1.0) if finished else 1.0
        tokens_per_call = tokens / n if finished else 1_333
        days = max(left * requests_per_call / per_day, left * tokens_per_call / DOC_TOKENS_PER_DAY)
        worst = max(worst, days)
        by_cond = Counter(c.condition for c in finished)
        detail = "  ".join(f"{c} {by_cond[c]}/216" for c in CONDITIONS)
        print(f"{m.rsplit('/', 1)[1]:<13} {len(finished):>3}/{len(calls)} done, {left} left")
        print(f"  {detail}")
        print(f"  {tokens_per_call:,.0f} tokens per call; limit {per_day} requests/day", end="")
        print(f"; {len(given_up)} given up" if given_up else "")
        if http:
            print(f"  last request {http[-1]['time']} (HTTP {http[-1]['status']})")
    print(f"Estimated days left: {math.ceil(worst) if worst else 0}")


def cmd_replay() -> None:
    gold = load_gold()
    entries = CallStore(CACHE_PATH).entries
    calls = [c for cs in all_calls().values() for c in cs]
    n = sum(c.key in entries for c in calls)
    if n == 0:
        raise SystemExit(f"No calls recorded yet in {CACHE_PATH}.")
    if n < len(calls):
        print(f"INCOMPLETE: {n}/{len(calls)} calls. Figures below are provisional.\n")
    res = analyse(collect(calls, entries), october_verdicts(gold), gold)
    with RESULTS_PATH.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(res, indent=2) + "\n")
    report(res)
    print(f"\nwrote {RESULTS_PATH}")


def _name(cell: str) -> str:
    return cell.replace("groq:openai/gpt-oss-", "").replace("|", " ")


def _pct(p: dict) -> str:
    if not p["n"]:
        return "-"
    return f"{p['k']}/{p['n']} [{p['ci'][0]:.2f}, {p['ci'][1]:.2f}]"


def report(res: dict) -> None:
    print("Accuracy, majority of repeats, original order (Wilson 95% CI)")
    cols = ("hard", "other_trivial", "other_subtle", "all")
    print(f"  {'':<10}" + "".join(f"{c:<21}" for c in cols))
    for cell, acc in res["accuracy"].items():
        print(f"  {_name(cell):<10}" + "".join(f"{_pct(acc[c]):<21}" for c in cols))
    print("\nMcNemar exact (gained/lost, p)")
    tests = {**res["mcnemar_conditions"]}
    tests |= {f"20b->120b|{c}": t for c, t in res["mcnemar_judges_20b_to_120b"].items()}
    for cell, by_group in tests.items():
        parts = [
            f"{g} +{len(t['gained'])}/-{len(t['lost'])} p={t['p_value']:.3f}"
            for g, t in by_group.items()
            if g in ("hard", "other", "all")
        ]
        print(f"  {_name(cell):<14}" + "   ".join(parts))
    print("\nCohen's kappa between judges")
    for c, k in res["kappa"].items():
        if k["n"]:
            print(f"  {c} {k['kappa']:.3f} [{k['ci'][0]:.3f}, {k['ci'][1]:.3f}] n={k['n']}")
    print("\nPosition bias (items that follow the first / second position)")
    rows = {**res["position_bias"], "October 120b C0": res["position_bias_october_120b"]}
    for cell, b in rows.items():
        if b["items"]:
            print(
                f"  {_name(cell):<16}{b['follows_first']}/{b['follows_second']}  "
                f"prefer-first {b['prefer_first_rate']:.2f}  p={b['p_value']:.3f}"
            )
    print("\nVerdict changes")
    for cell, x in res["verdict_changes"]["by_condition"].items():
        print(f"  {_name(cell):<14} all {_pct(x['all'])}   other 29: {_pct(x['other'])}")
    for c, x in res["verdict_changes"]["by_judge"].items():
        print(f"  120b vs 20b {c} {_pct(x)}")
    for key, label in (
        ("condition_minus_judge", "all 36"),
        ("condition_minus_judge_other", "other 29, post hoc"),
    ):
        for c, x in res["verdict_changes"][key].items():
            if x["n"]:
                print(
                    f"  C0->{c} vs judge swap ({label}): {x['changed_by_condition']:.3f} vs "
                    f"{x['changed_by_judge']:.3f}, difference {x['difference']:+.3f} "
                    f"[{x['difference_ci'][0]:+.3f}, {x['difference_ci'][1]:+.3f}]"
                )
    for cell, x in res["stability"].items():
        if x["n"]:
            print(f"  repeats {_name(cell):<11} {_pct(x)} items unstable")
    for m, x in res["drift_october_to_fresh_c0"].items():
        print(f"  October -> fresh C0 {_name(m)} {_pct(x)}")
    print("\nHard items (one mark per repeat: Y = matches gold)")
    for i, row in res["hard_items"].items():
        print(f"  {i:>3}  " + "  ".join(f"{_name(k)} {marks}" for k, marks in row.items()))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", action="store_true", help="start or resume the run")
    mode.add_argument("--status", action="store_true", help="show progress and days left")
    mode.add_argument("--replay", action="store_true", help="analyse the cached replies")
    args = parser.parse_args()
    if args.run:
        cmd_run()
    elif args.status:
        cmd_status()
    else:
        cmd_replay()


if __name__ == "__main__":
    main()
