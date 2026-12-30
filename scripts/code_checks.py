"""How many of the 36 Q&A items need a judge at all? Offline, no API key.

    uv run python -m scripts.code_checks

Routes every item with eval/code_checks.py, then compares the result with the gold
key and with the judges' cached verdicts from the context experiment. Writes
results/code_checks.json.
"""

from __future__ import annotations

import json
from collections import Counter

from eval.code_checks import REPO, Facts, run_checks
from eval.context_study import (
    CONDITIONS,
    HARD,
    JUDGES,
    CallStore,
    collect,
    load_gold,
    load_store,
    majority,
    schedule,
)

CONTEXT_CACHE = REPO / "results" / "context_cache.jsonl"
RESULTS_PATH = REPO / "results" / "code_checks.json"


def judge_picks(gold: list[dict]) -> dict[str, dict[int, str]]:
    """Majority verdict (A/B) per judge and condition, original order."""
    store, entries = load_store(), CallStore(CONTEXT_CACHE).entries
    out = {}
    for m in JUDGES:
        verdicts = collect(schedule(m, gold, store), entries)
        for c in CONDITIONS:
            picks = majority(verdicts, m, c)
            out[f"{m}|{c}"] = {i: p.upper() for i, p in picks.items()}
    return out


def analyse() -> dict:
    gold, facts = load_gold(), Facts.load()
    outcomes = [run_checks(item, facts) for item in gold]
    routes = {r: [i for i, o in enumerate(outcomes) if o.route == r] for r in ("code", "judge")}
    routes["review"] = [i for i, o in enumerate(outcomes) if o.route == "review"]
    key = {i: item["gold_choice"] for i, item in enumerate(gold)}
    code = routes["code"]
    by_code = {i: outcomes[i].pick for i in code}

    def correct(picks: dict[int, str], items: list[int]) -> int:
        return sum(picks[i] == key[i] for i in items)

    judges = {}
    for cell, picks in judge_picks(gold).items():
        judges[cell] = {
            "code_items": correct(picks, code),
            "judge_items": correct(picks, routes["judge"]),
            "all_items": correct(picks, list(key)),
            # Code where it decides, this judge everywhere else.
            "code_then_judge": correct({**picks, **by_code}, list(key)),
        }
    return {
        "routes": routes,
        "code_by_source": dict(Counter(outcomes[i].source for i in code)),
        "code_matches_key": correct(by_code, code),
        "code_disagrees_with_key": [i for i in code if by_code[i] != key[i]],
        "hard_items_decided_by_code": [i for i in HARD if i in by_code],
        "n_code": len(code),
        "judges_correct": judges,
        "items": [
            {
                "item": i,
                "question": gold[i]["question"],
                "check": o.check,
                "source": o.source,
                "passes": list(o.passes) if o.passes else None,
                "route": o.route,
                "pick": o.pick,
                "key": key[i],
                "evidence": o.evidence,
            }
            for i, o in enumerate(outcomes)
        ],
    }


def main() -> None:
    res = analyse()
    with RESULTS_PATH.open("w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(res, indent=2) + "\n")
    for x in res["items"]:
        verdict = f"{x['pick']} (key {x['key']})" if x["pick"] else f"-> {x['route']}"
        print(f"{x['item']:>3}  {x['check'] or 'no check':<18}{verdict:<11} {x['evidence']}")
    n = len(res["items"])
    for route, items in res["routes"].items():
        print(f"\n{route}: {len(items)}/{n}  {items}", end="")
    print(f"\n\ncode by source: {res['code_by_source']}")
    print(f"code matches the key: {res['code_matches_key']}/{res['n_code']}")
    print(f"disagrees on: {res['code_disagrees_with_key']}")
    print(f"\n{'correct':<10}{'code items':>12}{'judge items':>13}{'all':>6}{'code+judge':>12}")
    for cell, x in res["judges_correct"].items():
        name = cell.replace("groq:openai/gpt-oss-", "").replace("|", " ")
        print(
            f"{name:<10}{x['code_items']:>12}{x['judge_items']:>13}{x['all_items']:>6}"
            f"{x['code_then_judge']:>12}"
        )
    print(f"\nwrote {RESULTS_PATH}")


if __name__ == "__main__":
    main()
