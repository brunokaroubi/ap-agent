"""Item-level comparison of the July and October judge runs.

Reads the saved per-item verdicts of both runs (no model calls, no API key):
  results/judge_calibration_2026-07.json  (July: llama-3.3-70b-versatile + gpt-oss-20b)
  results/judge_calibration.json          (October: gpt-oss-120b + gpt-oss-20b)
and scores each verdict against data/qa_gold.json, which is unchanged since July.

Run:  uv run python -m scripts.compare_runs
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GOLD = ROOT / "data" / "qa_gold.json"
JULY = ROOT / "results" / "judge_calibration_2026-07.json"
OCTOBER = ROOT / "results" / "judge_calibration.json"
N_TRIVIAL = 26  # items 0-25 trivial, 26-35 subtle


def correct(verdicts: list[int], gold: list[str]) -> list[bool]:
    # Same rule as eval/harness.py: score 5 means the judge prefers candidate A.
    return [(v == 5) == (g == "A") for v, g in zip(verdicts, gold, strict=True)]


def main() -> None:
    gold_items = json.loads(GOLD.read_text(encoding="utf-8"))
    gold = [x["gold_choice"] for x in gold_items]
    july = json.loads(JULY.read_text(encoding="utf-8"))["raw_verdicts_per_judge"]
    october = json.loads(OCTOBER.read_text(encoding="utf-8"))["raw_verdicts_per_judge"]

    runs = {
        "Jul llama-3.3-70b": july["groq:llama-3.3-70b-versatile"],
        "Jul gpt-oss-20b": july["groq:openai/gpt-oss-20b"],
        "Oct gpt-oss-120b": october["groq:openai/gpt-oss-120b"],
        "Oct gpt-oss-20b": october["groq:openai/gpt-oss-20b"],
    }
    corr = {k: correct(v, gold) for k, v in runs.items()}

    print("Accuracy against gold")
    for k, c in corr.items():
        print(
            f"  {k:<20} trivial {sum(c[:N_TRIVIAL]):>2}/{N_TRIVIAL}   subtle {sum(c[N_TRIVIAL:]):>2}/{len(c) - N_TRIVIAL}"
        )

    print("\nSubtle items (Y = matches gold)")
    print("  item  " + "  ".join(f"{k:<18}" for k in corr))
    for i in range(N_TRIVIAL, len(gold)):
        marks = "  ".join(f"{'Y' if corr[k][i] else '.':<18}" for k in corr)
        print(f"  {i:>4}  {marks}  {gold_items[i]['question'][:60]}")

    same = [i for i in range(len(gold)) if runs["Jul gpt-oss-20b"][i] != runs["Oct gpt-oss-20b"][i]]
    print(
        f"\ngpt-oss-20b (same model, same prompt, temperature 0): verdict changed on "
        f"{len(same)}/{len(gold)} items between July and October: {same}"
    )

    o1, o2 = runs["Oct gpt-oss-120b"], runs["Oct gpt-oss-20b"]
    agree = [i for i in range(len(gold)) if o1[i] == o2[i]]
    against = [i for i in agree if not corr["Oct gpt-oss-120b"][i]]
    print(
        f"October judges agree on {len(agree)}/{len(gold)} items; "
        f"{len(against)} of those agreements go against the gold key: {against}"
    )

    never = [i for i in range(len(gold)) if not any(c[i] for c in corr.values())]
    print(f"Items missed by all four judge runs: {never}")


if __name__ == "__main__":
    main()
