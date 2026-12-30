"""Context experiment: the design (prompts, schedule), its cache, and the analysis.

Offline only: nothing here calls a model. The runner that does is
scripts/context_experiment.py. Design and hypotheses: results/report.md.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import stats

from eval.calibration import cohens_kappa
from eval.judge import _PairwiseJudgeReply
from eval.llm_cache import LLMCache

REPO = Path(__file__).resolve().parents[1]
GOLD_PATH = REPO / "data" / "qa_gold.json"
STORE_PATH = REPO / "data" / "vendor_store.json"
OCTOBER_CACHE = REPO / "results" / "llm_cache.json"

JUDGES = ("groq:openai/gpt-oss-120b", "groq:openai/gpt-oss-20b")
CONDITIONS = ("C0", "C1", "C2")
ORDERS = ("ab", "ba")
REPEATS = (1, 2, 3)
HARD = (14, 16, 18, 19, 20, 27, 29)
N_TRIVIAL = 26  # items 0-25 trivial, 26-35 subtle
N_BOOT = 2000

SCHEMA = (
    ("vendor_name", "string"),
    ("invoice_id", "string"),
    ("invoice_date", "date"),
    ("total", "decimal"),
    ("po_reference", "string or null"),
)


# ---------- Design: what each prompt contains ----------


def load_gold() -> list[dict]:
    return json.loads(GOLD_PATH.read_text(encoding="utf-8"))


def load_store() -> list[dict]:
    return json.loads(STORE_PATH.read_text(encoding="utf-8"))


def base_prompt(item: dict, order: str) -> str:
    """The published pairwise prompt (eval/judge.py), unchanged."""
    a, b = item["candidate_a"], item["candidate_b"]
    if order == "ba":
        a, b = b, a
    return f"Question:\n{item['question']}\n\nAnswer A:\n{a}\n\nAnswer B:\n{b}"


def schema_context() -> str:
    fields = "\n".join(f"- {name}: {kind}" for name, kind in SCHEMA)
    return (
        "Fields available in the vendor store (one record per invoice; "
        f"names and types only, values not shown):\n{fields}"
    )


def select_records(question: str, store: list[dict]) -> tuple[list[dict], str]:
    """Records shown in C2, chosen from the question alone (never the answers)."""
    vendors = [v for v in dict.fromkeys(r["vendor_name"] for r in store) if v in question]
    if not vendors:
        ids = set(re.findall(r"INV-\d{5}", question))
        vendors = list(dict.fromkeys(r["vendor_name"] for r in store if r["invoice_id"] in ids))
    if not vendors:
        return store, f"all {len(store)} records in the store"
    rows = [r for r in store if r["vendor_name"] in vendors]
    return rows, f"all {len(rows)} records for {', '.join(vendors)}"


def records_context(question: str, store: list[dict]) -> str:
    rows, scope = select_records(question, store)
    names = [name for name, _ in SCHEMA]
    lines = [",".join(names)]
    lines += [",".join("" if r[n] is None else str(r[n]) for n in names) for r in rows]
    return f"Vendor store records (CSV, one row per invoice; {scope}):\n" + "\n".join(lines)


def build_prompt(condition: str, item: dict, order: str, store: list[dict]) -> str:
    base = base_prompt(item, order)
    if condition == "C0":
        return base
    if condition == "C1":
        return f"{schema_context()}\n\n{base}"
    if condition == "C2":
        return f"{records_context(item['question'], store)}\n\n{base}"
    raise ValueError(f"unknown condition: {condition!r}")


@dataclass(frozen=True)
class Call:
    model: str
    condition: str
    repeat: int
    order: str
    item: int
    prompt: str

    @property
    def run_id(self) -> str:
        return f"context-2026-12/r{self.repeat}"

    @property
    def key(self) -> str:
        return LLMCache._key(self.model, _PairwiseJudgeReply, self.prompt, self.run_id)


def schedule(model: str, gold: list[dict], store: list[dict]) -> list[Call]:
    """All calls for one judge, most informative first: C1/C2 repeat 1, then the
    C0 repeats, then C1/C2 repeats 2-3. Original order before swapped."""
    blocks = [(("C1", "C2"), 1)]
    blocks += [(("C0",), r) for r in REPEATS]
    blocks += [(("C1", "C2"), r) for r in REPEATS[1:]]
    return [
        Call(model, cond, rep, order, i, build_prompt(cond, item, order, store))
        for conds, rep in blocks
        for order in ORDERS
        for i, item in enumerate(gold)
        for cond in conds
    ]


# ---------- Cache: one JSON line per completed call ----------


class CallStore:
    """Append-only JSONL cache. Each reply is flushed to disk on arrival, so a
    stopped run loses nothing; a line cut short by a crash is ignored."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.entries: dict[str, dict] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    entry = json.loads(line)
                except json.JSONDecodeError:
                    continue
                self.entries.setdefault(entry["key"], entry)

    def add(self, call: Call, output: dict, **meta) -> None:
        if call.key in self.entries:
            return
        entry = {
            "key": call.key,
            "model": call.model,
            "output_type": _PairwiseJudgeReply.__name__,
            "run_id": call.run_id,
            "condition": call.condition,
            "repeat": call.repeat,
            "order": call.order,
            "item": call.item,
            "prompt": call.prompt,
            "output": output,
            **meta,
        }
        append_jsonl(self.path, entry)
        self.entries[call.key] = entry


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cut_short = False
    if path.exists() and path.stat().st_size:
        with path.open("rb") as f:
            f.seek(-1, 2)
            cut_short = f.read(1) != b"\n"
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(("\n" if cut_short else "") + json.dumps(record, sort_keys=True) + "\n")
        f.flush()


# ---------- Analysis ----------

Verdicts = dict[tuple[str, str, int, str], dict[int, str]]
"""(model, condition, repeat, order) -> item -> candidate picked, 'a' or 'b'."""


def picked_candidate(choice: str, order: str) -> str:
    """Translate the position picked (A/B) into the candidate picked (a/b)."""
    return "a" if (choice == "A") == (order == "ab") else "b"


def collect(calls: Iterable[Call], entries: dict[str, dict]) -> Verdicts:
    out: Verdicts = {}
    for c in calls:
        entry = entries.get(c.key)
        if entry is not None:
            cell = out.setdefault((c.model, c.condition, c.repeat, c.order), {})
            cell[c.item] = picked_candidate(entry["output"]["choice"], c.order)
    return out


def october_verdicts(gold: list[dict]) -> Verdicts:
    """The published October C0 run, as repeat 0. Only gpt-oss-120b was swapped."""
    data = json.loads(OCTOBER_CACHE.read_text(encoding="utf-8"))
    out: Verdicts = {}
    for m in JUDGES:
        for order in ORDERS:
            for i, item in enumerate(gold):
                key = LLMCache._key(m, _PairwiseJudgeReply, base_prompt(item, order))
                if key in data:
                    pick = picked_candidate(data[key]["output"]["choice"], order)
                    out.setdefault((m, "C0", 0, order), {})[i] = pick
    return out


def majority(v: Verdicts, model: str, cond: str, order: str = "ab") -> dict[int, str]:
    """Majority pick per item over the available repeats; ties are left out."""
    votes: dict[int, list[str]] = {}
    for r in REPEATS:
        for i, pick in v.get((model, cond, r, order), {}).items():
            votes.setdefault(i, []).append(pick)
    return {
        i: max("ab", key=p.count) for i, p in sorted(votes.items()) if 2 * p.count("a") != len(p)
    }


def proportion(k: int, n: int) -> dict:
    if n == 0:
        return {"k": 0, "n": 0, "rate": None, "ci": None}
    ci = stats.binomtest(k, n).proportion_ci(confidence_level=0.95, method="wilson")
    return {"k": k, "n": n, "rate": k / n, "ci": [float(ci.low), float(ci.high)]}


def mcnemar(x: dict[int, bool], y: dict[int, bool], items: Iterable[int]) -> dict:
    """Exact McNemar test on items scored under both x and y."""
    common = [i for i in items if i in x and i in y]
    gained = [i for i in common if y[i] and not x[i]]
    lost = [i for i in common if x[i] and not y[i]]
    n = len(gained) + len(lost)
    p = float(stats.binomtest(len(gained), n).pvalue) if n else 1.0
    return {"n": len(common), "gained": gained, "lost": lost, "p_value": p}


def changed(x: dict[int, str], y: dict[int, str]) -> dict:
    common = [i for i in x if i in y]
    items = [i for i in common if x[i] != y[i]]
    return {**proportion(len(items), len(common)), "items": items}


def bootstrap_ci(fn, *arrays, seed: int = 0) -> list[float] | None:
    n = len(arrays[0])
    if n == 0:
        return None
    rng = np.random.default_rng(seed)
    arrs = [np.asarray(a) for a in arrays]
    draws = [fn(*(a[idx] for a in arrs)) for idx in rng.integers(0, n, size=(N_BOOT, n))]
    return [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))]


def position_bias(ab: dict[int, str], ba: dict[int, str]) -> dict:
    """Order sensitivity. In the original order candidate a is listed first, in
    the swapped order b is. An item picked (a, b) follows the first position in
    both orders, (b, a) the second; (a, a) and (b, b) ignore position."""
    common = [i for i in ab if i in ba]
    first = sum(ab[i] == "a" and ba[i] == "b" for i in common)
    second = sum(ab[i] == "b" and ba[i] == "a" for i in common)
    n = first + second
    picks_first = sum(ab[i] == "a" for i in common) + sum(ba[i] == "b" for i in common)
    return {
        "items": len(common),
        "follows_first": first,
        "follows_second": second,
        "prefer_first_rate": picks_first / (2 * len(common)) if common else None,
        "p_value": float(stats.binomtest(first, n).pvalue) if n else 1.0,
    }


def groups(n_items: int) -> dict[str, list[int]]:
    rest = [i for i in range(n_items) if i not in HARD]
    return {
        "hard": list(HARD),
        "other_trivial": [i for i in rest if i < N_TRIVIAL],
        "other_subtle": [i for i in rest if i >= N_TRIVIAL],
        "other": rest,
        "all": list(range(n_items)),
    }


def _score(verdict: dict[int, str], gold: list[dict]) -> dict[int, bool]:
    return {i: pick == gold[i]["gold_choice"].lower() for i, pick in verdict.items()}


def _stability(v: Verdicts, model: str, cond: str, order: str) -> dict:
    runs = [v.get((model, cond, r, order), {}) for r in REPEATS]
    complete = [i for i in runs[0] if all(i in r for r in runs)]
    moved = [i for i in complete if len({r[i] for r in runs}) > 1]
    pairs = [(0, 1), (0, 2), (1, 2)]
    flips = sum(runs[a][i] != runs[b][i] for i in complete for a, b in pairs)
    rate = flips / (len(pairs) * len(complete)) if complete else None
    return {**proportion(len(moved), len(complete)), "items": moved, "pairwise_change_rate": rate}


def _condition_vs_judge(maj: dict, j1: str, j2: str, cond: str) -> dict:
    """Verdict changes C0 -> cond (mean over judges) minus judge-to-judge changes
    (mean over C0 and cond), on items available in all four cells."""
    cells = [maj[j1, "C0"], maj[j1, cond], maj[j2, "C0"], maj[j2, cond]]
    items = [i for i in cells[0] if all(i in c for c in cells)]
    a0, a1, b0, b1 = (np.array([c[i] for i in items]) for c in cells)
    if not items:
        return {"n": 0}
    by_condition = ((a0 != a1).astype(float) + (b0 != b1)) / 2
    by_judge = ((a0 != b0).astype(float) + (a1 != b1)) / 2
    diff = by_condition - by_judge
    return {
        "n": len(items),
        "changed_by_condition": float(by_condition.mean()),
        "changed_by_judge": float(by_judge.mean()),
        "difference": float(diff.mean()),
        "difference_ci": bootstrap_ci(np.mean, diff),
    }


def analyse(v: Verdicts, october: Verdicts, gold: list[dict]) -> dict:
    grp = groups(len(gold))
    j1, j2 = JUDGES
    maj = {(m, c): majority(v, m, c) for m in JUDGES for c in CONDITIONS}
    swapped = {(m, c): majority(v, m, c, "ba") for m in JUDGES for c in CONDITIONS}
    ok = {k: _score(x, gold) for k, x in maj.items()}
    out: dict = {
        "calls": {
            f"{m}|{c}": sum(len(v.get((m, c, r, o), {})) for r in REPEATS for o in ORDERS)
            for m in JUDGES
            for c in CONDITIONS
        }
    }

    out["accuracy"] = {
        f"{m}|{c}": {
            g: proportion(
                sum(ok[m, c][i] for i in items if i in ok[m, c]), sum(i in ok[m, c] for i in items)
            )
            for g, items in grp.items()
        }
        for m in JUDGES
        for c in CONDITIONS
    }

    # Secondary: every verdict, both orders and all repeats, averaged per item.
    both: dict = {}
    for m in JUDGES:
        for c in CONDITIONS:
            hits: dict[int, list[bool]] = {}
            for r in REPEATS:
                for o in ORDERS:
                    for i, good in _score(v.get((m, c, r, o), {}), gold).items():
                        hits.setdefault(i, []).append(good)
            both[f"{m}|{c}"] = {}
            for g, items in grp.items():
                means = [float(np.mean(hits[i])) for i in items if i in hits]
                rate = float(np.mean(means)) if means else None
                both[f"{m}|{c}"][g] = {"rate": rate, "ci": bootstrap_ci(np.mean, means)}
    out["accuracy_both_orders"] = both

    out["mcnemar_conditions"] = {
        f"{m}|{c0}->{c1}": {g: mcnemar(ok[m, c0], ok[m, c1], items) for g, items in grp.items()}
        for m in JUDGES
        for c0, c1 in (("C0", "C1"), ("C0", "C2"), ("C1", "C2"))
    }
    out["mcnemar_judges_20b_to_120b"] = {
        c: {g: mcnemar(ok[j2, c], ok[j1, c], items) for g, items in grp.items()} for c in CONDITIONS
    }

    out["kappa"] = {}
    for c in CONDITIONS:
        common = [i for i in maj[j1, c] if i in maj[j2, c]]
        x, y = [maj[j1, c][i] for i in common], [maj[j2, c][i] for i in common]
        out["kappa"][c] = {
            "n": len(common),
            "kappa": cohens_kappa(x, y) if common else None,
            "ci": bootstrap_ci(cohens_kappa, x, y),
        }

    out["position_bias"] = {
        f"{m}|{c}": position_bias(maj[m, c], swapped[m, c]) for m in JUDGES for c in CONDITIONS
    }
    out["position_bias_october_120b"] = position_bias(
        october.get((j1, "C0", 0, "ab"), {}), october.get((j1, "C0", 0, "ba"), {})
    )
    out["stability"] = {
        f"{m}|{c}|{o}": _stability(v, m, c, o) for m in JUDGES for c in CONDITIONS for o in ORDERS
    }
    out["drift_october_to_fresh_c0"] = {
        m: changed(october.get((m, "C0", 0, "ab"), {}), maj[m, "C0"]) for m in JUDGES
    }

    out["verdict_changes"] = {
        "by_condition": {
            f"{m}|C0->{c}": {
                "all": changed(maj[m, "C0"], maj[m, c]),
                "other": changed(
                    {i: p for i, p in maj[m, "C0"].items() if i not in HARD}, maj[m, c]
                ),
            }
            for m in JUDGES
            for c in ("C1", "C2")
        },
        "by_judge": {c: changed(maj[j1, c], maj[j2, c]) for c in CONDITIONS},
        "condition_minus_judge": {c: _condition_vs_judge(maj, j1, j2, c) for c in ("C1", "C2")},
        # Post hoc: both judges missed every hard item, so at baseline those can only
        # change with the condition. Same comparison without them.
        "condition_minus_judge_other": {
            c: _condition_vs_judge(
                {k: {i: p for i, p in x.items() if i not in HARD} for k, x in maj.items()},
                j1,
                j2,
                c,
            )
            for c in ("C1", "C2")
        },
    }

    out["hard_items"] = {
        str(i): {
            f"{m}|{c}": "".join(
                {None: "-", True: "Y", False: "."}[
                    None
                    if (p := v.get((m, c, r, "ab"), {}).get(i)) is None
                    else p == gold[i]["gold_choice"].lower()
                ]
                for r in REPEATS
            )
            for m in JUDGES
            for c in CONDITIONS
        }
        for i in HARD
    }
    return out
