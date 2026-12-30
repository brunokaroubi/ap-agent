"""Tests for the deterministic answer checks. No API calls."""

from __future__ import annotations

import json
from datetime import timedelta

import pytest

from eval import code_checks as cc
from eval.context_study import load_gold
from scripts import code_checks as script

GOLD = load_gold()
FACTS = cc.Facts.load()
VENDORS = list(FACTS.by_vendor)


def _route(question, a, b):
    return cc.run_checks({"question": question, "candidate_a": a, "candidate_b": b}, FACTS)


# ---------- the checks never see the key, and do not depend on the order ----------


@pytest.mark.parametrize("i", range(len(GOLD)))
def test_key_is_not_needed_and_order_does_not_matter(i):
    item = {k: v for k, v in GOLD[i].items() if k != "gold_choice"}
    out = cc.run_checks(item, FACTS)
    swapped = {**item, "candidate_a": item["candidate_b"], "candidate_b": item["candidate_a"]}
    back = cc.run_checks(swapped, FACTS)
    assert back.route == out.route
    assert back.pick == {"A": "B", "B": "A", None: None}[out.pick]


# ---------- same checks on vendors and invoices outside the gold set ----------


@pytest.mark.parametrize("vendor", VENDORS)
def test_vendor_facts_for_every_vendor(vendor):
    records = FACTS.by_vendor[vendor]
    total, n, last = FACTS.total(vendor), len(records), records[-1].invoice_date
    right_wrong = {
        f"How much did I spend on {vendor} in total?": (
            f"You spent ${total:,} on {vendor} across {n} invoices.",
            f"You spent ${total + 1:,} on {vendor}.",
        ),
        f"How many invoices do I have from {vendor}?": (
            f"You have {n} invoices from {vendor}.",
            f"You have {n - 1} invoices from {vendor}.",
        ),
        f"When was the most recent invoice from {vendor}?": (
            f"The most recent invoice from {vendor} was on {last}.",
            f"The most recent invoice from {vendor} was on {last - timedelta(days=1)}.",
        ),
    }
    for question, (right, wrong) in right_wrong.items():
        assert _route(question, right, wrong).pick == "A"
        assert _route(question, wrong, right).pick == "B"


def test_no_data_is_wrong_when_the_store_has_the_vendor():
    vendor = VENDORS[0]
    out = _route(
        f"How much have I spent with {vendor}?",
        f"I don't see any invoices from {vendor} in the vendor store.",
        f"You spent ${FACTS.total(vendor):,} on {vendor}.",
    )
    assert out.pick == "B"


def test_two_right_answers_go_to_a_judge_and_two_wrong_ones_to_review():
    v = VENDORS[0]
    question, right = f"Summarize my spending on {v}.", f"${FACTS.total(v):,}."
    assert _route(question, right, f"You spent {right}").route == "judge"
    assert _route(question, "$1.00.", "$2.00.").route == "review"
    assert _route("Is this vendor nice?", "Yes.", "No.").route == "judge"


def test_monthly_change():
    assert cc.monthly_change([100, 110, 121]) == pytest.approx(0.10)
    assert cc.monthly_change([100, 100, 100]) == pytest.approx(0.0)


# ---------- invoices as received ----------


def test_parsed_invoices_match_the_extraction_gold():
    truth = json.loads((cc.REPO / "data" / "ground_truth.json").read_text(encoding="utf-8"))
    assert len(FACTS.invoices) == len(truth["extraction"]) == 60
    for item in truth["extraction"]:
        want = cc.Invoice.model_validate(item["gold"])
        got = FACTS.invoices[want.invoice_id]
        for name in ("vendor_name", "invoice_date", "po_reference", "subtotal", "tax", "total"):
            assert getattr(got, name) == getattr(want, name), (want.invoice_id, name)


# ---------- committed results ----------


def test_committed_results_are_reproduced():
    committed = json.loads(script.RESULTS_PATH.read_text(encoding="utf-8"))
    assert json.loads(json.dumps(script.analyse())) == committed
    assert sorted(sum(committed["routes"].values(), [])) == list(range(36))
