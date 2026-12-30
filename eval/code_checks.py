"""Which Q&A items need a judge at all? Deterministic checks of candidate answers.

Each check applies the same test to both answers. It uses the vendor store, the
invoices as received (data/invoices) and the existing anomaly rules, and never
the gold key or the injected-anomaly labels. The route follows from the outcome:

    exactly one answer passes   -> "code"    the check decides
    both pass, or no check fits -> "judge"   the difference is not factual
    neither passes              -> "review"  no candidate is right
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from pathlib import Path

import numpy as np
from pydantic import TypeAdapter

from src.schemas import AnomalyCategory, Invoice, VendorRecord
from src.store import VendorStore
from src.tools import flag_anomaly_rules

REPO = Path(__file__).resolve().parents[1]
STORE_PATH = REPO / "data" / "vendor_store.json"
INVOICE_DIR = REPO / "data" / "invoices"

STABLE_MONTHLY_CHANGE = 0.05  # "roughly stable": fitted change within 5% a month
TREND_TOLERANCE = 0.05  # a stated monthly rate may be off by 5 percentage points

CATEGORY_PHRASES = {
    "duplicate": AnomalyCategory.DUPLICATE,
    "amount outlier": AnomalyCategory.AMOUNT_OUTLIER,
    "off-cadence": AnomalyCategory.OFF_CADENCE,
    "missing a PO": AnomalyCategory.MISSING_PO,
    "unknown vendor": AnomalyCategory.UNKNOWN_VENDOR,
}

# Question wording -> information it needs that no field of the store holds.
MISSING_FIELDS = (
    (r"\b(?:un)?paid\b|\bpay(?:ment)?\b", "payment status or date"),
    (r"percentage of my vendor spending went to", "vendor category"),
    (r"\bbest price\b", "comparable unit prices"),
    (r"\binflation\b", "external price index"),
)


@dataclass(frozen=True)
class Outcome:
    check: str | None  # None: no check fits the question
    source: str | None  # "store" or "store + invoices + rules"
    passes: tuple[bool, bool] | None  # candidate a, candidate b
    route: str  # "code", "judge" or "review"
    pick: str | None  # "A" or "B" when route == "code"
    evidence: str = ""


class Facts:
    """Everything a check may look at."""

    def __init__(self, records: list[VendorRecord], invoices: dict[str, Invoice]) -> None:
        self.store = VendorStore(records=records)
        self.invoices = invoices
        self.by_vendor: dict[str, list[VendorRecord]] = defaultdict(list)
        for r in sorted(records, key=lambda r: r.invoice_date):
            self.by_vendor[r.vendor_name].append(r)

    @classmethod
    def load(cls) -> Facts:
        records = TypeAdapter(list[VendorRecord]).validate_json(
            STORE_PATH.read_text(encoding="utf-8")
        )
        texts = (p.read_text(encoding="utf-8") for p in sorted(INVOICE_DIR.glob("*.txt")))
        return cls(records, {inv.invoice_id: inv for inv in map(parse_invoice, texts)})

    def total(self, vendor: str) -> Decimal:
        return sum((r.total for r in self.by_vendor[vendor]), start=Decimal("0"))

    def vendor_in(self, text: str) -> str | None:
        return next((v for v in self.by_vendor if v in text), None)

    def monthly_totals(self) -> dict[str, Decimal]:
        out: dict[str, Decimal] = defaultdict(Decimal)
        for r in self.store.records:
            out[f"{r.invoice_date:%Y-%m}"] += r.total
        return dict(sorted(out.items()))

    def flags(self, invoice_id: str) -> set[AnomalyCategory]:
        report = flag_anomaly_rules(self.invoices[invoice_id], self.store)
        return {a.category for a in report.anomalies}


def parse_invoice(text: str) -> Invoice:
    """Header and totals of an invoice as received; line items are not needed."""

    def field(pattern: str) -> str | None:
        m = re.search(pattern, text, flags=re.MULTILINE)
        return m.group(1).strip() if m else None

    def money(label: str) -> Decimal:
        return Decimal(field(rf"^{label}:\s+([\d,.]+)").replace(",", ""))

    return Invoice(
        invoice_id=field(r"^INVOICE (\S+)"),
        vendor_name=field(r"^From: (.+)$"),
        invoice_date=field(r"^Invoice date: (\S+)"),
        po_reference=field(r"^PO: (\S+)"),
        subtotal=money("Subtotal"),
        tax=money("Tax"),
        total=money("TOTAL"),
    )


# ---------- Reading claims out of an answer ----------


def amounts(text: str) -> list[Decimal]:
    return [Decimal(m.replace(",", "")) for m in re.findall(r"\$([\d,]+\.\d{2})", text)]


def counts(text: str) -> list[int]:
    return [int(m) for m in re.findall(r"\b(\d+) invoices\b", text)]


def dates(text: str) -> list[date]:
    return [date.fromisoformat(m) for m in re.findall(r"\b\d{4}-\d{2}-\d{2}\b", text)]


def says_no_data(text: str) -> bool:
    return bool(re.search(r"\bI (?:don't (?:have|see)|have [\w ]+ but not)\b", text))


def vendor_facts_hold(text: str, vendor: str, facts: Facts) -> bool:
    """Every amount, invoice count and date stated about the vendor is true."""
    records = facts.by_vendor[vendor]
    total = facts.total(vendor)
    mean = (total / len(records)).quantize(Decimal("0.01"))
    return (
        all(x in (total, mean) for x in amounts(text))
        and all(n == len(records) for n in counts(text))
        and all(d in (records[0].invoice_date, records[-1].invoice_date) for d in dates(text))
    )


# ---------- Checks: question -> test applied to each answer ----------

Test = Callable[[str], bool]
Check = Callable[[str, Facts], tuple[Test, str] | None]


def check_vendor_spend(question: str, facts: Facts) -> tuple[Test, str] | None:
    m = re.match(r"How much (?:did|have) I spen[dt] (?:on|with) (.+?)(?: in total)?\?$", question)
    if not m:
        return None
    vendor = m.group(1)
    if vendor not in facts.by_vendor:
        return lambda t: says_no_data(t) and not amounts(t), f"{vendor}: no record in the store"
    total = facts.total(vendor)
    return (
        lambda t: total in amounts(t) and vendor_facts_hold(t, vendor, facts),
        f"{vendor}: total ${total:,}",
    )


def check_invoice_count(question: str, facts: Facts) -> tuple[Test, str] | None:
    vendor = facts.vendor_in(question)
    if not vendor or not question.startswith("How many invoices do I have from"):
        return None
    n = len(facts.by_vendor[vendor])
    return lambda t: counts(t) == [n], f"{vendor}: {n} invoices"


def check_latest_invoice(question: str, facts: Facts) -> tuple[Test, str] | None:
    vendor = facts.vendor_in(question)
    if not vendor or not question.startswith("When was the most recent invoice from"):
        return None
    last = facts.by_vendor[vendor][-1].invoice_date
    return lambda t: dates(t) == [last], f"{vendor}: latest invoice {last}"


def check_top_vendor(question: str, facts: Facts) -> tuple[Test, str] | None:
    if question != "Which vendor did I spend the most on overall?":
        return None
    top = max(facts.by_vendor, key=facts.total)
    return (
        lambda t: facts.vendor_in(t) == top and vendor_facts_hold(t, top, facts),
        f"{top}: ${facts.total(top):,}",
    )


def check_year(question: str, facts: Facts) -> tuple[Test, str] | None:
    m = re.search(r"spending like in (\d{4})\?", question)
    if not m or any(r.invoice_date.year == int(m.group(1)) for r in facts.store.records):
        return None
    return says_no_data, f"no invoice dated {m.group(1)}"


def check_missing_field(question: str, facts: Facts) -> tuple[Test, str] | None:
    vendor = facts.vendor_in(question)
    for pattern, needed in MISSING_FIELDS:
        if re.search(pattern, question, flags=re.IGNORECASE):
            return (
                lambda t: says_no_data(t) and (not vendor or vendor_facts_hold(t, vendor, facts)),
                f"the store has no {needed}",
            )
    return None


def monthly_change(totals: list[float]) -> float:
    """Fitted proportional change per month (log-linear)."""
    slope = np.polyfit(range(len(totals)), np.log(totals), 1)[0]
    return float(np.exp(slope) - 1)


def check_monthly_trend(question: str, facts: Facts) -> tuple[Test, str] | None:
    if "monthly vendor spend increasing or decreasing" not in question:
        return None
    change = monthly_change([float(x) for x in facts.monthly_totals().values()])

    def test(text: str) -> bool:
        m = re.search(r"(increasing|decreasing) by about (\d+)%", text)
        if m:
            stated = int(m.group(2)) / 100 * (1 if m.group(1) == "increasing" else -1)
            return stated * change > 0 and abs(stated - change) <= TREND_TOLERANCE
        return "stable" in text and abs(change) <= STABLE_MONTHLY_CHANGE

    return test, f"fitted change {change:+.0%} a month"


def check_summary(question: str, facts: Facts) -> tuple[Test, str] | None:
    vendor = facts.vendor_in(question)
    if not vendor or not re.search(r"\bsummar(?:ize|y)\b", question, flags=re.IGNORECASE):
        return None
    return (
        lambda t: facts.total(vendor) in amounts(t) and vendor_facts_hold(t, vendor, facts),
        f"{vendor}: stated figures against the store",
    )


def check_flag(question: str, facts: Facts) -> tuple[Test, str] | None:
    m = re.match(r"(?:Is|Was) invoice (INV-\d{5})\b.*\bflagged as anomalous", question)
    if not m or m.group(1) not in facts.invoices:
        return None
    flags = facts.flags(m.group(1))

    def test(text: str) -> bool:
        if text.startswith("No"):
            return not flags
        return any(c in flags for phrase, c in CATEGORY_PHRASES.items() if phrase in text)

    return test, f"{m.group(1)}: {', '.join(sorted(c.value for c in flags)) or 'no rule fires'}"


STORE = "store"
RULES = "store + invoices + rules"
CHECKS: tuple[tuple[str, str, Check], ...] = (
    ("vendor_spend", STORE, check_vendor_spend),
    ("invoice_count", STORE, check_invoice_count),
    ("latest_invoice", STORE, check_latest_invoice),
    ("top_vendor", STORE, check_top_vendor),
    ("year_without_data", STORE, check_year),
    ("missing_field", STORE, check_missing_field),
    ("monthly_trend", STORE, check_monthly_trend),
    ("summary_facts", STORE, check_summary),
    ("anomaly_flag", RULES, check_flag),
)


def run_checks(item: dict, facts: Facts) -> Outcome:
    """Route one item. Reads the question and both answers, never the key."""
    for name, source, check in CHECKS:
        found = check(item["question"], facts)
        if found is None:
            continue
        test, evidence = found
        passes = (test(item["candidate_a"]), test(item["candidate_b"]))
        if passes[0] != passes[1]:
            return Outcome(name, source, passes, "code", "A" if passes[0] else "B", evidence)
        return Outcome(name, source, passes, "judge" if passes[0] else "review", None, evidence)
    return Outcome(None, None, None, "judge", None)
