"""The replay must reproduce the committed results, on any operating system.

CI used to run `--replay` without checking what came out, and on Windows a
wrong text encoding silently dropped 21 of the 36 judge items.
"""

import json
from pathlib import Path

import pytest
import yaml

from eval import harness
from eval.llm_cache import LLMCache

RESULTS = Path(__file__).resolve().parents[1] / "results"


def _assert_close(got, want, where="$"):
    if isinstance(want, dict):
        assert got.keys() == want.keys(), where
        for k in want:
            _assert_close(got[k], want[k], f"{where}.{k}")
    elif isinstance(want, list):
        assert len(got) == len(want), where
        for i, (g, w) in enumerate(zip(got, want, strict=True)):
            _assert_close(g, w, f"{where}[{i}]")
    elif isinstance(want, float):
        assert got == pytest.approx(want, rel=1e-9, abs=1e-12), where
    else:
        assert got == want, where


@pytest.mark.parametrize(
    ("leg", "files"),
    [
        ("anomaly", ["anomaly_eval.json"]),
        ("extraction", ["extraction_eval.json"]),
        ("judge", ["judge_calibration.json", "bias_checks.json"]),
    ],
)
def test_replay_reproduces_committed_results(leg, files, tmp_path, monkeypatch):
    monkeypatch.setattr(harness, "RESULTS_DIR", tmp_path)
    monkeypatch.setenv("GROQ_API_KEY", "replay-no-api-call")
    cfg = yaml.safe_load(harness.CONFIG_PATH.read_text(encoding="utf-8"))
    cache = LLMCache(RESULTS / "llm_cache.json", mode="replay")
    if leg == "anomaly":
        harness.run_anomaly_eval(cfg)
    elif leg == "extraction":
        harness.run_extraction_eval(cfg, cache)
    else:
        harness.run_judge_calibration(cfg, cache)
    for name in files:
        got = json.loads((tmp_path / name).read_text(encoding="utf-8"))
        want = json.loads((RESULTS / name).read_text(encoding="utf-8"))
        _assert_close(got, want)
