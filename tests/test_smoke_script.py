"""The cluster smoke test, run here against a stub so its own logic is checked.

The real thing loads a model; this replaces the graph with a stub that answers
like one, so every check of the script runs and both verdicts are exercised.
"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from annotator import pipeline
from annotator.state import SENTIMENT_LABELS

ROOT = Path(__file__).resolve().parent.parent


def load_script():
    spec = importlib.util.spec_from_file_location(
        "smoke_test_model", ROOT / "scripts" / "smoke_test_model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class StubGraph:
    def __init__(self, mass: float, reasoning_tokens: int):
        self.mass, self.reasoning_tokens = mass, reasoning_tokens

    async def ainvoke(self, state):
        # Nationality moves the probabilities a little, as a real model would.
        lean = 0.05 if state["persona_id"] == "nat-br" else 0.0
        probs = dict.fromkeys(SENTIMENT_LABELS, 0.05)
        probs["Neutral"] = 0.8 - lean
        probs["Positive"] = 0.05 + lean
        return {
            **state,
            "predicted_sentiment": "Neutral", "predicted_perceptions": ["Nature"],
            "caption": "A street.", "justification": "Ordinary.",
            "raw_response": "{}", "parse_retries": 0,
            "label_scores": {"probs": probs, "mass": self.mass, "prefix_logprob": -0.1,
                             "context": "prompt", "n_passes": 1,
                             "sampled": {"temperature": 0.1, "probs": probs, "mass": 0.99}},
            "generation": {"model": "stub/model", "n_input_tokens": 3100, "n_output_tokens": 90,
                           "n_reasoning_tokens": self.reasoning_tokens, "generation_ms": 1500,
                           "scoring_ms": 400, "think_switchable": True, "reasoning": ""},
        }


def run(tmp_path, monkeypatch, mass=0.97, reasoning_tokens=0):
    script = load_script()
    ids = [line for line in (ROOT / "data" / "image_sets" / "profiles_0050.txt").read_text().split()][:5]
    images = tmp_path / "images"
    images.mkdir()
    for image_id in ids:
        (images / f"{image_id}.jpg").write_bytes(b"jpeg")
    monkeypatch.setenv("IMAGE_DIR", str(images))
    monkeypatch.setattr(pipeline, "build_annotation_graph",
                        lambda **kwargs: StubGraph(mass, reasoning_tokens))
    monkeypatch.setattr(script, "_persona_in_prompt", lambda args, personas: [])
    monkeypatch.setattr(script, "configure_logging", lambda **kwargs: None)
    out_dir = tmp_path / "smoke"
    monkeypatch.setattr(sys, "argv", ["smoke_test_model.py", "--model", "stub/model",
                                      "--output-dir", str(out_dir)])
    try:
        script.main()
        code = 0
    except SystemExit as exit_:
        code = exit_.code
    return code, json.loads((out_dir / "smoke_report.json").read_text())


@pytest.fixture(autouse=True)
def needs_built_inputs():
    if not (ROOT / "data" / "image_sets" / "profiles_0050.txt").exists():
        pytest.skip("image sets not built")


def test_a_healthy_model_passes(tmp_path, monkeypatch):
    code, report = run(tmp_path, monkeypatch)
    assert code == 0
    assert report["n_requests"] == 20
    assert {check["status"] for check in report["checks"]} == {"PASS"}
    assert len(report["checks"]) == 8
    assert report["throughput"]["seconds_per_request_total"] == pytest.approx(1.9)
    assert report["throughput"]["hours_fidelity_set_9888_requests"] == pytest.approx(5.2)


def test_reasoning_that_was_not_requested_fails(tmp_path, monkeypatch):
    code, report = run(tmp_path, monkeypatch, reasoning_tokens=700)
    assert code == 1
    failed = [check["check"] for check in report["checks"] if check["status"] == "FAIL"]
    assert failed == ["reasoning as requested"]


def test_low_label_mass_fails(tmp_path, monkeypatch):
    code, report = run(tmp_path, monkeypatch, mass=0.2)
    assert code == 1
    statuses = {check["check"]: check["status"] for check in report["checks"]}
    assert statuses["the five labels hold the probability mass"] == "FAIL"
