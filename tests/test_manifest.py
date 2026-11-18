"""An output directory holds one arm; a different arm is refused."""

import pytest

from annotator.manifest import (
    MANIFEST_NAME,
    RunManifestError,
    file_fingerprint,
    load_manifest,
    record_backends,
    record_summary,
    register_run,
    run_identity,
)


def identity(**overrides):
    base = dict(model="org/model", backend="hf", precision="bf16", temperature=0.1)
    base.update(overrides)
    return run_identity(**base)


def test_first_run_writes_the_manifest(tmp_path):
    manifest = register_run(tmp_path, identity(), "nationality", False, {"label_probs": True})
    assert (tmp_path / MANIFEST_NAME).exists()
    assert manifest["identity"]["model"] == "org/model"
    assert manifest["conditions"]["nationality"]["think"] is False
    assert manifest["conditions"]["nationality"]["label_probs"] is True
    assert "python" in manifest["environment"]


def test_same_arm_can_resume_and_add_conditions(tmp_path):
    register_run(tmp_path, identity(), "nationality", False)
    register_run(tmp_path, identity(), "nationality", False)            # resume
    register_run(tmp_path, identity(), "baseline", False)               # another stage
    register_run(tmp_path, identity(), "no_persona_no_think", False)
    register_run(tmp_path, identity(), "no_persona_think", True)        # flag is in the name
    assert set(load_manifest(tmp_path)["conditions"]) == {
        "nationality", "baseline", "no_persona_no_think", "no_persona_think",
    }


@pytest.mark.parametrize("change", [
    {"model": "org/other"},
    {"precision": "4bit"},
    {"temperature": 0.0},
    {"prompt_variant": "no_example"},
    {"published_parity": True},
    {"backend": "ollama"},
])
def test_a_different_arm_is_refused(tmp_path, change):
    register_run(tmp_path, identity(), "baseline", False)
    with pytest.raises(RunManifestError, match="different arm"):
        register_run(tmp_path, identity(**change), "baseline", False)


def test_same_condition_with_another_reasoning_flag_is_refused(tmp_path):
    register_run(tmp_path, identity(), "baseline", False)
    with pytest.raises(RunManifestError, match="think"):
        register_run(tmp_path, identity(), "baseline", True)


def test_ollama_runs_record_no_precision_of_their_own():
    assert run_identity("qwen3-vl:8b", "ollama", "bf16", 0.1)["precision"] == "ollama"


def test_backends_and_summaries_are_added(tmp_path):
    register_run(tmp_path, identity(), "baseline", False)
    record_backends(tmp_path, {"org/model|bf16": {"revision": "abc"}})
    record_summary(tmp_path, "baseline", {"success": 3})
    manifest = load_manifest(tmp_path)
    assert manifest["backends"]["org/model|bf16"]["revision"] == "abc"
    assert manifest["conditions"]["baseline"]["last_summary"] == {"success": 3}


def test_file_fingerprint(tmp_path):
    path = tmp_path / "ids.txt"
    path.write_text("a\nb\n")
    fingerprint = file_fingerprint(path)
    assert fingerprint["n_lines"] == 2 and len(fingerprint["sha256"]) == 64
    assert file_fingerprint(None) is None
    assert file_fingerprint(tmp_path / "missing.txt")["missing"] is True
