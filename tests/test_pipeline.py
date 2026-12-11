import asyncio
import importlib.util
import json
from collections import Counter
from pathlib import Path

import pytest

from annotator import pipeline
from annotator.config import AnnotatorSettings
from annotator.manifest import MANIFEST_NAME, RunManifestError, load_manifest
from annotator.state import SENTIMENT_LABELS

ROOT = Path(__file__).resolve().parent.parent
PROBS = {label: 0.2 for label in SENTIMENT_LABELS}


def load_persona_builder():
    spec = importlib.util.spec_from_file_location(
        "build_extension_personas", ROOT / "scripts" / "build_extension_personas.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class StubGraph:
    def __init__(self, kwargs):
        self.kwargs = kwargs
        self.calls: list[tuple[str, str, str, str]] = []

    async def ainvoke(self, state):
        self.calls.append(
            (state["persona_id"], state["image_id"], state["condition"], state["prompt_variant"])
        )
        return {
            **state,
            "predicted_sentiment": "Neutral",
            "predicted_perceptions": ["Nature"],
            "caption": "A street.",
            "justification": "Looks ordinary.",
            "raw_response": '{"sentiment": "Neutral"}',
            "parse_retries": 0,
            "label_scores": {
                "probs": PROBS, "mass": 0.93, "prefix_logprob": -0.2,
                "context": "prompt", "n_passes": 1,
                "sampled": {"temperature": 0.1, "probs": PROBS, "mass": 0.99},
            },
            "generation": {"model": "stub/model", "n_output_tokens": 80},
        }


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    image_ids = [f"img{i}" for i in range(1, 6)]
    tasks = [{
        "assignment_id": f"a{n}", "worker_id": f"w{n}",
        "images": [{"id": image_id, "index": i, "in_out_door": "Outdoor",
                    "sentiment": "Neutral", "comments": "", "perceptions": ["Nature"]}
                   for i, image_id in enumerate(image_ids)],
    } for n in range(2)]
    dataset = tmp_path / "dataset.json"
    dataset.write_text(json.dumps({"tasks": tasks}))

    images = tmp_path / "images"
    images.mkdir()
    for image_id in image_ids:
        (images / f"{image_id}.jpg").write_bytes(b"jpeg-bytes-" + image_id.encode())

    nationality = tmp_path / "nationality.jsonl"
    nationality.write_text(
        '{"persona_id": "nat-br", "nationality": "Brazilian", "group": "BR"}\n'
        '{"persona_id": "nat-cp", "nationality": "American", "group": "non-BR"}\n'
    )
    profiles = tmp_path / "profiles.jsonl"
    profiles.write_text(
        '{"persona_id": "aaaaaaaa-1", "gender": "Female", "economic_status": "Low income", '
        '"political_spectrum": "Progressive", "personality": "Analytical"}\n'
        '{"persona_id": "bbbbbbbb-2", "gender": "Male", "economic_status": "High income", '
        '"political_spectrum": "Conservative", "personality": "Pragmatic"}\n'
    )
    id_file = tmp_path / "ids.txt"
    id_file.write_text("# a comment\nimg4\nimg2\n\nimg4\nimg5\n")

    graphs: list[StubGraph] = []

    def fake_build(**kwargs):
        graphs.append(StubGraph(kwargs))
        return graphs[-1]

    monkeypatch.setattr(pipeline, "build_annotation_graph", fake_build)

    def settings(name="out"):
        return AnnotatorSettings(
            output_dir=tmp_path / name, image_dir=images, dataset_json=dataset
        )

    return {
        "settings": settings, "graphs": graphs, "nationality": nationality,
        "profiles": profiles, "id_file": id_file, "tmp": tmp_path,
    }


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def run_nationality(ws, cfg, **overrides):
    arguments = dict(
        condition="nationality", cfg=cfg, model="stub/model", backend="hf",
        think=False, personas_jsonl=ws["nationality"], image_ids_file=ws["id_file"],
        label_probs=True, order="image",
    )
    arguments.update(overrides)
    return asyncio.run(pipeline.run_annotation_batch(**arguments))


def test_nationality_run_follows_the_id_file_and_writes_its_own_file(workspace):
    cfg = workspace["settings"]()
    summary = run_nationality(workspace, cfg)

    assert summary["success"] == 6 and summary["failed"] == 0
    assert summary["output"].endswith("annotations_nationality.jsonl")
    assert not cfg.annotations_baseline_jsonl.exists()

    calls = workspace["graphs"][-1].calls
    assert [(persona, image) for persona, image, _, _ in calls] == [
        ("nat-br", "img4"), ("nat-cp", "img4"),
        ("nat-br", "img2"), ("nat-cp", "img2"),
        ("nat-br", "img5"), ("nat-cp", "img5"),
    ]
    assert workspace["graphs"][-1].kwargs["label_probs"] is True
    assert workspace["graphs"][-1].kwargs["precision"] == "bf16"

    records = read_jsonl(cfg.annotations_nationality_jsonl)
    first = records[0]
    assert first["annotation_id"] == "pnat-br_img_img4_nationality"
    assert first["raw_demographics"] == {"nationality": "Brazilian"}
    assert first["label_probs"] == PROBS
    assert first["label_mass"] == 0.93
    assert first["label_probs_sampled"] == PROBS
    assert first["label_mass_sampled"] == 0.99
    assert first["label_context"] == "prompt"
    assert first["raw_response"] == '{"sentiment": "Neutral"}'
    assert first["prompt_variant"] == "published"
    assert first["generation"]["n_output_tokens"] == 80
    for key in ("persona_id", "image_id", "condition", "predicted_sentiment",
                "predicted_perceptions", "caption", "justification",
                "parse_retries", "timestamp_utc"):
        assert key in first


def test_persona_order_is_the_default(workspace):
    cfg = workspace["settings"]()
    run_nationality(workspace, cfg, order="persona")
    calls = workspace["graphs"][-1].calls
    assert [persona for persona, _, _, _ in calls] == ["nat-br"] * 3 + ["nat-cp"] * 3


def test_resume_skips_what_is_done_and_the_manifest_records_the_arm(workspace):
    cfg = workspace["settings"]()
    run_nationality(workspace, cfg, limit=2)
    summary = run_nationality(workspace, cfg)
    assert summary["total"] == 4
    assert len(read_jsonl(cfg.annotations_nationality_jsonl)) == 6

    manifest = load_manifest(cfg.output_dir)
    assert (cfg.output_dir / MANIFEST_NAME).exists()
    assert manifest["identity"] == {
        "model": "stub/model", "backend": "hf", "precision": "bf16",
        "temperature": 0.1, "prompt_variant": "published", "published_parity": False,
    }
    entry = manifest["conditions"]["nationality"]
    assert entry["think"] is False and entry["label_probs"] is True
    assert entry["image_set"]["n_images"] == 3
    assert entry["personas"]["n_lines"] == 2
    assert entry["last_summary"]["success"] == 4


def test_a_stage_fails_only_when_its_output_holds_no_annotation(tmp_path):
    output = tmp_path / "annotations_nationality.jsonl"
    summary = {"success": 0, "failed": 7, "output": str(output)}
    assert pipeline.nothing_annotated(summary)
    output.write_text("")
    assert pipeline.nothing_annotated(summary)
    assert not pipeline.nothing_annotated({**summary, "failed": 0})
    output.write_text('{"annotation_id": "a"}\n')
    assert not pipeline.nothing_annotated(summary)


def test_a_second_arm_cannot_reuse_the_directory(workspace):
    cfg = workspace["settings"]()
    run_nationality(workspace, cfg)
    for change in ({"model": "stub/other"}, {"precision": "4bit"},
                   {"temperature": 0.7}, {"prompt_variant": "no_example"}):
        with pytest.raises(RunManifestError):
            run_nationality(workspace, cfg, **change)
    with pytest.raises(RunManifestError):
        run_nationality(workspace, cfg, think=True)
    assert len(read_jsonl(cfg.annotations_nationality_jsonl)) == 6


def test_profiles_and_no_persona_share_the_arm_directory(workspace):
    cfg = workspace["settings"]()
    run_nationality(workspace, cfg)
    asyncio.run(pipeline.run_annotation_batch(
        condition="baseline", cfg=cfg, model="stub/model", backend="hf", think=False,
        personas_jsonl=workspace["profiles"], image_ids_file=workspace["id_file"],
        label_probs=True,
    ))
    asyncio.run(pipeline.run_no_persona_annotation_batch(
        think=False, cfg=cfg, model="stub/model", backend="hf",
        image_ids_file=workspace["id_file"], label_probs=True,
    ))
    assert len(read_jsonl(cfg.annotations_baseline_jsonl)) == 6
    no_persona = read_jsonl(cfg.annotations_no_persona_no_think_jsonl)
    assert [r["image_id"] for r in no_persona] == ["img4", "img2", "img5"]
    assert no_persona[0]["persona_id"] == "np_r01"
    assert no_persona[0]["label_probs"] == PROBS
    assert set(load_manifest(cfg.output_dir)["conditions"]) == {
        "nationality", "baseline", "no_persona_no_think",
    }


def test_prompt_variant_reaches_the_graph_state(workspace):
    cfg = workspace["settings"]("variant")
    run_nationality(workspace, cfg, prompt_variant="shuffled_vocab")
    assert {variant for _, _, _, variant in workspace["graphs"][-1].calls} == {"shuffled_vocab"}
    assert read_jsonl(cfg.annotations_nationality_jsonl)[0]["prompt_variant"] == "shuffled_vocab"


def test_arguments_that_would_be_ignored_are_rejected(workspace):
    cfg = workspace["settings"]()
    base = dict(condition="baseline", cfg=cfg, personas_jsonl=workspace["profiles"],
                image_ids_file=workspace["id_file"])
    with pytest.raises(ValueError, match="explicit model"):
        asyncio.run(pipeline.run_annotation_batch(**base, backend="hf"))
    with pytest.raises(ValueError, match="explicit model"):
        asyncio.run(pipeline.run_annotation_batch(**base, label_probs=True))
    with pytest.raises(ValueError, match="condition must be one of"):
        asyncio.run(pipeline.run_annotation_batch(**{**base, "condition": "no_persona_think"}))
    with pytest.raises(ValueError, match="needs a persona file"):
        asyncio.run(pipeline.run_annotation_batch(condition="nationality", cfg=cfg,
                                                  image_ids_file=workspace["id_file"]))
    with pytest.raises(ValueError, match="not both"):
        asyncio.run(pipeline.run_annotation_batch(
            **base, model="stub/model", images_from_jsonl=workspace["profiles"]))


def test_unknown_image_ids_stop_the_run(workspace):
    bad = workspace["tmp"] / "bad_ids.txt"
    bad.write_text("img1\nnot-an-image\n")
    with pytest.raises(ValueError, match="not in the dataset"):
        run_nationality(workspace, workspace["settings"](), image_ids_file=bad)


def test_nationality_persona_file_is_validated(tmp_path):
    broken = tmp_path / "broken.jsonl"
    broken.write_text('{"persona_id": "x"}\n')
    with pytest.raises(ValueError, match="nationality"):
        pipeline.load_nationality_personas(broken)
    clash = tmp_path / "clash.jsonl"
    clash.write_text('{"persona_id": "nation-br", "nationality": "Brazilian"}\n'
                     '{"persona_id": "nation-bx", "nationality": "American"}\n')
    with pytest.raises(ValueError, match="first 8"):
        pipeline.load_nationality_personas(clash)


def test_a_repeated_persona_file_asks_every_profile_again_under_an_id_of_its_own(workspace):
    builder = load_persona_builder()
    profiles = builder.load_profiles(builder.DIST_CSV)
    repeated = builder.repeated_profiles(profiles, 3)
    assert len(profiles) == 24 and len(repeated) == 72
    assert builder.distinct_in_annotation_ids(repeated)
    assert not builder.distinct_in_annotation_ids(repeated + repeated[:1])
    personas = workspace["tmp"] / "repeated.jsonl"
    personas.write_text("".join(json.dumps(persona) + "\n" for persona in repeated))

    cfg = workspace["settings"]("repeated")
    asyncio.run(pipeline.run_annotation_batch(
        condition="baseline", cfg=cfg, model="stub/model", backend="hf", think=False,
        personas_jsonl=personas, image_ids_file=workspace["id_file"],
        n_personas=len(repeated), order="image",
    ))
    records = read_jsonl(cfg.annotations_baseline_jsonl)
    assert len(records) == len({record["annotation_id"] for record in records}) == 72 * 3
    asked = Counter(
        (record["image_id"], tuple(record["raw_demographics"].values())) for record in records)
    assert len(asked) == 24 * 3 and set(asked.values()) == {3}
