"""Smoke test for one model and setting, to run on the GPU machine before a full run.

Twenty requests through the real pipeline: 5 images × (BR persona, counterpart
persona, one workshop profile, no persona).  It then checks what a full run
would otherwise reveal hours in, or not at all:

1. **The persona reaches the model.**  The persona lines of every condition are
   present in the prompt as the chat template renders it.
2. **Reasoning is on or off as requested**, judged from the output and not from
   the flag: some templates ignore ``enable_thinking``.
3. **The answers parse** into the four fields.
4. **Label probabilities are sound**: they sum to one, the five labels hold
   most of the probability after the canonical start, and the sampled label
   agrees with the scored distribution.
5. **The persona changes something.**  The BR and counterpart prompts differ in
   one word; identical label probabilities on every image would be suspicious.
6. **Arms stay apart.**  The run manifest refuses a second arm in the directory.

It also prints the seconds per request, which is the number the GPU budget of
the plan (section 4) depends on.

Usage
-----
uv run python scripts/smoke_test_model.py --model google/gemma-4-E4B-it
uv run python scripts/smoke_test_model.py --model google/gemma-4-31B-it --precision 4bit
uv run python scripts/smoke_test_model.py --model Qwen/Qwen3-VL-8B-Thinking --think

Exit code 0 when every check passes, 1 otherwise.  The report is written to
``<output-dir>/smoke_report.json``.
"""

import argparse
import asyncio
import json
import shutil
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from annotator.config import AnnotatorSettings
from annotator.manifest import RunManifestError, load_manifest, register_run, run_identity
from annotator.pipeline import (
    load_personas,
    read_image_ids_file,
    run_annotation_batch,
    run_no_persona_annotation_batch,
)
from annotator.prompts.vision import build_system_prompt
from annotator.state import SENTIMENT_LABELS
from persona_generator.logging_config import configure_logging

ROOT = Path(__file__).resolve().parent.parent
MASS_FAIL, MASS_WARN = 0.5, 0.9


def _read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _check(results: list[dict], name: str, passed: bool, detail: str, warn: bool = False) -> None:
    status = "PASS" if passed else ("WARN" if warn else "FAIL")
    results.append({"check": name, "status": status, "detail": detail})


def _persona_in_prompt(args, personas: dict[str, list[dict]]) -> list[str]:
    """Render every condition's prompt with the model's processor; list what is missing."""
    from annotator.nodes.hf_backend import load_hf_model, system_prompt_missing_lines

    processor, _, _ = load_hf_model(args.model, precision=args.precision)
    problems: list[str] = []
    cases = [("nationality", p["raw_demographics"]) for p in personas["nationality"]]
    cases += [("baseline", personas["baseline"][0]["raw_demographics"]), ("no_persona_no_think", {})]
    for condition, demographics in cases:
        system_prompt = build_system_prompt(condition, demographics)
        chat = [
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
            {"role": "user", "content": [{"type": "text", "text": "What is the sentiment of this image?"}]},
        ]
        rendered = processor.apply_chat_template(
            chat, add_generation_prompt=True, enable_thinking=args.think, tokenize=False
        )
        missing = system_prompt_missing_lines(rendered, system_prompt)
        if missing:
            problems.append(f"{condition} {demographics}: missing {missing}")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", required=True, help="HuggingFace repo id.")
    parser.add_argument("--precision", choices=("bf16", "4bit"), default="bf16")
    parser.add_argument("--temperature", type=float, default=0.1)
    think = parser.add_mutually_exclusive_group()
    think.add_argument("--think", dest="think", action="store_true", default=False)
    think.add_argument("--no-think", dest="think", action="store_false")
    parser.add_argument("--n-images", type=int, default=5)
    parser.add_argument("--image-ids-file", type=Path,
                        default=ROOT / "data" / "image_sets" / "profiles_0050.txt")
    parser.add_argument("--output-dir", type=Path, default=None,
                        help="Default: outputs/smoke/<model>__<precision>__<think>.")
    parser.add_argument("--keep", action="store_true",
                        help="Keep an existing smoke directory instead of starting clean.")
    args = parser.parse_args()

    tag = f"{args.model.split('/')[-1]}__{args.precision}__{'think' if args.think else 'nothink'}"
    out_dir = args.output_dir or ROOT / "outputs" / "smoke" / tag
    if out_dir.exists() and not args.keep:
        shutil.rmtree(out_dir)

    cfg = AnnotatorSettings(output_dir=out_dir, annotation_temperature=args.temperature)
    cfg.ensure_output_dirs()
    configure_logging(log_file=cfg.log_file)

    ids = read_image_ids_file(args.image_ids_file)[: args.n_images]
    ids_file = out_dir / "smoke_image_ids.txt"
    ids_file.write_text("\n".join(ids) + "\n", encoding="utf-8")

    personas = {
        "nationality": load_personas(ROOT / "data" / "personas" / "nationality.jsonl", "nationality"),
        "baseline": load_personas(ROOT / "data" / "personas" / "profiles_24.jsonl", "baseline"),
    }
    one_profile = out_dir / "smoke_profile.jsonl"
    first = personas["baseline"][0]
    one_profile.write_text(
        json.dumps({k: v for k, v in first.items() if k != "raw_demographics"}) + "\n",
        encoding="utf-8",
    )

    common = dict(
        cfg=cfg, model=args.model, backend="hf", precision=args.precision,
        temperature=args.temperature, think=args.think, label_probs=True,
        image_ids_file=ids_file,
    )
    print(f"=== Smoke test: {args.model} [{args.precision}], "
          f"{'reasoning on' if args.think else 'no reasoning'}, T={args.temperature} ===")
    summaries = [
        asyncio.run(run_annotation_batch(
            condition="nationality", order="image",
            personas_jsonl=ROOT / "data" / "personas" / "nationality.jsonl", **common)),
        asyncio.run(run_annotation_batch(
            condition="baseline", order="image", personas_jsonl=one_profile, **common)),
        asyncio.run(run_no_persona_annotation_batch(**common)),
    ]

    nationality = _read_jsonl(cfg.annotations_nationality_jsonl)
    records = (
        nationality
        + _read_jsonl(cfg.annotations_baseline_jsonl)
        + _read_jsonl(cfg.annotations_no_persona_think_jsonl if args.think
                      else cfg.annotations_no_persona_no_think_jsonl)
    )
    expected = len(ids) * 4
    results: list[dict] = []

    # 1. Persona in the prompt.
    problems = _persona_in_prompt(args, personas)
    _check(results, "persona text reaches the model", not problems,
           "all conditions" if not problems else "; ".join(problems))

    # 3. Parsing (reported before reasoning so a parse failure is seen first).
    failed = sum(s["failed"] for s in summaries)
    retries = sum(1 for r in records if r.get("parse_retries", 0) > 0)
    _check(results, "answers parse", len(records) == expected and failed == 0,
           f"{len(records)} of {expected} parsed, {failed} failed, {retries} needed a retry")

    # 2. Reasoning as requested, judged from the output.
    reasoning_tokens = [r["generation"].get("n_reasoning_tokens", 0) for r in records]
    with_reasoning = sum(1 for n in reasoning_tokens if n > 0)
    switchable = next((r["generation"].get("think_switchable") for r in records), None)
    if args.think:
        ok = bool(records) and with_reasoning == len(records)
        detail = f"{with_reasoning} of {len(records)} responses carry a reasoning block"
    else:
        ok = with_reasoning == 0
        detail = f"{with_reasoning} of {len(records)} responses carry a reasoning block (expected 0)"
    _check(results, "reasoning as requested", ok,
           f"{detail}; chat template switchable: {switchable}")

    # 4. Label probabilities.
    scored = [r for r in records if r.get("label_probs")]
    sums_ok = all(abs(sum(r["label_probs"].values()) - 1.0) < 1e-6 for r in scored)
    labels_ok = all(set(r["label_probs"]) == set(SENTIMENT_LABELS) for r in scored)
    _check(results, "label probabilities present and sum to one",
           bool(records) and len(scored) == len(records) and sums_ok and labels_ok,
           f"{len(scored)} of {len(records)} records scored")
    if scored:
        masses = [r["label_mass"] for r in scored]
        median_mass = statistics.median(masses)
        _check(results, "the five labels hold the probability mass",
               median_mass >= MASS_WARN, warn=median_mass >= MASS_FAIL,
               detail=f"median {median_mass:.3f}, minimum {min(masses):.3f} "
                      f"(below {MASS_WARN}: check how this model starts its answer)")
        sampled = [r for r in scored if r.get("label_probs_sampled")]
        if sampled:
            agree = sum(
                1 for r in sampled
                if max(r["label_probs_sampled"], key=r["label_probs_sampled"].get)
                == r["predicted_sentiment"]
            )
            share = agree / len(sampled)
            _check(results, "sampled label matches the scored distribution",
                   share >= 0.8, warn=share >= 0.5,
                   detail=f"{agree} of {len(sampled)} sampled labels are the most likely label")

    # 5. The persona changes something.
    by_image: dict[str, dict[str, dict]] = {}
    for r in nationality:
        if r.get("label_probs"):
            by_image.setdefault(r["image_id"], {})[r["persona_id"]] = r["label_probs"]
    gaps = [
        max(abs(a[label] - b[label]) for label in SENTIMENT_LABELS)
        for a, b in (tuple(v.values()) for v in by_image.values() if len(v) == 2)
    ]
    if gaps:
        _check(results, "nationality changes the label probabilities", max(gaps) > 1e-6,
               f"largest change in a label probability between the two personas: {max(gaps):.4f}")

    # 6. Arms stay apart.
    manifest = load_manifest(out_dir)
    try:
        other = "4bit" if args.precision == "bf16" else "bf16"
        register_run(out_dir, run_identity(args.model, "hf", other, args.temperature),
                     "nationality", args.think)
        refused = False
    except RunManifestError:
        refused = True
    _check(results, "a second arm is refused in this directory",
           refused and manifest is not None, "run_manifest.json present and enforced")

    # Throughput.
    generation = [r["generation"]["generation_ms"] for r in records if "generation_ms" in r["generation"]]
    scoring = [r["generation"]["scoring_ms"] for r in records if r["generation"].get("scoring_ms") is not None]
    throughput = {}
    if generation:
        throughput = {
            "seconds_per_request_generation": round(statistics.mean(generation) / 1000, 2),
            "seconds_per_request_label_scoring": round(statistics.mean(scoring) / 1000, 2) if scoring else None,
            "input_tokens_median": statistics.median(r["generation"]["n_input_tokens"] for r in records),
            "output_tokens_median": statistics.median(r["generation"]["n_output_tokens"] for r in records),
        }
        total = throughput["seconds_per_request_generation"] + (throughput["seconds_per_request_label_scoring"] or 0)
        throughput["seconds_per_request_total"] = round(total, 2)
        throughput["hours_fidelity_set_9888_requests"] = round(total * 9888 / 3600, 1)
        throughput["hours_profiles_300_images_7200_requests"] = round(total * 7200 / 3600, 1)
        throughput["hours_profiles_1000_images_24000_requests"] = round(total * 24000 / 3600, 1)

    backend = next(iter((manifest or {}).get("backends", {}).values()), {})
    report = {
        "model": args.model, "precision": args.precision, "think": args.think,
        "temperature": args.temperature, "n_requests": len(records),
        "checks": results, "throughput": throughput,
        "checkpoint_revision": backend.get("revision"),
        "checkpoint_sampling_defaults": backend.get("checkpoint_sampling_defaults"),
        "label_scoring_passes": backend.get("label_scoring_passes"),
    }
    (out_dir / "smoke_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print()
    for item in results:
        print(f"  [{item['status']}] {item['check']}: {item['detail']}")
    if throughput:
        print()
        print(f"  Seconds per request: {throughput['seconds_per_request_total']} "
              f"(generation {throughput['seconds_per_request_generation']}, "
              f"label scoring {throughput['seconds_per_request_label_scoring']})")
        print(f"  At this speed: fidelity set {throughput['hours_fidelity_set_9888_requests']} h, "
              f"profiles on 300 images {throughput['hours_profiles_300_images_7200_requests']} h, "
              f"on 1,000 images {throughput['hours_profiles_1000_images_24000_requests']} h")
    print(f"\n  Report: {out_dir / 'smoke_report.json'}")

    if any(item["status"] == "FAIL" for item in results):
        print("\nSMOKE TEST FAILED — do not start the full run for this arm.")
        sys.exit(1)
    print("\nSmoke test passed.")


if __name__ == "__main__":
    main()
