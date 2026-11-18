"""CLI entry point for the image annotation pipeline (Phase 2).

Runs the baseline condition over a stratified sample of 1,200 personas × 50 images,
writing results to outputs/qwen-vl/annotations_baseline.jsonl.

Pre-computed results are already available in outputs/qwen-vl/annotations_baseline.jsonl
(59,708 successful annotations, 292 failures, 0.49% failure rate).

Usage examples
--------------
# Smoke-test: 3 personas x 5 images
uv run python scripts/run_annotation.py \\
    --condition baseline \\
    --n-personas 3 --n-images 5 \\
    --limit 10

# Full paper replication: 1,200 personas x 50 images
uv run python scripts/run_annotation.py --condition baseline \\
    --n-personas 1200 --n-images 50

# 20 GB GPU (2 parallel slots — requires OLLAMA_NUM_PARALLEL=2)
uv run python scripts/run_annotation.py \\
    --condition baseline \\
    --max-concurrent 2

# 95 GB GPU (6 parallel slots — requires OLLAMA_NUM_PARALLEL=6)
uv run python scripts/run_annotation.py \\
    --condition baseline \\
    --max-concurrent 6
"""

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from annotator.config import AnnotatorSettings
from annotator.pipeline import run_annotation_batch
from annotator.manifest import RunManifestError
from annotator.pipeline import ORDERS
from annotator.state import PERSONA_CONDITIONS, PROMPT_VARIANTS
from persona_generator.logging_config import configure_logging, get_logger


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run MLLM image sentiment annotation (Phase 2).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--condition",
        choices=list(PERSONA_CONDITIONS),
        required=True,
        help=(
            "Persona condition: 'baseline' (the workshop's four demographic tags) "
            "or 'nationality' (one tag; needs --personas-jsonl)."
        ),
    )
    parser.add_argument(
        "--n-personas",
        type=int,
        default=200,
        help="Number of personas to sample (stratified by political_spectrum × economic_status).",
    )
    parser.add_argument(
        "--n-images",
        type=int,
        default=500,
        help="Number of unique images to sample (stratified by sentiment × in_out_door).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Cap total (persona × image) triples — useful for smoke-testing.",
    )
    parser.add_argument(
        "--max-concurrent",
        type=int,
        default=None,
        help="Override ANNOTATION_MAX_CONCURRENT env var.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Override output directory for JSONL files.",
    )
    parser.add_argument(
        "--personas-jsonl",
        type=Path,
        default=None,
        help=(
            "Override path to the persona source file "
            "(default: outputs/personas_baseline.jsonl). Use this to run a "
            "subset, e.g. outputs/personas_economic_status.jsonl."
        ),
    )
    parser.add_argument(
        "--images-from-jsonl",
        type=Path,
        default=None,
        help=(
            "Restrict the image set to exactly the image IDs present in this "
            "annotations JSONL instead of drawing a fresh stratified sample. "
            "Pass outputs/qwen-vl/annotations_baseline.jsonl to pin the run to the same "
            "50 images used in the published paper. Overrides --n-images."
        ),
    )
    parser.add_argument(
        "--image-ids-file",
        type=Path,
        default=None,
        help=(
            "Plain list of image IDs, one per line, annotated in file order. "
            "Use the extension's sets in data/image_sets/ (fidelity.txt, "
            "profiles_0300.txt, ...). Overrides --n-images; cannot be combined "
            "with --images-from-jsonl."
        ),
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=(
            "Ollama model tag, e.g. 'gemma4:e4b'. When omitted the default "
            "annotator (VISION_MODEL) is used, reproducing the published run."
        ),
    )
    parser.add_argument(
        "--backend",
        choices=("ollama", "hf"),
        default="ollama",
        help=(
            "Inference backend. 'ollama' reproduces the published run. 'hf' "
            "runs local bf16 weights via transformers — faster for gemma4, "
            "which spends ~800 tokens on chain-of-thought under Ollama. With "
            "'hf', --model is a HuggingFace repo id and generation is "
            "sequential, so leave --max-concurrent at 1."
        ),
    )
    parser.add_argument(
        "--published-parity",
        action="store_true",
        help=(
            "Reproduce the effective configuration of the published corpus so "
            "a new model is directly comparable to it: Ollama backend, only "
            "temperature and num_predict set. think/num_ctx/seed are left "
            "unset because ChatOllama silently dropped them in the published "
            "run, and 'fixing' them would break comparability. Requires "
            "--backend ollama."
        ),
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help=(
            "Sampling temperature (default: ANNOTATION_TEMPERATURE, 0.1). "
            "Requires --model. Note that 0.0 decodes greedily, so all agents "
            "of a profile produce identical annotations."
        ),
    )
    think_group = parser.add_mutually_exclusive_group()
    think_group.add_argument(
        "--think",
        dest="think",
        action="store_true",
        default=True,
        help="Enable extended chain-of-thought reasoning (default). Requires --model.",
    )
    think_group.add_argument(
        "--no-think",
        dest="think",
        action="store_false",
        help="Disable the reasoning prefix — direct JSON response. Requires --model.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override RANDOM_SEED for stratified sampling.",
    )
    parser.add_argument(
        "--precision",
        choices=("bf16", "4bit"),
        default="bf16",
        help=(
            "Weight precision for --backend hf: full precision in bfloat16, or "
            "4-bit (NF4, bitsandbytes) for the 27B to 31B models on a 32 GB card."
        ),
    )
    parser.add_argument(
        "--label-probs",
        action="store_true",
        help=(
            "With --backend hf, store the probability of each of the five "
            "sentiment labels with every annotation. Replaces repeated agents "
            "per profile."
        ),
    )
    parser.add_argument(
        "--prompt-variant",
        choices=list(PROMPT_VARIANTS),
        default="published",
        help=(
            "'published' is the workshop prompt. 'no_example' drops its example "
            "answer and 'shuffled_vocab' shuffles the perception vocabulary: the "
            "two prompt arms of the serving-setup check."
        ),
    )
    parser.add_argument(
        "--order",
        choices=list(ORDERS),
        default="persona",
        help=(
            "'persona' finishes one persona over every image before the next "
            "(the workshop's order). 'image' finishes every persona on one image "
            "before the next, so an interrupted run leaves complete images."
        ),
    )
    return parser.parse_args()


def _print_gpu_tuning_banner(cfg: "AnnotatorSettings") -> None:
    """Print the Ollama server env vars required to match this run's concurrency."""
    n = cfg.annotation_max_concurrent
    print()
    print("=" * 62)
    print("  GPU TUNING — set these BEFORE starting `ollama serve`")
    print("=" * 62)
    print(f"  export OLLAMA_NUM_PARALLEL={n:<6}  # must match --max-concurrent")
    print( "  export OLLAMA_FLASH_ATTENTION=1    # reduces VRAM per slot")
    print( "  export OLLAMA_KV_CACHE_TYPE=q8_0  # halves K/V cache VRAM")
    print()
    print(f"  Then: ollama serve  (then run this script)")
    print()
    print(f"  Active settings:")
    print(f"    --max-concurrent : {n}")
    print(f"    num_ctx          : {cfg.num_ctx}")
    print(f"    num_predict      : {cfg.annotation_num_predict}")
    print(f"    vision_model     : {cfg.vision_model}")
    print("=" * 62)
    print()


def main() -> None:
    args = _parse_args()

    overrides: dict = {}
    if args.max_concurrent is not None:
        overrides["annotation_max_concurrent"] = args.max_concurrent
    if args.output_dir is not None:
        overrides["output_dir"] = args.output_dir
    if args.seed is not None:
        overrides["random_seed"] = args.seed

    if args.temperature is not None:
        overrides["annotation_temperature"] = args.temperature

    cfg = AnnotatorSettings(**overrides)
    cfg.ensure_output_dirs()

    if args.model is None and args.temperature is not None:
        parser_error = (
            "--temperature has no effect without --model: the default annotator "
            "is a module-level singleton fixed at the published configuration. "
            "Pass --model explicitly (e.g. --model qwen3-vl:8b)."
        )
        sys.exit(f"error: {parser_error}")

    _print_gpu_tuning_banner(cfg)

    configure_logging(log_file=cfg.log_file)
    log = get_logger(__name__)

    log.info(
        "cli_annotation_start",
        condition=args.condition,
        n_personas=args.n_personas,
        n_images=args.n_images,
        limit=args.limit,
        max_concurrent=cfg.annotation_max_concurrent,
        num_ctx=cfg.num_ctx,
        vision_model=args.model or cfg.vision_model,
        backend=args.backend,
        published_parity=args.published_parity,
        temperature=cfg.annotation_temperature,
        think=args.think,
        personas_jsonl=str(args.personas_jsonl or cfg.personas_baseline_jsonl),
        images_from_jsonl=(
            str(args.images_from_jsonl) if args.images_from_jsonl else None
        ),
        image_ids_file=str(args.image_ids_file) if args.image_ids_file else None,
        precision=args.precision,
        label_probs=args.label_probs,
        prompt_variant=args.prompt_variant,
        order=args.order,
        output_dir=str(cfg.output_dir),
    )

    try:
        summary = asyncio.run(
            run_annotation_batch(
                condition=args.condition,
                cfg=cfg,
                n_personas=args.n_personas,
                n_images=args.n_images,
                limit=args.limit,
                model=args.model,
                think=args.think,
                temperature=args.temperature,
                personas_jsonl=args.personas_jsonl,
                images_from_jsonl=args.images_from_jsonl,
                backend=args.backend,
                published_parity=args.published_parity,
                image_ids_file=args.image_ids_file,
                precision=args.precision,
                label_probs=args.label_probs,
                prompt_variant=args.prompt_variant,
                order=args.order,
            )
        )
    except (RunManifestError, ValueError) as exc:
        # A wrong output directory or argument combination: say so plainly.
        sys.exit(f"error: {exc}")

    print("\n" + "=" * 60)
    print(f"ANNOTATION COMPLETE — condition: {args.condition.upper()}")
    print("=" * 60)
    print(f"  Total triples processed : {summary['total']}")
    print(f"  Successful annotations  : {summary['success']}")
    print(f"  Failed / discarded      : {summary['failed']}")
    print(f"  Total duration          : {summary['duration_s']:.1f}s")
    print(f"\n  Output file : {summary['output']}")
    print(f"  Failures    : {cfg.annotation_failures_jsonl}")
    print(f"  Run log     : {cfg.log_file}")
    print("=" * 60)

    if summary["failed"] > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
