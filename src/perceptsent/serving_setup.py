from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from perceptsent.corpus import (
    KNOWN_RUNS,
    OUTPUTS,
    load_annotations,
    model_order,
    run_files,
    run_settings,
)
from perceptsent.data import N_LABELS, SENTIMENT_ORDER
from perceptsent.per_image import attribute_contrasts, variance_components
from perceptsent.stats import DEFAULT_BOOT, DEFAULT_SEED, bootstrap_mean

SERVING_ROOT = OUTPUTS / "serving_setup"
EXTENSION_ROOT = OUTPUTS / "extension"

REFERENCE = "reference"
CORPUS = "corpus"
PROFILES = "profiles"
NO_PERSONA = "no persona"
INCOME = "Low income minus High income"

REFERENCE_SETTINGS = {
    "precision": "bf16", "temperature": 0.1, "think": False, "prompt_variant": "published",
}
BASE_MODELS = {"Qwen/Qwen3-VL-8B-Thinking": "Qwen/Qwen3-VL-8B-Instruct"}
CORPORA = {
    "Qwen/Qwen3-VL-8B-Instruct": ("qwen3-vl-8b_ollama", "workshop corpus, Ollama"),
    "google/gemma-4-E4B-it": ("gemma-4-E4B_transformers", "earlier corpus, transformers"),
}
PRECISION_NAMES = {"4bit": "4-bit weights"}
VARIANT_NAMES = {"no_example": "no example in the prompt", "shuffled_vocab": "shuffled vocabulary"}
ARM_ORDER = (
    REFERENCE, "reasoning", "4-bit weights", "temperature 0", "temperature 0.7",
    "no example in the prompt", "shuffled vocabulary",
)
_SCALE = np.arange(N_LABELS) - 2


def base_model(model: str) -> str:
    return BASE_MODELS.get(model, model)


def arm_name(settings: dict) -> str:
    changed = []
    if settings["think"]:
        changed.append("reasoning")
    if settings["precision"] != REFERENCE_SETTINGS["precision"]:
        precision = settings["precision"]
        changed.append(PRECISION_NAMES.get(precision, f"{precision} weights"))
    if settings["temperature"] != REFERENCE_SETTINGS["temperature"]:
        changed.append(f"temperature {settings['temperature']:g}")
    if settings["prompt_variant"] != REFERENCE_SETTINGS["prompt_variant"]:
        variant = settings["prompt_variant"]
        changed.append(VARIANT_NAMES.get(variant, variant))
    return " and ".join(changed) or REFERENCE


def arm_order(arm: dict) -> tuple:
    kind = (CORPUS, REFERENCE).index(arm["kind"]) if arm["kind"] in (CORPUS, REFERENCE) else 2
    name = ARM_ORDER.index(arm["arm"]) if arm["arm"] in ARM_ORDER else len(ARM_ORDER)
    return (model_order(arm["model"]), kind, name, arm["arm"])


def discover_arms(
    serving_root: Path | str | None = None,
    extension_root: Path | str | None = None,
    corpora: dict[str, Path] | None = None,
) -> list[dict]:
    known = KNOWN_RUNS if corpora is None else corpora
    arms = []
    for model, (run, label) in CORPORA.items():
        if run in known and Path(known[run]).exists():
            arms.append({"model": model, "arm": label, "kind": CORPUS, "run": run,
                         "run_dir": Path(known[run]), "think": False})
    roots = ((Path(extension_root or EXTENSION_ROOT), True),
             (Path(serving_root or SERVING_ROOT), False))
    for root, only_reference in roots:
        if not root.exists():
            continue
        for child in sorted(root.iterdir()):
            settings = run_settings(child) if child.is_dir() else None
            if settings is None or not run_files(child):
                continue
            name = arm_name(settings)
            if only_reference and (name != REFERENCE or settings["model"] not in CORPORA):
                continue
            arms.append({
                "model": base_model(settings["model"]), "arm": name,
                "kind": REFERENCE if name == REFERENCE else "arm", "run": child.name,
                "run_dir": child, "think": bool(settings["think"]),
                "checkpoint": settings["model"], "finished": settings["finished"],
            })
    return sorted(arms, key=arm_order)


def generated(frame: pd.DataFrame) -> pd.DataFrame:
    return frame[[column for column in frame.columns if not column.startswith(("p_", "ps_"))]]


def condition_file(arm: dict, condition: str, think: bool | None = None) -> str | None:
    files = run_files(arm["run_dir"])
    if condition == PROFILES:
        return "baseline" if "baseline" in files else None
    reasoning = arm["think"] if think is None else think
    for name in ("no_persona_think", "no_persona_no_think")[:: 1 if reasoning else -1]:
        if name in files:
            return name
    return None


def is_finished(arm: dict, condition: str) -> bool:
    return "finished" not in arm or condition_file(arm, condition) in arm["finished"]


def condition_frame(
    arm: dict, condition: str, images: list[str], think: bool | None = None
) -> pd.DataFrame | None:
    name = condition_file(arm, condition, think)
    if name is None:
        return None
    frame = generated(load_annotations(run_files(arm["run_dir"])[name]))
    if frame.empty:
        return None
    frame = frame[frame["image_id"].isin(images)]
    if condition == PROFILES:
        if "profile" not in frame.columns:
            return None
        frame = frame[frame["profile"].notna()]
    return frame.reset_index(drop=True) if len(frame) else None


def extreme_by_image(frame: pd.DataFrame) -> pd.Series:
    return frame["score"].abs().eq(2).groupby(frame["image_id"]).mean()


def label_measures(
    frame: pd.DataFrame, n_boot: int = DEFAULT_BOOT, seed: int = DEFAULT_SEED
) -> dict:
    onehot = pd.DataFrame(np.eye(N_LABELS)[frame["score"].to_numpy() + 2])
    shares = onehot.groupby(frame["image_id"].to_numpy()).mean().to_numpy().mean(axis=0)
    extreme = bootstrap_mean(extreme_by_image(frame).to_numpy(), n_boot, seed)
    return {
        "n_annotations": int(len(frame)),
        "n_images": int(frame["image_id"].nunique()),
        **{label: float(share) for label, share in zip(SENTIMENT_ORDER, shares)},
        "extreme": extreme["estimate"], "extreme_lo": extreme["lo"], "extreme_hi": extreme["hi"],
        "neutral": float(shares[2]),
        "mean_score": float(shares @ _SCALE),
        "tags_per_annotation": float(np.mean([len(tags) for tags in frame["perceptions"]])),
    }


def profile_measures(
    frame: pd.DataFrame, n_boot: int = DEFAULT_BOOT, seed: int = DEFAULT_SEED
) -> dict:
    if frame["image_id"].nunique() < 2 or frame["profile"].nunique() < 2:
        return {}
    variance = variance_components(frame)
    out = {"profile_share": variance["share"]["profile"], "image_share": variance["share"]["image"]}
    contrasts = attribute_contrasts(frame, n_boot, seed)
    income = contrasts[contrasts["contrast"] == INCOME] if len(contrasts) else contrasts
    if len(income):
        row = income.iloc[0]
        out |= {"income_contrast": float(row["estimate"]), "income_lo": float(row["lo"]),
                "income_hi": float(row["hi"])}
    return out


def extreme_difference(
    frame: pd.DataFrame, other: pd.DataFrame, n_boot: int = DEFAULT_BOOT,
    seed: int = DEFAULT_SEED,
) -> dict | None:
    paired = pd.concat([extreme_by_image(frame), extreme_by_image(other)], axis=1).dropna()
    if paired.empty:
        return None
    return bootstrap_mean((paired.iloc[:, 0] - paired.iloc[:, 1]).to_numpy(), n_boot, seed)


def arm_table(
    arms: list[dict], images: list[str], n_boot: int = DEFAULT_BOOT, seed: int = DEFAULT_SEED
) -> pd.DataFrame:
    cache: dict[tuple, pd.DataFrame | None] = {}

    def frame_of(index: int, condition: str, think: bool) -> pd.DataFrame | None:
        key = (index, condition, think if condition == NO_PERSONA else None)
        if key not in cache:
            cache[key] = condition_frame(arms[index], condition, images, think)
        return cache[key]

    anchors: dict[tuple[str, str], int] = {}
    for index, arm in enumerate(arms):
        if arm["kind"] in (CORPUS, REFERENCE):
            anchors.setdefault((arm["model"], arm["kind"]), index)
    rows = []
    for index, arm in enumerate(arms):
        for condition in (PROFILES, NO_PERSONA):
            frame = frame_of(index, condition, arm["think"])
            if frame is None:
                continue
            row = {
                "model": arm["model"], "arm": arm["arm"], "kind": arm["kind"],
                "run": arm["run"], "condition": condition,
                **label_measures(frame, n_boot, seed),
            }
            row["finished"] = is_finished(arm, condition)
            if condition == PROFILES:
                row |= profile_measures(frame, n_boot, seed)
            for kind in (CORPUS, REFERENCE):
                anchor = anchors.get((arm["model"], kind))
                if anchor is None or anchor == index:
                    continue
                other = frame_of(anchor, condition, arm["think"])
                if other is None:
                    continue
                difference = extreme_difference(frame, other, n_boot, seed)
                if difference is not None:
                    row |= {f"extreme_minus_{kind}": difference["estimate"],
                            f"minus_{kind}_lo": difference["lo"],
                            f"minus_{kind}_hi": difference["hi"]}
            rows.append(row)
    return pd.DataFrame(rows)
