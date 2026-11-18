from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

MANIFEST_NAME = "run_manifest.json"

IDENTITY_KEYS = (
    "model",
    "backend",
    "precision",
    "temperature",
    "prompt_variant",
    "published_parity",
)


class RunManifestError(RuntimeError):
    pass
def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def file_fingerprint(path: Path | str | None) -> dict | None:
    if path is None:
        return None
    target = Path(path)
    if not target.exists():
        return {"path": str(target), "missing": True}
    data = target.read_bytes()
    return {
        "path": str(target),
        "sha256": hashlib.sha256(data).hexdigest(),
        "n_lines": data.count(b"\n"),
    }


def _package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def _git(*args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args], capture_output=True, text=True, timeout=10, check=False,
            cwd=Path(__file__).resolve().parents[2],
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def environment() -> dict:
    status = _git("status", "--porcelain")
    return {
        "python": sys.version.split()[0],
        "packages": {
            name: _package_version(name)
            for name in ("torch", "transformers", "accelerate", "bitsandbytes",
                         "langchain-ollama", "langgraph")
        },
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(status) if status is not None else None,
    }


def run_identity(
    model: str,
    backend: str,
    precision: str,
    temperature: float,
    prompt_variant: str = "published",
    published_parity: bool = False,
) -> dict:
    return {
        "model": model,
        "backend": backend,
        "precision": precision if backend == "hf" else "ollama",
        "temperature": float(temperature),
        "prompt_variant": prompt_variant,
        "published_parity": bool(published_parity),
    }


def load_manifest(output_dir: Path | str) -> dict | None:
    path = Path(output_dir) / MANIFEST_NAME
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _write(output_dir: Path | str, manifest: dict) -> None:
    path = Path(output_dir) / MANIFEST_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def register_run(
    output_dir: Path | str,
    identity: dict,
    condition: str,
    think: bool | None,
    details: dict | None = None,
) -> dict:
    manifest = load_manifest(output_dir)

    if manifest is None:
        manifest = {
            "identity": identity,
            "created_utc": _now(),
            "conditions": {},
            "environment": environment(),
            "backends": {},
        }
    else:
        stored = manifest.get("identity", {})
        differing = {
            key: (stored.get(key), identity.get(key))
            for key in IDENTITY_KEYS
            if stored.get(key) != identity.get(key)
        }
        if differing:
            listing = "; ".join(
                f"{key}: directory has {old!r}, this run has {new!r}"
                for key, (old, new) in differing.items()
            )
            raise RunManifestError(
                f"{output_dir} already holds a different arm ({listing}). "
                "Annotation IDs do not encode these settings, so the run would "
                "be skipped as already done and the files would mix two "
                "settings. Use another --output-dir."
            )

    previous = manifest["conditions"].get(condition)
    if previous is not None and previous.get("think") != think:
        raise RunManifestError(
            f"{output_dir} already holds condition '{condition}' with "
            f"think={previous.get('think')!r}; this run has think={think!r}. "
            "Use another --output-dir for the other reasoning setting."
        )

    entry = dict(previous or {"first_started_utc": _now()})
    entry["think"] = think
    entry["last_started_utc"] = _now()
    entry.update(details or {})
    manifest["conditions"][condition] = entry
    manifest["environment"] = environment()
    _write(output_dir, manifest)
    return manifest


def record_backends(output_dir: Path | str, descriptions: dict) -> None:
    if not descriptions:
        return
    manifest = load_manifest(output_dir)
    if manifest is None:
        return
    manifest.setdefault("backends", {}).update(descriptions)
    _write(output_dir, manifest)


def record_summary(output_dir: Path | str, condition: str, summary: dict) -> None:
    manifest = load_manifest(output_dir)
    if manifest is None or condition not in manifest.get("conditions", {}):
        return
    manifest["conditions"][condition]["last_summary"] = summary
    _write(output_dir, manifest)
