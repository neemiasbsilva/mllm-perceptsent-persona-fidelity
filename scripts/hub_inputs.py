import argparse
import hashlib
import io
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IMAGE_SETS_DIR = ROOT / "data" / "image_sets"

DATASET_REPO = "neemiasbsilva/mllm-perceptsent-persona-fidelity"
DATASET_REVISION = "8d519fb7c6f7a21aa09b805ee5d6e82815872ee5"

IMAGES_FOLDER = "raw_images"
ARCHIVE_NAME = f"{IMAGES_FOLDER}.tar"
SUMS_NAME = "SHA256SUMS"
CARD_NAME = "README.md"
OUTPUTS_FOLDER = "outputs"
KEPT_FILES = (".gitattributes",)
CODE_URL = "https://github.com/neemiasbsilva/mllm-perceptsent-persona-fidelity"


def read_ids(path: Path) -> list[str]:
    lines = (line.strip() for line in path.read_text(encoding="utf-8").splitlines())
    return [line for line in lines if line and not line.startswith("#")]


def image_set_ids(sets_dir: Path = IMAGE_SETS_DIR) -> list[str]:
    ids: set[str] = set()
    for path in sorted(sets_dir.glob("*.txt")):
        ids.update(read_ids(path))
    if not ids:
        raise SystemExit(f"no image IDs in {sets_dir}/*.txt")
    return sorted(ids)


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def checksums(image_dir: Path, ids: list[str]) -> str:
    missing = [image_id for image_id in ids if not (image_dir / f"{image_id}.jpg").is_file()]
    if missing:
        raise SystemExit(
            f"{len(missing)} of the {len(ids)} images are missing from {image_dir} "
            f"(first: {missing[0]}.jpg)"
        )
    return "".join(f"{sha256_of(image_dir / f'{image_id}.jpg')}  {image_id}.jpg\n" for image_id in ids)


def parse_checksums(text: str) -> dict[str, str]:
    entries: dict[str, str] = {}
    for line in text.splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            entries[name.lstrip("*")] = digest.lower()
    return entries


def verify(image_dir: Path, ids: list[str]) -> list[str]:
    sums_path = image_dir / SUMS_NAME
    if not sums_path.is_file():
        return [f"{sums_path} not found"]
    expected = parse_checksums(sums_path.read_text(encoding="utf-8"))
    problems: list[str] = []
    for image_id in ids:
        name = f"{image_id}.jpg"
        if name not in expected:
            problems.append(f"{name} is not listed in {SUMS_NAME}")
        elif not (image_dir / name).is_file():
            problems.append(f"{name} is missing")
        elif sha256_of(image_dir / name) != expected[name]:
            problems.append(f"{name} does not match its checksum")
    return problems


def _member(name: str, size: int) -> tarfile.TarInfo:
    info = tarfile.TarInfo(f"{IMAGES_FOLDER}/{name}")
    info.size, info.mode, info.mtime = size, 0o644, 0
    return info


def build_archive(image_dir: Path, ids: list[str], destination: Path) -> Path:
    sums = checksums(image_dir, ids).encode()
    with tarfile.open(destination, "w", format=tarfile.USTAR_FORMAT) as archive:
        for image_id in ids:
            path = image_dir / f"{image_id}.jpg"
            with open(path, "rb") as fh:
                archive.addfile(_member(path.name, path.stat().st_size), fh)
        archive.addfile(_member(SUMS_NAME, len(sums)), io.BytesIO(sums))
    return destination


def extract_archive(archive: Path, local_dir: Path) -> Path:
    with tarfile.open(archive) as tar:
        members = [
            m for m in tar.getmembers()
            if m.isfile() and Path(m.name).parts[:1] == (IMAGES_FOLDER,)
            and ".." not in Path(m.name).parts
        ]
        safety = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
        tar.extractall(local_dir, members=members, **safety)
    return Path(local_dir) / IMAGES_FOLDER


def plan_upload(remote_files: list[str]) -> tuple[list[str], list[str]]:
    upload = [ARCHIVE_NAME, CARD_NAME]
    delete = sorted(
        path for path in remote_files
        if path not in {*upload, *KEPT_FILES} and not path.startswith(f"{OUTPUTS_FOLDER}/")
    )
    return upload, delete


def dataset_card(n_images: int, n_bytes: int, sets_dir: Path = IMAGE_SETS_DIR) -> str:
    lists = ", ".join(f"`{path.name}`" for path in sorted(sets_dir.glob("*.txt")))
    return f"""---
pretty_name: PerceptSent images of the persona-fidelity runs
size_categories:
- 1K<n<10K
---

# PerceptSent images of the persona-fidelity runs

What [mllm-perceptsent-persona-fidelity]({CODE_URL}) needs and git does not hold:
the images its GPU runs annotate, and the annotations of the runs. The code, the
image-ID lists, the persona files, the ratings, the list of the tasks answered by
Brazilian annotators and the analysis tables are in that repository.

`{ARCHIVE_NAME}` holds {n_images:,} PerceptSent JPEGs ({n_bytes / 2**20:.0f} MiB) as
`{IMAGES_FOLDER}/<image_id>.jpg`, and `{IMAGES_FOLDER}/{SUMS_NAME}` with the SHA-256 of
every image in the format `sha256sum -c` reads. The images are exactly the union of the
lists in `data/image_sets/` ({lists}). That union is `fidelity.txt`: the 3,270
images rated by both annotator groups and the 26 workshop images outside them. Every
persona-profile set is inside it.

`{OUTPUTS_FOLDER}/` holds the annotations, one directory per arm, as the runs write them:
`annotations_*.jsonl`, `annotation_failures*.jsonl` and `run_manifest.json`.
`{OUTPUTS_FOLDER}/qwen-vl/` and `{OUTPUTS_FOLDER}/gemma-4-E4B-it_t01/` are the corpora of the
earlier papers on the 50 workshop images; `{OUTPUTS_FOLDER}/extension/<arm>/` and
`{OUTPUTS_FOLDER}/serving_setup/<arm>/` are the runs of this study, uploaded by
`scripts/hub_outputs.py push` as each stage ends.

## Fetch

From a clone of the code repository, with a token that can read this dataset
(`uv run hf auth login`):

```bash
uv run python scripts/hub_inputs.py pull
```

It downloads `{ARCHIVE_NAME}` at the revision the code pins, unpacks it into
`data/raw_images/`, the `IMAGE_DIR` of `.env.example`, checks every image against
`{SUMS_NAME}`. The annotations land at the same paths in the clone:

```bash
uv run python scripts/hub_outputs.py pull
```

By hand, from the root of a clone:

```bash
hf download {DATASET_REPO} --repo-type dataset --local-dir /tmp/perceptsent-hub
tar -xf /tmp/perceptsent-hub/{ARCHIVE_NAME} -C data
(cd data/{IMAGES_FOLDER} && sha256sum -c --quiet {SUMS_NAME})
cp -r /tmp/perceptsent-hub/{OUTPUTS_FOLDER} .
```

## Source

PerceptSent: C. R. Lopes, R. Minetto, M. R. Delgado and T. H. Silva, "PerceptSent -
Exploring Subjectivity in a Novel Dataset for Visual Sentiment Analysis", IEEE
Transactions on Affective Computing 14(3), 2023, doi:10.1109/TAFFC.2022.3225238. The
files keep their PerceptSent names, and their reuse follows the terms of PerceptSent.
"""


def push(args: argparse.Namespace) -> None:
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

    ids = image_set_ids(args.sets_dir)
    n_bytes = sum((args.image_dir / f"{image_id}.jpg").stat().st_size for image_id in ids)
    api = HfApi()
    remote = api.list_repo_files(args.repo, repo_type="dataset")
    upload, delete = plan_upload(remote)
    print(f"{args.repo}: upload {', '.join(upload)} ({len(ids):,} images, "
          f"{n_bytes / 2**20:.0f} MiB), delete {len(delete)} files")
    if args.dry_run:
        return

    with tempfile.TemporaryDirectory() as staging:
        archive = build_archive(args.image_dir, ids, Path(staging) / ARCHIVE_NAME)
        card = dataset_card(len(ids), n_bytes, args.sets_dir).encode()
        operations = [
            CommitOperationAdd(path_in_repo=ARCHIVE_NAME, path_or_fileobj=str(archive)),
            CommitOperationAdd(path_in_repo=CARD_NAME, path_or_fileobj=card),
            *(CommitOperationDelete(path_in_repo=path) for path in delete),
        ]
        info = api.create_commit(
            args.repo,
            operations,
            commit_message=f"Update {', '.join(upload)} ({len(ids):,} images)",
            repo_type="dataset",
        )
    print(f"revision {info.oid}")
    print(f"pin it in scripts/hub_inputs.py: DATASET_REVISION = \"{info.oid}\"")


def download(args: argparse.Namespace, filename: str) -> Path:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError, HfHubHTTPError

    try:
        return Path(hf_hub_download(
            repo_id=args.repo,
            filename=filename,
            repo_type="dataset",
            revision=args.revision,
        ))
    except (EntryNotFoundError, HfHubHTTPError) as exc:
        raise SystemExit(
            f"cannot download {filename} of {args.repo} at {args.revision}: {exc}\n"
            "Log in with a token that can read the dataset: uv run hf auth login"
        ) from exc


def pull(args: argparse.Namespace) -> None:
    if args.revision is None:
        raise SystemExit("no dataset revision pinned yet: pass --revision (e.g. main)")
    ids = image_set_ids(args.sets_dir)

    image_dir = extract_archive(download(args, ARCHIVE_NAME), args.local_dir)
    problems = verify(image_dir, ids)
    if problems:
        print(f"{len(problems)} problems under {image_dir}:", file=sys.stderr)
        for problem in problems[:20]:
            print(f"  {problem}", file=sys.stderr)
        raise SystemExit(1)

    shown = image_dir.resolve()
    if shown.is_relative_to(ROOT):
        shown = shown.relative_to(ROOT)
    print(f"{len(ids):,} images match {SUMS_NAME} at {args.revision[:12]}")
    print(f"IMAGE_DIR={shown}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Move the images of the runs through the private Hugging Face dataset."
    )
    parser.add_argument("--repo", default=DATASET_REPO, help="Dataset repo id.")
    parser.add_argument("--sets-dir", type=Path, default=IMAGE_SETS_DIR,
                        help="Folder of the image-ID lists.")
    actions = parser.add_subparsers(dest="action", required=True)

    pull_parser = actions.add_parser(
        "pull", help="Download and check the images."
    )
    pull_parser.add_argument("--revision", default=DATASET_REVISION,
                             help="Dataset commit (default: the pinned one).")
    pull_parser.add_argument("--local-dir", type=Path, default=ROOT / "data",
                             help=f"The images land in <local-dir>/{IMAGES_FOLDER}/.")
    pull_parser.set_defaults(handler=pull)

    push_parser = actions.add_parser("push", help="Pack and upload the images of the lists.")
    push_parser.add_argument("--image-dir", type=Path, required=True,
                             help="Folder with the PerceptSent JPEGs, {image_id}.jpg.")
    push_parser.add_argument("--dry-run", action="store_true",
                             help="Report what would change and upload nothing.")
    push_parser.set_defaults(handler=push)

    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
