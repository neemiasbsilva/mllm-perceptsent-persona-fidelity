import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from hub_inputs import DATASET_REPO, OUTPUTS_FOLDER

ROOT = Path(__file__).resolve().parent.parent
LOCAL_ONLY = ("analysis", "smoke")
MANIFEST = "run_manifest.json"


def is_run_file(path: Path) -> bool:
    return path.is_file() and (path.suffix == ".jsonl" or path.name == MANIFEST)


def outputs_dir() -> Path:
    return ROOT / OUTPUTS_FOLDER


def path_in_repo(path: Path) -> str:
    resolved = path.resolve()
    if not resolved.is_relative_to(outputs_dir().resolve()):
        raise SystemExit(f"{path} is not under {outputs_dir()}: only runs in outputs/ go to the Hub")
    return resolved.relative_to(ROOT.resolve()).as_posix()


def run_dirs(outputs: Path) -> list[Path]:
    found = {
        path.parent for path in outputs.rglob("*")
        if is_run_file(path) and len(path.relative_to(outputs).parts) > 1
        and path.relative_to(outputs).parts[0] not in LOCAL_ONLY
    }
    return sorted(found)


def run_files(run_dir: Path) -> list[Path]:
    return sorted(path for path in run_dir.iterdir() if is_run_file(path))


def complete_records(data: bytes) -> bytes:
    end = data.rfind(b"\n") + 1
    tail = data[end:]
    if not tail.strip():
        return data
    try:
        json.loads(tail)
    except ValueError:
        return data[:end]
    return data + b"\n"


def snapshot(path: Path) -> bytes:
    data = path.read_bytes()
    if path.name != MANIFEST:
        return complete_records(data)
    try:
        json.loads(data)
    except ValueError as exc:
        raise SystemExit(f"{path} is being written ({exc}); push again in a moment") from exc
    return data


def git_blob_id(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def same_content(data: bytes, remote) -> bool:
    if remote.lfs is not None:
        return hashlib.sha256(data).hexdigest() == remote.lfs.sha256
    return git_blob_id(data) == remote.blob_id


def remote_files(api, repo: str, revision: str | None = None) -> dict:
    from huggingface_hub.errors import EntryNotFoundError
    from huggingface_hub.hf_api import RepoFile

    try:
        entries = list(api.list_repo_tree(repo, path_in_repo=OUTPUTS_FOLDER, recursive=True,
                                          repo_type="dataset", revision=revision))
    except EntryNotFoundError:
        return {}
    return {entry.path: entry for entry in entries if isinstance(entry, RepoFile)}


def status(data: bytes, remote) -> str:
    if remote is None:
        return "new"
    return "on the Hub" if same_content(data, remote) else "changed"


def push(args: argparse.Namespace) -> None:
    from huggingface_hub import CommitOperationAdd, HfApi

    dirs = [Path(path) for path in args.run_dirs] or run_dirs(outputs_dir())
    if not dirs:
        raise SystemExit(f"no run directories under {outputs_dir()}")
    api = HfApi()
    remote = remote_files(api, args.repo)
    operations, pushed = [], []
    with tempfile.TemporaryDirectory() as staging:
        for run_dir in dirs:
            files = run_files(run_dir) if run_dir.is_dir() else []
            if not files:
                raise SystemExit(f"{run_dir} holds no annotations or {MANIFEST}")
            changed = []
            for path in files:
                name, data = path_in_repo(path), snapshot(path)
                state = status(data, remote.get(name))
                if state == "on the Hub":
                    continue
                staged = Path(staging) / name
                staged.parent.mkdir(parents=True, exist_ok=True)
                staged.write_bytes(data)
                operations.append(CommitOperationAdd(path_in_repo=name, path_or_fileobj=str(staged)))
                n_lines = data.count(b"\n")
                changed.append(f"  {state:8s} {path.name} ({n_lines:,} lines)")
            print(f"{path_in_repo(run_dir)}: {len(changed)} of {len(files)} files to upload")
            for line in changed:
                print(line)
            pushed.append(path_in_repo(run_dir))
        if args.dry_run or not operations:
            print("nothing uploaded" + (" (dry run)" if args.dry_run and operations else ""))
            return
        info = api.create_commit(
            args.repo,
            operations,
            commit_message=f"Update the annotations of {len(pushed)} run directories",
            commit_description="\n".join(pushed),
            repo_type="dataset",
        )
    print(f"{args.repo}: revision {info.oid}")


def place(downloaded: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(downloaded, target)


def pull(args: argparse.Namespace) -> None:
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    commit = api.repo_info(args.repo, repo_type="dataset", revision=args.revision).sha
    prefixes = tuple(Path(prefix).as_posix().rstrip("/") + "/" for prefix in args.prefixes)
    remote = {
        name: entry for name, entry in remote_files(api, args.repo, commit).items()
        if not prefixes or name.startswith(prefixes)
    }
    if not remote:
        raise SystemExit(f"no run files under {', '.join(args.prefixes) or OUTPUTS_FOLDER} "
                         f"in {args.repo} at {commit[:12]}")
    counts = {"written": 0, "in place": 0, "kept": 0}
    for name, entry in sorted(remote.items()):
        target = ROOT / name
        if target.is_file():
            if same_content(target.read_bytes(), entry):
                counts["in place"] += 1
                continue
            if not args.force:
                counts["kept"] += 1
                print(f"kept {name}: differs from the Hub (--force replaces it)")
                continue
        place(Path(hf_hub_download(repo_id=args.repo, filename=name, repo_type="dataset",
                                   revision=commit)), target)
        counts["written"] += 1
    print(f"{len(remote)} run files at {commit[:12]}: "
          + ", ".join(f"{n} {state}" for state, n in counts.items()))


def check(args: argparse.Namespace) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    try:
        who = api.whoami()
        api.repo_info(args.repo, repo_type="dataset")
    except Exception as exc:
        raise SystemExit(f"cannot reach {args.repo}: {exc}\n"
                         "Log in with a token that can write to the dataset: uv run hf auth login")
    role = ((who.get("auth") or {}).get("accessToken") or {}).get("role")
    if role == "read":
        raise SystemExit(f"the token of {who.get('name')} is read-only; log in with a write token")
    missing = []
    if args.run_dirs:
        remote = remote_files(api, args.repo)
        for run_dir in map(Path, args.run_dirs):
            for path in run_files(run_dir) if run_dir.is_dir() else []:
                name = path_in_repo(path)
                if status(snapshot(path), remote.get(name)) != "on the Hub":
                    missing.append(name)
    if missing:
        raise SystemExit(f"{len(missing)} files are not on the Hub as they are here "
                         f"(first: {missing[0]}): uv run python scripts/hub_outputs.py push")
    print(f"OK — {who.get('name')} can push to {args.repo}"
          + (f"; {len(args.run_dirs)} run directories are on the Hub" if args.run_dirs else ""))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Move the annotations of the runs through the private Hugging Face dataset."
    )
    parser.add_argument("--repo", default=DATASET_REPO, help="Dataset repo id.")
    actions = parser.add_subparsers(dest="action", required=True)

    push_parser = actions.add_parser(
        "push", help="Upload the run files (*.jsonl, run_manifest.json) the Hub lacks."
    )
    push_parser.add_argument("run_dirs", nargs="*",
                             help="Run directories under outputs/ (default: every one).")
    push_parser.add_argument("--dry-run", action="store_true",
                             help="Report what would be uploaded and upload nothing.")
    push_parser.set_defaults(handler=push)

    pull_parser = actions.add_parser(
        "pull", help="Download the run files into outputs/, keeping local files that differ."
    )
    pull_parser.add_argument("prefixes", nargs="*",
                             help="Only paths under these, e.g. outputs/qwen-vl (default: all).")
    pull_parser.add_argument("--revision", default="main", help="Dataset revision.")
    pull_parser.add_argument("--force", action="store_true",
                             help="Replace local files that differ from the Hub.")
    pull_parser.set_defaults(handler=pull)

    check_parser = actions.add_parser(
        "check", help="Check the token can push, and that the given run directories are on the Hub."
    )
    check_parser.add_argument("run_dirs", nargs="*")
    check_parser.set_defaults(handler=check)

    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
