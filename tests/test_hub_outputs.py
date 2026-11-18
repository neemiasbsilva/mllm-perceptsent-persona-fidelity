import hashlib
import importlib.util
import sys
from pathlib import Path

import pytest
from huggingface_hub.hf_api import RepoFile, RepoFolder

ROOT = Path(__file__).resolve().parent.parent


def load_script():
    spec = importlib.util.spec_from_file_location("hub_outputs", ROOT / "scripts" / "hub_outputs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


hub = load_script()

RECORD = b'{"annotation_id": "a", "predicted_sentiment": "Neutral"}\n'
MANIFEST = b'{"identity": {"model": "m"}}\n'


def write(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def regular(path: str, data: bytes) -> RepoFile:
    return RepoFile(path=path, size=len(data), oid=hub.git_blob_id(data))


def lfs(path: str, data: bytes) -> RepoFile:
    return RepoFile(path=path, size=len(data), oid="pointer",
                    lfs={"size": len(data), "oid": hashlib.sha256(data).hexdigest(), "pointerSize": 130})


@pytest.fixture
def clone(tmp_path, monkeypatch):
    monkeypatch.setattr(hub, "ROOT", tmp_path)
    outputs = tmp_path / "outputs"
    write(outputs / "qwen-vl" / "annotations_baseline.jsonl", RECORD * 3)
    write(outputs / "qwen-vl" / "annotation_failures_no_persona.jsonl", b"")
    arm = outputs / "extension" / "model__bf16__t01__nothink"
    write(arm / "annotations_nationality.jsonl", RECORD * 2)
    write(arm / "run_manifest.json", MANIFEST)
    write(arm / "run.log", b"log\n")
    write(outputs / "analysis" / "per_image" / "contrasts.jsonl", RECORD)
    write(outputs / "smoke" / "model__bf16__nothink" / "annotations_baseline.jsonl", RECORD)
    write(outputs / "notes.jsonl", RECORD)
    return tmp_path


def test_run_directories_are_found_and_the_local_ones_left_out(clone):
    outputs = clone / "outputs"
    assert hub.run_dirs(outputs) == [outputs / "extension" / "model__bf16__t01__nothink",
                                     outputs / "qwen-vl"]
    arm = outputs / "extension" / "model__bf16__t01__nothink"
    assert [p.name for p in hub.run_files(arm)] == ["annotations_nationality.jsonl", "run_manifest.json"]


def test_paths_in_the_dataset_mirror_the_clone(clone):
    target = clone / "outputs" / "qwen-vl" / "annotations_baseline.jsonl"
    assert hub.path_in_repo(target) == "outputs/qwen-vl/annotations_baseline.jsonl"
    with pytest.raises(SystemExit, match="only runs in outputs/"):
        hub.path_in_repo(clone / "data" / "x.jsonl")


def test_a_snapshot_drops_only_a_line_still_being_written():
    assert hub.complete_records(RECORD * 2 + b'{"annotation_id": "b", "pred') == RECORD * 2
    assert hub.complete_records(RECORD + RECORD.rstrip(b"\n")) == RECORD * 2
    assert hub.complete_records(RECORD * 2) == RECORD * 2
    assert hub.complete_records(b"") == b""


def test_a_manifest_being_written_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="being written"):
        hub.snapshot(write(tmp_path / "run_manifest.json", b'{"identity": {'))
    assert hub.snapshot(write(tmp_path / "ok" / "run_manifest.json", MANIFEST)) == MANIFEST


def test_regular_and_lfs_files_are_compared_by_their_own_hash():
    assert hub.git_blob_id(b"hello\n") == "ce013625030ba8dba906f756967f9e9ca394464a"
    assert hub.status(RECORD, regular("a", RECORD)) == "on the Hub"
    assert hub.status(RECORD, lfs("a", RECORD)) == "on the Hub"
    assert hub.status(RECORD * 2, lfs("a", RECORD)) == "changed"
    assert hub.status(RECORD, None) == "new"


class FakeApi:
    def __init__(self, remote=(), commit="c0ffee" * 7):
        self.remote, self.commit, self.commits, self.listed = list(remote), commit, [], []

    def list_repo_tree(self, repo, path_in_repo=None, recursive=False, repo_type=None, revision=None):
        self.listed.append(revision)
        return iter([RepoFolder(path="outputs/qwen-vl", oid="tree"), *self.remote])

    def create_commit(self, repo, operations, commit_message, commit_description, repo_type):
        ops = list(operations)
        self.commits.append({op.path_in_repo: Path(op.path_or_fileobj).read_bytes() for op in ops})
        return type("Info", (), {"oid": "f00d" * 10})()

    def repo_info(self, repo, repo_type=None, revision=None):
        return type("Info", (), {"sha": self.commit})()


def run(monkeypatch, api, *argv):
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: api)
    monkeypatch.setattr(sys, "argv", ["hub_outputs.py", *argv])
    hub.main()


def test_push_uploads_only_what_the_hub_lacks(clone, monkeypatch, capsys):
    arm = clone / "outputs" / "extension" / "model__bf16__t01__nothink"
    write(arm / "annotations_nationality.jsonl", RECORD * 2 + b'{"annotation_id": "c"')
    api = FakeApi([regular("outputs/qwen-vl/annotations_baseline.jsonl", RECORD * 3),
                   lfs("outputs/extension/model__bf16__t01__nothink/run_manifest.json", b"{}\n")])
    run(monkeypatch, api, "push")

    assert api.commits == [{
        "outputs/extension/model__bf16__t01__nothink/annotations_nationality.jsonl": RECORD * 2,
        "outputs/extension/model__bf16__t01__nothink/run_manifest.json": MANIFEST,
        "outputs/qwen-vl/annotation_failures_no_persona.jsonl": b"",
    }]
    out = capsys.readouterr().out
    assert "outputs/extension/model__bf16__t01__nothink: 2 of 2 files to upload" in out
    assert "outputs/qwen-vl: 1 of 2 files to upload" in out
    assert "revision f00df00d" in out


def test_a_dry_run_or_a_push_with_nothing_new_commits_nothing(clone, monkeypatch, capsys):
    api = FakeApi()
    run(monkeypatch, api, "push", "--dry-run", str(clone / "outputs" / "qwen-vl"))
    assert api.commits == []
    assert "nothing uploaded (dry run)" in capsys.readouterr().out

    api = FakeApi([regular("outputs/qwen-vl/annotations_baseline.jsonl", RECORD * 3),
                   regular("outputs/qwen-vl/annotation_failures_no_persona.jsonl", b"")])
    run(monkeypatch, api, "push", str(clone / "outputs" / "qwen-vl"))
    assert api.commits == []
    assert "outputs/qwen-vl: 0 of 2 files to upload" in capsys.readouterr().out


def test_push_refuses_a_directory_without_runs(clone, monkeypatch):
    with pytest.raises(SystemExit, match="holds no annotations"):
        run(monkeypatch, FakeApi(), "push", str(clone / "outputs" / "missing"))


def test_pull_writes_what_is_missing_and_keeps_local_changes(clone, monkeypatch, capsys):
    import huggingface_hub

    remote = {
        "outputs/qwen-vl/annotations_baseline.jsonl": RECORD * 4,
        "outputs/qwen-vl/annotation_failures_no_persona.jsonl": b"",
        "outputs/gemma/annotations_baseline.jsonl": RECORD,
    }
    cache = clone / "cache"
    downloads = []

    def hf_hub_download(repo_id, filename, repo_type, revision):
        downloads.append((filename, revision))
        return str(write(cache / filename, remote[filename]))

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", hf_hub_download)
    api = FakeApi([lfs(name, data) for name, data in remote.items()])
    run(monkeypatch, api, "pull")

    assert downloads == [("outputs/gemma/annotations_baseline.jsonl", api.commit)]
    assert api.listed == [api.commit]
    assert (clone / "outputs" / "gemma" / "annotations_baseline.jsonl").read_bytes() == RECORD
    assert (clone / "outputs" / "qwen-vl" / "annotations_baseline.jsonl").read_bytes() == RECORD * 3
    out = capsys.readouterr().out
    assert "kept outputs/qwen-vl/annotations_baseline.jsonl" in out
    assert f"3 run files at {api.commit[:12]}: 1 written, 1 in place, 1 kept" in out

    run(monkeypatch, api, "pull", "--force", "outputs/qwen-vl")
    assert (clone / "outputs" / "qwen-vl" / "annotations_baseline.jsonl").read_bytes() == RECORD * 4
    assert "2 run files" in capsys.readouterr().out


def test_pull_names_what_it_could_not_find(clone, monkeypatch):
    with pytest.raises(SystemExit, match="no run files under outputs/nothing"):
        run(monkeypatch, FakeApi(), "pull", "outputs/nothing")


def test_check_refuses_a_read_only_token_and_runs_missing_from_the_hub(clone, monkeypatch, capsys):
    api = FakeApi()
    api.whoami = lambda: {"name": "someone", "auth": {"accessToken": {"role": "read"}}}
    with pytest.raises(SystemExit, match="read-only"):
        run(monkeypatch, api, "check")

    api.whoami = lambda: {"name": "someone", "auth": {"accessToken": {"role": "write"}}}
    with pytest.raises(SystemExit, match="2 files are not on the Hub"):
        run(monkeypatch, api, "check", str(clone / "outputs" / "qwen-vl"))

    api.remote = [regular("outputs/qwen-vl/annotations_baseline.jsonl", RECORD * 3),
                  regular("outputs/qwen-vl/annotation_failures_no_persona.jsonl", b"")]
    run(monkeypatch, api, "check", str(clone / "outputs" / "qwen-vl"))
    assert "1 run directories are on the Hub" in capsys.readouterr().out
