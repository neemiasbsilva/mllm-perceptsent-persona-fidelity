import importlib.util
import io
import json
import sys
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def load_script():
    spec = importlib.util.spec_from_file_location("hub_inputs", ROOT / "scripts" / "hub_inputs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


hub = load_script()


def write_images(folder: Path, ids: list[str]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for image_id in ids:
        (folder / f"{image_id}.jpg").write_bytes(b"\xff\xd8\xff" + image_id.encode())


def write_sets(folder: Path, sets: dict[str, list[str]]) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for name, ids in sets.items():
        (folder / f"{name}.txt").write_text("# comment\n" + "\n".join(ids) + "\n\n")
    return folder


def test_the_committed_lists_add_up_to_the_fidelity_set():
    fidelity = ROOT / "data" / "image_sets" / "fidelity.txt"
    if not fidelity.exists():
        pytest.skip("image sets not built")
    assert hub.image_set_ids() == sorted(hub.read_ids(fidelity))
    assert len(hub.image_set_ids()) == 3296


def test_ids_are_the_sorted_union_of_the_lists(tmp_path):
    sets = write_sets(tmp_path / "sets", {"a": ["b2", "a1"], "b": ["a1", "c3"]})
    assert hub.image_set_ids(sets) == ["a1", "b2", "c3"]
    with pytest.raises(SystemExit, match="no image IDs"):
        hub.image_set_ids(tmp_path / "empty")


def test_checksums_verify_and_catch_every_kind_of_damage(tmp_path):
    ids = ["a1", "b2", "c3"]
    images = tmp_path / "raw_images"
    write_images(images, ids)
    (images / hub.SUMS_NAME).write_text(hub.checksums(images, ids))
    assert hub.verify(images, ids) == []

    (images / "a1.jpg").write_bytes(b"changed")
    (images / "b2.jpg").unlink()
    assert hub.verify(images, [*ids, "d4"]) == [
        "a1.jpg does not match its checksum",
        "b2.jpg is missing",
        f"d4.jpg is not listed in {hub.SUMS_NAME}",
    ]
    (images / hub.SUMS_NAME).unlink()
    assert hub.verify(images, ids) == [f"{images / hub.SUMS_NAME} not found"]


def test_checksums_refuse_a_missing_image(tmp_path):
    write_images(tmp_path, ["a1"])
    with pytest.raises(SystemExit, match="1 of the 2 images are missing"):
        hub.checksums(tmp_path, ["a1", "b2"])


def test_checksums_read_both_sha256sum_modes():
    text = "AB12  a1.jpg\ncd34 *b2.jpg\n\n"
    assert hub.parse_checksums(text) == {"a1.jpg": "ab12", "b2.jpg": "cd34"}


def test_the_archive_is_reproducible_and_unpacks_to_checked_images(tmp_path):
    ids = ["a1", "b2"]
    write_images(tmp_path / "source", ids)
    first = hub.build_archive(tmp_path / "source", ids, tmp_path / "first.tar")
    (tmp_path / "source" / "a1.jpg").touch()
    second = hub.build_archive(tmp_path / "source", ids, tmp_path / "second.tar")
    assert first.read_bytes() == second.read_bytes()

    with tarfile.open(first) as tar:
        assert tar.getnames() == ["raw_images/a1.jpg", "raw_images/b2.jpg",
                                  f"raw_images/{hub.SUMS_NAME}"]
    image_dir = hub.extract_archive(first, tmp_path / "data")
    assert image_dir == tmp_path / "data" / "raw_images"
    assert hub.verify(image_dir, ids) == []


def test_unpacking_takes_nothing_from_outside_the_images_folder(tmp_path):
    archive = tmp_path / "odd.tar"
    with tarfile.open(archive, "w") as tar:
        for name in ("raw_images/a1.jpg", "notes.txt", "raw_images/../escape.jpg"):
            info = tarfile.TarInfo(name)
            info.size = 3
            tar.addfile(info, io.BytesIO(b"abc"))
    hub.extract_archive(archive, tmp_path / "data")
    found = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file())
    assert found == ["data/raw_images/a1.jpg", "odd.tar"]


REMOTE = [".gitattributes", "README.md", "raw_images/a1.jpg", f"raw_images/{hub.SUMS_NAME}",
          "raw_images.tar", "notes.txt", "data/private/br_assignment_hashes.json",
          "outputs/qwen-vl/annotations_baseline.jsonl", "outputs/extension/arm/run_manifest.json"]


def test_a_push_leaves_the_archive_and_the_card_and_keeps_a_br_list_and_the_runs():
    upload, delete = hub.plan_upload(REMOTE)
    assert upload == ["raw_images.tar", "README.md"]
    assert delete == ["notes.txt", "raw_images/SHA256SUMS", "raw_images/a1.jpg"]


def test_the_br_list_goes_up_only_when_asked():
    upload, delete = hub.plan_upload(REMOTE, with_br_hashes=True)
    assert upload == ["raw_images.tar", "data/private/br_assignment_hashes.json", "README.md"]
    assert delete == ["notes.txt", "raw_images/SHA256SUMS", "raw_images/a1.jpg"]


def test_the_card_counts_the_images_and_the_br_tasks_it_holds(tmp_path):
    sets = write_sets(tmp_path / "sets", {"fidelity": ["a1"], "profiles_0050": ["a1"]})
    card = hub.dataset_card(3296, 310_093_201, None, sets)
    assert "3,296 PerceptSent JPEGs (296 MiB)" in card
    assert "`fidelity.txt`, `profiles_0050.txt`" in card
    assert "br_assignment_hashes" not in card and "Brazilian" not in card
    assert "`outputs/extension/<arm>/`" in card
    assert "uv run python scripts/hub_outputs.py pull" in card
    card = hub.dataset_card(3296, 310_093_201, 992, sets)
    assert "hashes of the 992 PerceptSent tasks" in card
    assert "stays private" in card
    assert "cp /tmp/perceptsent-hub/data/private/br_assignment_hashes.json" in card


def write_br_list(path: Path, hashes: list[str], n: int | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"description": "BR tasks", "n": len(hashes) if n is None else n,
                                "assignment_hashes": hashes}))
    return path


def test_the_br_list_is_checked_before_it_is_used(tmp_path):
    assert hub.check_br_hashes(write_br_list(tmp_path / "ok.json", ["a", "b"])) == 2
    with pytest.raises(SystemExit, match="damaged"):
        hub.check_br_hashes(write_br_list(tmp_path / "short.json", ["a"], n=992))
    with pytest.raises(SystemExit, match="damaged"):
        hub.check_br_hashes(write_br_list(tmp_path / "twice.json", ["a", "a"]))
    (tmp_path / "bad.json").write_text("{")
    with pytest.raises(SystemExit, match="not a BR task list"):
        hub.check_br_hashes(tmp_path / "bad.json")


def test_a_different_local_br_list_is_kept_unless_forced(tmp_path):
    downloaded = write_br_list(tmp_path / "hub.json", ["a", "b"])
    target = tmp_path / "data" / "private" / "br.json"
    assert hub.restore(downloaded, target) == "written"
    assert hub.restore(downloaded, target) == "already in place"
    write_br_list(target, ["c"])
    with pytest.raises(SystemExit, match="--force"):
        hub.restore(downloaded, target)
    assert json.loads(target.read_text())["assignment_hashes"] == ["c"]
    assert hub.restore(downloaded, target, force=True) == "written"
    assert target.read_bytes() == downloaded.read_bytes()


def fake_download(tmp_path, ids, sums=None, with_br=True):
    from huggingface_hub.errors import EntryNotFoundError

    source = tmp_path / "source"
    write_images(source, ids)
    files = {"raw_images.tar": hub.build_archive(source, ids, tmp_path / "cached.tar")}
    if with_br:
        files[hub.BR_HASHES] = write_br_list(tmp_path / "cached.json", ["h1", "h2", "h3"])
    if sums is not None:
        with tarfile.open(files["raw_images.tar"], "a") as tar:
            info = tarfile.TarInfo(f"raw_images/{hub.SUMS_NAME}")
            info.size = len(sums)
            tar.addfile(info, io.BytesIO(sums))
    calls = []

    def hf_hub_download(**kwargs):
        calls.append(kwargs)
        if kwargs["filename"] not in files:
            raise EntryNotFoundError(f"{kwargs['filename']} is not in the dataset")
        return str(files[kwargs["filename"]])

    return hf_hub_download, calls


def run_pull(monkeypatch, tmp_path, sets, download, revision):
    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(hub, "ROOT", tmp_path / "clone")
    monkeypatch.setattr(sys, "argv", ["hub_inputs.py", "--sets-dir", str(sets), "pull",
                                      "--revision", revision, "--local-dir", str(tmp_path / "data")])
    hub.main()


def test_pull_fetches_the_pinned_files_and_checks_them(tmp_path, monkeypatch, capsys):
    ids = ["a1", "b2"]
    sets = write_sets(tmp_path / "sets", {"fidelity": ids})
    download, calls = fake_download(tmp_path, ids)
    run_pull(monkeypatch, tmp_path, sets, download, "0123456789abcdef")

    assert [call["filename"] for call in calls] == ["raw_images.tar", hub.BR_HASHES]
    assert {call["revision"] for call in calls} == {"0123456789abcdef"}
    assert {call["repo_type"] for call in calls} == {"dataset"}
    restored = tmp_path / "clone" / "data" / "private" / "br_assignment_hashes.json"
    assert json.loads(restored.read_text())["n"] == 3
    out = capsys.readouterr().out
    assert "2 images match SHA256SUMS at 0123456789ab" in out
    assert f"{hub.BR_HASHES}: 3 BR tasks, written" in out
    assert f"IMAGE_DIR={(tmp_path / 'data' / 'raw_images').resolve()}" in out


def test_pull_goes_on_without_a_br_list_the_dataset_lacks(tmp_path, monkeypatch, capsys):
    sets = write_sets(tmp_path / "sets", {"fidelity": ["a1"]})
    download, calls = fake_download(tmp_path, ["a1"], with_br=False)
    run_pull(monkeypatch, tmp_path, sets, download, "0123456789abcdef")

    assert [call["filename"] for call in calls] == ["raw_images.tar", hub.BR_HASHES]
    assert not (tmp_path / "clone" / "data" / "private").exists()
    out = capsys.readouterr().out
    assert "1 images match SHA256SUMS" in out
    assert f"{hub.BR_HASHES}: not in the dataset at 0123456789ab" in out


def test_pull_fails_on_a_damaged_image(tmp_path, monkeypatch):
    sets = write_sets(tmp_path / "sets", {"fidelity": ["a1"]})
    download, calls = fake_download(tmp_path, ["a1"], sums=f"{'0' * 64}  a1.jpg\n".encode())
    with pytest.raises(SystemExit) as failed:
        run_pull(monkeypatch, tmp_path, sets, download, "main")
    assert failed.value.code == 1
    assert [call["filename"] for call in calls] == ["raw_images.tar"]
