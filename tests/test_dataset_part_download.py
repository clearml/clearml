from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from zipfile import ZipFile

from clearml import Dataset
from clearml.datasets.dataset import FileEntry


def test_download_part_after_restoring_an_ancestor_file(tmp_path, monkeypatch):
    monkeypatch.setenv("CLEARML_CACHE_DIR", str(tmp_path / "cache"))
    datasets = {}
    structure = {
        "0": {"job_id": "root", "parents": []},
        "1": {"job_id": "removed", "parents": ["0"]},
        "2": {"job_id": "restored", "parents": ["1"]},
    }
    for version in structure.values():
        dataset = Dataset.__new__(Dataset)
        dataset._id = version["job_id"]
        dataset._dataset_file_entries = {}
        dataset._dataset_link_entries = {}
        dataset._dependency_chunk_lookup = {"root": 2, "removed": 0, "restored": 1}
        dataset._task = Mock(artifacts={})
        dataset._task.get_status.return_value = "completed"
        dataset._task.get_configuration_object_as_dict.return_value = structure
        datasets[dataset.id] = dataset
    monkeypatch.setattr(Dataset, "get", lambda dataset_id, **kwargs: datasets[dataset_id])

    # The root's first chunk contains a different file.
    other_archive = tmp_path / "root-first.zip"
    with ZipFile(other_archive, "w") as contents:
        contents.writestr("other.txt", b"other")
    datasets["root"]._task.artifacts["data"] = SimpleNamespace(url=str(other_archive))
    for owner, artifact in [("root", "data_001"), ("restored", "data")]:
        archive = tmp_path / (owner + ".zip")
        with ZipFile(archive, "w") as contents:
            contents.writestr("restored.txt", b"abc")
        datasets[owner]._task.artifacts[artifact] = SimpleNamespace(url=str(archive))
        datasets[owner]._dataset_file_entries["restored.txt"] = FileEntry(
            relative_path="restored.txt", hash="abc-hash", parent_dataset_id=owner, size=3, artifact_name=artifact
        )

    # The second part selects chunk 1 of the root, even though the restored
    # version originally stored the same bytes in its own chunk 0.
    downloaded = datasets["restored"].get_local_copy(part=1, num_parts=3, max_workers=1, use_soft_links=False)
    assert (Path(downloaded) / "restored.txt").read_bytes() == b"abc"
    assert not (Path(downloaded) / "other.txt").exists()


def test_repair_uses_the_ancestors_storage_reference(monkeypatch):
    child = Dataset.__new__(Dataset)
    child._id = "child"
    child._task = Mock()
    child._task.get_configuration_object_as_dict.return_value = {
        "0": {"job_id": "parent", "parents": []},
        "1": {"job_id": "child", "parents": ["0"]},
    }
    child._dataset_file_entries = {
        key: FileEntry(hash="same", parent_dataset_id="child", artifact_name="data_001")
        for key in ("inherited", "changed", "legacy")
    }
    parent = Mock(id="parent")
    parent._dataset_file_entries = {
        "inherited": FileEntry(hash="same", parent_dataset_id="owner", artifact_name="data_002"),
        "changed": FileEntry(hash="different", parent_dataset_id="parent", artifact_name="data"),
        "legacy": FileEntry(hash="same", parent_dataset_id="parent"),
    }
    monkeypatch.setattr(Dataset, "get", lambda dataset_id, **kwargs: parent)

    child._fix_dataset_files_parents()
    locations = {key: (entry.parent_dataset_id, entry.artifact_name) for key, entry in child.file_entries_dict.items()}
    assert locations == {
        "inherited": ("owner", "data_002"),
        "changed": ("child", "data_001"),
        "legacy": ("child", "data_001"),
    }
