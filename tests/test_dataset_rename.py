from collections import Counter
from hashlib import sha256
from unittest.mock import Mock
from zipfile import ZipFile

from clearml import Dataset
from clearml.datasets.dataset import FileEntry


def test_sync_uploads_renamed_file_under_its_new_path(tmp_path):
    contents = b"same file contents"
    (tmp_path / "new.txt").write_bytes(contents)
    (tmp_path / "unchanged.txt").write_bytes(contents)
    child = Dataset.__new__(Dataset)
    child._id = "child"
    child._task = Mock(artifacts={})
    child._task.get_configuration_object_as_dict.return_value = {"0": {"job_id": "child", "parents": []}}
    child._created_task = False
    child._data_artifact_name = "data"
    child._serialize = Mock()
    child.changed_files = Counter()
    child._dataset_link_entries = {}
    child._dataset_file_entries = {
        path: FileEntry(
            relative_path=path,
            parent_dataset_id="parent",
            artifact_name="data",
            hash=sha256(contents).hexdigest(),
            size=len(contents),
        )
        for path in ("old.txt", "unchanged.txt")
    }
    uploaded = {}

    def capture_upload(artifact_object, **kwargs):
        with ZipFile(artifact_object) as archive:
            uploaded.update((name, archive.read(name)) for name in archive.namelist())
        artifact_object.unlink()
        return True

    child._task.upload_artifact.side_effect = capture_upload
    assert child.sync_folder(tmp_path) == (1, 1, 0)
    child.upload(preview=False, max_workers=1, chunk_size=1)

    assert uploaded == {"new.txt": contents}
    assert child.file_entries_dict["new.txt"].parent_dataset_id == child.id
    assert child.file_entries_dict["unchanged.txt"].parent_dataset_id == "parent"
