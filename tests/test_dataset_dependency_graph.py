from unittest.mock import Mock

import pytest

from clearml import Dataset


@pytest.fixture
def dataset():
    # The child keeps its parents' IDs even after their files have been removed.
    dataset = Dataset.__new__(Dataset)
    dataset._id = "child"
    dataset._dependency_graph = {"root": [], "left": ["root"], "right": ["root"], "child": ["left", "right"]}
    dataset._dataset_file_entries = {}
    dataset._dataset_link_entries = {}
    dataset._task = Mock()
    dataset._update_dependency_graph()
    return dataset


def test_dependency_graph_includes_ancestors_without_files(dataset):
    dataset._task.get_configuration_object_as_dict.return_value = {
        "0": {"job_id": "root", "parents": []},
        "1": {"job_id": "left", "parents": ["0"]},
        "2": {"job_id": "right", "parents": ["0"]},
        "3": {"job_id": "child", "parents": ["1", "2"]},
    }

    graph = dataset.get_dependency_graph()
    assert graph == {"root": [], "left": ["root"], "right": ["root"], "child": ["left", "right"]}
    graph["child"].clear()
    assert dataset._dependency_graph == {"child": ["left", "right"]}


@pytest.mark.parametrize(
    "structure",
    [
        None,
        {},
        {"0": {"job_id": "child", "parents": ["missing"]}},
        {"0": {"job_id": "other", "parents": []}},
    ],
)
def test_dependency_graph_without_usable_structure(dataset, structure):
    dataset._task.get_configuration_object_as_dict.return_value = structure

    graph = dataset.get_dependency_graph()
    assert graph == {"child": ["left", "right"]}
    graph["child"].clear()
    assert dataset._dependency_graph == {"child": ["left", "right"]}
