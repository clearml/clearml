import numpy as np
import pytest

from clearml.utilities.plotly_reporter import create_value_matrix


@pytest.mark.parametrize("axis", ["x", "y"])
def test_heatmap_string_labels_are_categorical(axis):
    plot = create_value_matrix(np.array([[88, 34], [3, 72]]), **{f"{axis}labels": ["pos", "0"]})

    assert plot["data"][0][axis] == ["pos", "0"]
    assert plot["layout"][f"{axis}axis"]["type"] == "category"
    assert "type" not in plot["layout"]["yaxis" if axis == "x" else "xaxis"]


def test_heatmap_explicit_axis_type_overrides_default():
    plot = create_value_matrix(
        np.array([[88, 34], [3, 72]]),
        xlabels=["2026-01-01", "2026-01-02"],
        layout_config={"xaxis": {"type": "date"}},
    )

    assert plot["layout"]["xaxis"]["type"] == "date"
