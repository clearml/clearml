import math
import sys
from runpy import run_path
from unittest.mock import patch

import pytest

from clearml import Task
from clearml.backend_interface.task.populate import CreateFromFunction


@pytest.fixture
def task(monkeypatch, tmp_path):
    monkeypatch.setenv("CLEARML_CACHE_DIR", str(tmp_path))
    was_offline = Task.is_offline()
    monkeypatch.setenv("CLEARML_OFFLINE_MODE", "1")
    monkeypatch.setenv("TRAINS_OFFLINE_MODE", "1")
    Task.set_offline(True)
    try:
        task = Task.init(
            project_name="tests",
            task_name="parameter overrides",
            auto_connect_arg_parser=False,
            auto_connect_frameworks={"detect_repository": False},
            auto_connect_streams=False,
            auto_resource_monitoring=False,
        )
        try:
            yield task
        finally:
            task.close()
    finally:
        with patch("clearml.backend_api.Session._make_all_sessions_go_online"):
            Task.set_offline(was_offline)


def test_fractional_override_of_integer_default(task):
    task.connect({"subsample": 1, "nested": {"gamma": 0}}, name="Training")
    task.update_parameters({"Training/subsample": 0.5, "Training/nested/gamma": "-2.5e-1"})
    task.reload()
    with patch("clearml.task.running_remotely", return_value=True):
        params = task.connect({"subsample": 1, "nested": {"gamma": 0}}, name="Training")
        assert params == {"subsample": 0.5, "nested": {"gamma": -0.25}}

        params["subsample"] = 1
        assert params["subsample"] == 0.5

        class Training:
            subsample = 1

        assert task.connect(Training, name="Training").subsample == 0.5

    assert task.get_parameters()["Training/subsample"] == "0.5"


@pytest.mark.parametrize(("default", "override", "expected", "warn"), [
    (1, "+12", 12, False),
    (1, "0", 0, False),
    (1, "9007199254740993", 9007199254740993, False),
    (1, "10.0", 10, False),
    (1, "1e3", 1000, False),
    (1, "9007199254740993.0", 9007199254740993, False),
    (1, "1.0000000000000001", 1.0, False),
    (1, "1e-999999999999999999999", 0.0, False),
    (1, "-1e-999999999999999999999", -0.0, False),
    (1, "0e999999999999999999999", 0.0, False),
    (1, " ٠.٢٥ ", 0.25, False),
    (7, "abc", 7, True),
    (7, "0xE", 7, True),
    (7, "1__0.5", 7, True),
    (7, "nan", 7, True),
    (7, "-inf", 7, True),
    (7, "1e999", 7, True),
    (7, "", None, False),
    (False, "0.5", True, False),
    (True, "0", False, False),
    (None, "0.5", "0.5", False),
    (None, "", None, False),
    ("default", "0.5", "0.5", False),
    ("default", "", "", False),
    ([3], "[0.5]", [0.5], False),
    ((3,), "(0.5,)", (0.5,), False),
    (2**53, "inf", 2**53, True),
    (2**53 + 1, "9007199254740993", 9007199254740992.0, False),
    (sys.maxsize, "100", 100.0, False),
    (sys.maxsize, "inf", math.inf, False),
    (sys.maxsize, "nan", math.nan, False),
    (sys.maxsize, "1e999", math.inf, False),
    (-(2**53 + 3), "+INF", math.inf, False),
    (2**54 + 3, "-NaN", math.nan, False),
    (2**54 + 5, "-9e9999", -math.inf, False),
])
def test_override_conversion(task, default, override, expected, warn):
    task.set_parameter("Training/value", override)
    with patch("clearml.task.running_remotely", return_value=True), patch.object(task.log, "warning") as warning:
        value = task.connect({"value": default}, name="Training")["value"]

    assert type(value) is type(expected)
    if isinstance(expected, float) and math.isnan(expected):
        assert math.isnan(value)
    else:
        assert value == expected
        if isinstance(expected, float) and expected == 0:
            assert math.copysign(1, value) == math.copysign(1, expected)
    message = f"Failed parsing task parameter value={override} keeping default value={default}"
    assert any(call.args == (message,) for call in warning.call_args_list) is warn


@pytest.mark.skipif(not hasattr(sys, "set_int_max_str_digits"), reason="Python has no integer string length limit")
def test_integer_string_over_digit_limit(task):
    previous_limit = sys.get_int_max_str_digits()
    try:
        sys.set_int_max_str_digits(640)
        task.set_parameter("Training/value", "0" * 641)
        with patch("clearml.task.running_remotely", return_value=True):
            assert task.connect({"value": 7}, name="Training")["value"] == 7
    finally:
        sys.set_int_max_str_digits(previous_limit)


def test_integer_metadata_without_default(task):
    task.set_parameter("Training/value", "0.5", value_type=int)
    with patch("clearml.task.running_remotely", return_value=True):
        assert task.connect({"value": None}, name="Training")["value"] is None


def test_unrepresentable_integer_default(task):
    task.set_parameter("Training/value", "5")
    with patch("clearml.task.running_remotely", return_value=True), pytest.raises(OverflowError):
        task.connect({"value": 10**400}, name="Training")


@pytest.mark.parametrize("override", ["16.0", "0.5", "-2.75", "9e-2", "0.125", "2"])
def test_absl_integer_flags(task, override):
    flags = pytest.importorskip("absl.flags")
    registry = flags.FlagValues()
    flags.DEFINE_integer("batch_size", 32, "Batch size.", flag_values=registry)
    task.update_parameters({"TF_DEFINE/training/epochs": override, "TF_DEFINE/batch_size": override})
    expected = 2 if override == "2" else 32
    with patch("clearml.binding.absl_bind.running_remotely", return_value=True):
        flags.DEFINE_integer("epochs", 32, "Epoch count.", flag_values=registry, module_name="training")
        epochs = registry["epochs"].value
        registry(["training"])
    assert (type(registry.batch_size), registry.batch_size) == (int, expected)
    try:
        bool(registry["epochs"])
    except TypeError:
        expected = 32  # Newer absl rejects Flag truth tests before ClearML reads the override.
    assert (type(epochs), epochs) == (int, expected)


def report_pipeline_value(x: int = 1, untyped=1, none: int = None):
    print(type(x).__name__, x, type(untyped).__name__, untyped, type(none).__name__, none)


def test_generated_pipeline_step_keeps_integer_defaults(task, tmp_path, capsys):
    with patch.object(Task, "get_project_id", return_value=None):
        definition = CreateFromFunction.create_task_from_function(
            report_pipeline_value, project_name="tests", dry_run=True, packages=[], skip_global_imports=True,
        )
    script = tmp_path / "step.py"
    script.write_text(definition["script"]["diff"], encoding="utf-8")
    task.set_parameter("kwargs/x", "0.5", value_type=int)
    task.set_parameter("kwargs/untyped", "0.5")
    task.set_parameter("kwargs/none", "0.5", value_type=int)

    capsys.readouterr()
    with patch("clearml.Task.init", return_value=task), patch("clearml.task.running_remotely", return_value=True):
        run_path(str(script), run_name="__main__")
    assert capsys.readouterr().out.strip().endswith("int 1 int 1 NoneType None")
