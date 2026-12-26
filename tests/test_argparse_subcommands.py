from argparse import SUPPRESS, ArgumentParser
from unittest.mock import Mock

import pytest

from clearml.backend_interface.task.args import _Arguments
from clearml.binding.args import PatchArgumentParser, get_argparser_last_args


def _parser():
    parser = ArgumentParser()
    commands = parser.add_subparsers(dest="command")
    fit = commands.add_parser("fit", aliases=["train"])
    fit.add_argument("-R", "--exec-remotely", action="store_true")
    fit.add_argument("--source-path")
    fit.add_argument("--hidden", default=SUPPRESS)
    fit.set_defaults(func="train")
    commands.add_parser("test").set_defaults(func="evaluate", test_only=True)
    return parser


@pytest.mark.parametrize("parse, command", [("parse_args", "fit"), ("parse_known_args", "train")])
def test_subcommand_round_trip_without_remote_argv(monkeypatch, parse, command):
    monkeypatch.setattr(PatchArgumentParser, "_last_arg_parser", [])
    monkeypatch.setattr(PatchArgumentParser, "_last_parsed_args", [])
    monkeypatch.setattr(PatchArgumentParser, "_calling_current_task", False)
    monkeypatch.setattr(PatchArgumentParser, "_current_task", None)
    monkeypatch.setattr("clearml.config.running_remotely", lambda: False)
    monkeypatch.setattr("clearml.backend_interface.task.args.Session.check_min_api_version", lambda *_: True)
    local = _parser()
    parsed = getattr(local, parse)([command, "-R"])
    # The task may be initialized after user code has changed the namespace.
    namespace = parsed[0] if parse == "parse_known_args" else parsed
    namespace.command = "changed"
    _, captured = get_argparser_last_args()[-1]
    task = Mock()
    arguments = _Arguments(task)
    arguments.copy_defaults_from_argparse(local, parsed_args=captured)
    parameters = task.update_parameters.call_args[0][0]
    assert parameters["Args/command"] == command

    # A worker receives task parameters but no command-line arguments.
    arguments.exclude_parser_args({"*": True})
    task.get_parameters.return_value = parameters
    task._connect_argparse.side_effect = lambda parser, **kw: arguments.copy_to_parser(parser, kw["parsed_args"])
    monkeypatch.setattr(PatchArgumentParser, "_current_task", task)
    monkeypatch.setattr("clearml.config.running_remotely", lambda: True)
    remote = getattr(_parser(), parse)([])
    if parse == "parse_known_args":
        remote, remaining = remote
        assert remaining == []

    assert vars(remote) == {"command": command, "func": "train", "exec_remotely": True, "source_path": None}
