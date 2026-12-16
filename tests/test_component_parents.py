from threading import Event
from unittest.mock import Mock

import pytest

from clearml.automation.controller import PipelineDecorator
from clearml.utilities.proxy_object import LazyEvalWrapper


@pytest.mark.parametrize("failed", [False, True])
def test_component_waits_for_explicit_parent_without_consuming_output(monkeypatch, failed):
    pipeline = Mock()
    pipeline._nodes = {
        "train": PipelineDecorator.Node(name="train"),
        "publish": PipelineDecorator.Node(name="publish", parents=["train"]),
        "independent": PipelineDecorator.Node(name="independent"),
    }
    pipeline._component_launch_threads = {}
    pipeline._abort_running_steps_on_failure = False
    pipeline._update_node_status.side_effect = lambda node: PipelineDecorator._update_node_status(pipeline, node)
    monkeypatch.setattr(PipelineDecorator, "_final_failure", {"train": failed})
    pipeline._find_executed_node_leaves.return_value = []
    monkeypatch.setattr(PipelineDecorator, "_singleton", pipeline)
    monkeypatch.setattr(LazyEvalWrapper, "_remote_reference_calls", [])
    for attr in ("_retries", "_retries_callbacks", "_ref_lazy_loader_id_to_node_name", "_add_to_evaluated_return_values"):
        monkeypatch.setattr(PipelineDecorator, attr, {})

    release = Event()
    started = Event()
    order = []

    def launch(node):
        if node.name == "train":
            started.set()
            release.wait(timeout=5)
            node.job = Mock()
            node.job.is_running.return_value = node.job.is_pending.return_value = False
            node.job.is_completed.return_value = not failed
            node.job.is_failed.return_value = failed
            node.job.status.return_value = "failed" if failed else "completed"
            node.job.wait.side_effect = lambda **kwargs: order.append("finished")
        else:
            order.append(node.name)
            node.executed = node.name

    pipeline._launch_node.side_effect = launch

    @PipelineDecorator.component()
    def train():
        pass

    @PipelineDecorator.component(parents=["train"])
    def publish():
        pass

    @PipelineDecorator.component()
    def independent():
        pass

    train()
    try:
        assert started.wait(timeout=5)
        result = publish()
        independent()._remoteref()
    finally:
        release.set()
    if failed:
        pipeline._component_launch_threads["publish"].join(timeout=5)
        assert pipeline._nodes["publish"].skip_job
        assert order == ["independent", "finished"]
    else:
        result._remoteref()
        assert order == ["independent", "finished", "publish"]
