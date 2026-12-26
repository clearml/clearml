import re
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from clearml.backend_api.services import models, projects, tasks
from clearml.backend_interface.task.task import Task as BackendTask
from clearml.backend_interface.util import (
    get_existing_project,
    get_or_create_project,
    rename_project,
)
from clearml.model import Model
from clearml.task import Task


class FakeProjectSession:
    """Mimics ClearML server project creation/lookup where leading '/' is stripped on create."""

    def __init__(self):
        self.projects = {}
        self.next_id = 1
        self.create_calls = 0
        self.get_all_names = []
        self.update_calls = []

    def send(self, req, **kwargs):
        if isinstance(req, projects.GetAllRequest):
            self.get_all_names.append(req.name)
            pattern = re.compile(req.name)
            matched = [
                SimpleNamespace(id=pid, name=name, system_tags=[], to_dict=lambda p=pid, n=name: {"id": p, "name": n})
                for name, pid in self.projects.items()
                if pattern.match(name)
            ]
            return SimpleNamespace(response=SimpleNamespace(projects=matched))

        if isinstance(req, projects.CreateRequest):
            self.create_calls += 1
            normalized = req.name.lstrip("/")
            if normalized in self.projects:
                raise RuntimeError(
                    f"Action failed <400/801: projects.create/v1.0 "
                    f"(Project with the same name already exists: name={normalized})>"
                )
            pid = f"proj-{self.next_id}"
            self.next_id += 1
            self.projects[normalized] = pid
            return SimpleNamespace(response=SimpleNamespace(id=pid))

        if isinstance(req, projects.UpdateRequest):
            self.update_calls.append(req)
            if req.name is not None:
                for old_name, pid in list(self.projects.items()):
                    if pid == req.project:
                        del self.projects[old_name]
                        self.projects[req.name.lstrip("/")] = pid
                        break
            return SimpleNamespace(response=SimpleNamespace(updated=1))

        raise AssertionError(f"Unexpected request: {type(req)}")


def test_get_or_create_project_repeated_with_leading_slash():
    session = FakeProjectSession()
    project_name = "/tmp/test/runs/optuna_202606012"

    first_id = get_or_create_project(session, project_name)
    second_id = get_or_create_project(session, project_name)

    assert first_id == second_id
    assert session.create_calls == 1
    assert session.projects == {"tmp/test/runs/optuna_202606012": first_id}


def test_get_or_create_project_multiple_leading_slashes_and_normal_name():
    session = FakeProjectSession()

    p1 = get_or_create_project(session, "///nested/project")
    p2 = get_or_create_project(session, "nested/project")
    p3 = get_or_create_project(session, "/nested/project")

    assert p1 == p2 == p3
    assert session.create_calls == 1


def test_get_existing_project_and_rename_with_leading_slash():
    session = FakeProjectSession()
    pid = get_or_create_project(session, "/my/project")

    assert get_existing_project(session, "/my/project") == pid
    assert get_existing_project(session, "my/project") == pid
    assert get_existing_project(session, "") == ""

    assert rename_project(session, "/my/project", "/renamed/project") is True
    assert session.update_calls[-1].name == "renamed/project"
    assert get_existing_project(session, "/renamed/project") == pid


def test_backend_task_get_project_id_and_set_project_leading_slash():
    session = FakeProjectSession()
    pid = get_or_create_project(session, "team/proj")

    with patch.object(BackendTask, "_get_default_session", return_value=session), patch.object(
        BackendTask, "_send", side_effect=lambda sess, req, **kw: sess.send(req)
    ):
        assert BackendTask.get_project_id("/team/proj") == pid
        assert BackendTask.get_project_id("team/proj") == pid

    dummy = MagicMock()
    dummy._is_remote_main_task.return_value = False
    dummy.send.side_effect = session.send
    result = BackendTask.set_project(dummy, project_name="/team/proj")
    assert result is None
    dummy._set_task_property.assert_called_once_with("project", pid)
    dummy._edit.assert_called_once_with(project=pid)


def test_task_get_task_and_query_tasks_leading_slash():
    session = FakeProjectSession()
    pid = get_or_create_project(session, "team/proj")

    def fake_send(sess, req, **kw):
        if isinstance(req, projects.GetAllRequest):
            return session.send(req)
        if isinstance(req, tasks.GetAllRequest):
            assert req.project == [pid]
            return SimpleNamespace(response=SimpleNamespace(tasks=[]))
        raise AssertionError(f"Unexpected request: {type(req)}")

    with patch.object(Task, "_get_default_session", return_value=session), patch.object(
        Task, "_send", side_effect=fake_send
    ):
        assert Task._Task__get_task(project_name="/team/proj", task_name="t1") is None
        assert Task._query_tasks(project_name="/team/proj", task_name="t1") == []

    # When exact_match_regex_flag=False, raw regex is preserved as-is.
    raw_names = []

    def capture_send(sess, req, **kw):
        if isinstance(req, projects.GetAllRequest):
            raw_names.append(req.name)
            return SimpleNamespace(response=SimpleNamespace(projects=[]))
        raise AssertionError(f"Unexpected request: {type(req)}")

    with patch.object(Task, "_get_default_session", return_value=session), patch.object(
        Task, "_send", side_effect=capture_send
    ):
        assert Task._query_tasks(project_name="/raw/regex.*", exact_match_regex_flag=False) == []
        assert raw_names == ["/raw/regex.*"]


def test_model_query_models_leading_slash():
    session = FakeProjectSession()
    pid = get_or_create_project(session, "team/proj")

    class FakeModelSession:
        def send(self, req, **kwargs):
            if isinstance(req, projects.GetAllRequest):
                return session.send(req)
            if isinstance(req, models.GetAllRequest):
                assert req.project == [pid]
                return SimpleNamespace(response=SimpleNamespace(models=[]))
            raise AssertionError(f"Unexpected request: {type(req)}")

    with patch("clearml.model._Model._get_default_session", return_value=FakeModelSession()):
        assert Model.query_models(project_name="/team/proj") == []
