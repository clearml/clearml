import subprocess

import pytest

from clearml.backend_interface.task.repo.detectors import GitDetector


@pytest.mark.parametrize("from_remote", [False, True])
@pytest.mark.parametrize("driver", ["external", "textconv"])
def test_capture_staged_files_with_diff_driver(tmp_path, from_remote, driver):
    def git(*args, patch=None):
        return subprocess.check_output(["git", *args], cwd=tmp_path, input=patch)

    git("init", "-b", "main")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.com")
    git("commit", "-s", "--allow-empty", "-m", "base")
    git("checkout", "-b", "work", "--track", "main")
    if driver == "external":
        git("config", "diff.external", "echo formatted")
    else:
        (tmp_path / ".gitattributes").write_text("*.py diff=custom\n")
        git("config", "diff.custom.textconv", "echo formatted")
    for name in ("first.py", "second.py"):
        (tmp_path / name).write_text("print(42)\n")
        git("add", name)

    info = GitDetector().get_info(str(tmp_path), include_diff=True, diff_from_remote=from_remote)

    assert info.diff.count("diff --git ") == 2
    git("apply", "--cached", "--reverse", "--check", "-", patch=info.diff.encode())
