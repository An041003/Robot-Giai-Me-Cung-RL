from types import SimpleNamespace

import pytest

from maze_robot.app.experiments import git_revision


@pytest.mark.parametrize("stdout,code,expected",[("HEAD\n",128,None),("HEAD\n",0,None),
    ("a"*40+"\n",0,"a"*40)])
def test_only_verified_git_object_ids_are_logged(monkeypatch,stdout,code,expected):
    monkeypatch.setattr("maze_robot.app.experiments.subprocess.run",
                        lambda *_,**__: SimpleNamespace(stdout=stdout,returncode=code))
    assert git_revision()==expected
