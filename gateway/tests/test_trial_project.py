"""The toolbox must never choose a billing account, turn on APIs or create a second project on a retry."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "infra" / "toolbox"))
import trial_project  # noqa: E402


class Cloud:
    def __init__(self):
        self.calls = []
        self.created = []

    def __call__(self, *args):
        self.calls.append(args)
        if args[0] == "auth" or args[:2] == ("billing", "accounts"):
            return ["private"]
        if args[:2] == ("projects", "create"):
            assert "--no-enable-cloud-apis" in args
            self.created.append(args[2])
        elif args[:2] == ("projects", "describe"):
            return {"projectId": args[2], "lifecycleState": "ACTIVE"}
        elif args[:3] == ("billing", "projects", "describe"):
            return {"projectId": args[3], "billingEnabled": False}
        else:
            pytest.fail("unexpected action")


def test_read_only_and_repeated_creation(tmp_path, capsys):
    marker, cloud = tmp_path / "project", Cloud()
    trial_project.prepare(marker=marker, run=cloud)
    assert not marker.exists() and not cloud.created
    for _ in range(2):
        trial_project.prepare(True, marker=marker, run=cloud)
    assert cloud.created == [marker.read_text().strip()]
    assert "private" not in capsys.readouterr().out


def test_login_required_before_creating(tmp_path):
    marker = tmp_path / "project"
    with pytest.raises(SystemExit, match="login"):
        trial_project.prepare(True, marker=marker, run=lambda *args: [])
    assert not marker.exists()


def test_invalid_marker_stops_before_project_access(tmp_path):
    marker, cloud = tmp_path / "project", Cloud()
    marker.write_text("unrelated-project")
    with pytest.raises(SystemExit, match="Unexpected project"):
        trial_project.prepare(True, marker=marker, run=cloud)
    assert not any("projects" in args for args in cloud.calls)


def test_timeout_never_creates_another_project(tmp_path):
    marker, cloud = tmp_path / "project", Cloud()

    def lost_reply(*args):
        result = cloud(*args)
        if args[:2] == ("projects", "create"):
            raise TimeoutError
        return result

    with pytest.raises(TimeoutError):
        trial_project.prepare(True, marker=marker, run=lost_reply)
    trial_project.prepare(True, marker=marker, run=lost_reply)
    assert len(cloud.created) == 1


def test_definite_quota_rejection_releases_the_marker(tmp_path, monkeypatch):
    marker, cloud = tmp_path / "project", Cloud()
    failure = trial_project.subprocess.CompletedProcess([], 1, "", "You have exceeded your allotted project quota.")
    monkeypatch.setattr(trial_project.subprocess, "run", lambda *a, **kw: failure)

    def quota_full(*args):
        if args[:2] == ("projects", "create"):
            return trial_project.gcloud(*args)
        return cloud(*args)

    with pytest.raises(trial_project.ProjectQuotaExceeded, match="project quota"):
        trial_project.prepare(True, marker=marker, run=quota_full)
    assert not marker.exists() and len(list(tmp_path.glob("*.quota-rejected"))) == 1
    trial_project.prepare(True, marker=marker, run=cloud)
    assert marker.read_text().strip() == cloud.created[0]
