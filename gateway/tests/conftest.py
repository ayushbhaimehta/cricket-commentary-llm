"""Fixtures for the gateway tests.

    pytest gateway/tests                     uses the emulator if it is running, skips the tests that need it if not
    pytest gateway/tests --emulator=start    creates the container, and removes it at the end if it was created here
    pytest gateway/tests --emulator=require  for CI: fails instead of skipping
    pytest gateway/tests --backup=own        the few tests for a second model of our own as the backup, instead of Gemini. A run of its
                                             own, because the gateway keeps its settings for five minutes: use a new container

Tests marked `waits` need a quota window or the 30 second skip to pass and run last: `-m "not waits"` leaves them out.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from emulator import Emulator, EmulatorError, build_workspace  # noqa: E402
from harness import Gateway  # noqa: E402
from keys import KeyPair  # noqa: E402
from stubs import Stubs  # noqa: E402
from testdata import TestData  # noqa: E402


def pytest_addoption(parser):
    parser.addoption("--emulator", choices=["auto", "start", "require"], default=os.environ.get("GATEWAY_EMULATOR", "auto"), help="see gateway/tests/conftest.py")

    parser.addoption("--backup", choices=["gemini", "own"], default="gemini", help="see gateway/tests/conftest.py")


def pytest_configure(config):
    config.addinivalue_line("markers", "design(text): the words of gateway/DESIGN.md this test proves; test_helpers.py checks that they are still there")
    config.addinivalue_line("markers", "beyond_design(why): not stated in gateway/DESIGN.md; says where the expectation comes from")
    config.addinivalue_line("markers", "waits: has to let time pass, runs last")
    config.addinivalue_line("markers", "own_backup: runs only with --backup=own")


def pytest_collection_modifyitems(config, items):
    own = config.getoption("--backup") == "own"
    other = [item for item in items if (item.get_closest_marker("own_backup") is not None) != own]
    config.hook.pytest_deselected(items=other)
    items[:] = [item for item in items if item not in other]
    items.sort(key=lambda item: item.get_closest_marker("waits") is not None)


@pytest.fixture(scope="session")
def installed_gateway(request, tmp_path_factory):
    mode, emulator, created = request.config.getoption("--emulator"), Emulator(), False
    try:
        info = emulator.inspect()
        if mode == "start":
            created = info is None
            emulator.start()
        elif info is None or not info["State"]["Running"]:
            raise EmulatorError("the emulator is not running; start it with: python gateway/tests/emulator.py start")
    except EmulatorError as e:
        if mode == "auto":
            pytest.skip(str(e))
        raise
    try:
        # Tests may be pointed at a workspace that was built before, e.g. to compare two builds.
        workspace = Path(os.environ["GATEWAY_WORKSPACE"]) if os.environ.get("GATEWAY_WORKSPACE") else build_workspace(
            tmp_path_factory.mktemp("workspace"), own_backup=request.config.getoption("--backup") == "own")
        with Stubs() as stubs:
            gateway = Gateway(emulator, stubs, TestData.from_workspace(workspace, KeyPair(emulator.key_folder())), workspace)
            gateway.install()
            yield gateway
    finally:
        if created:
            emulator.stop()


@pytest.fixture
def gw(installed_gateway) -> Gateway:
    """The gateway with all stubs back to normal and nothing recorded."""
    return installed_gateway.ready()
