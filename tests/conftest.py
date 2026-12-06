"""Keeps the owner's saved performance profile and per-user state out of every test, and
resets the process-wide options around each one."""

import os
import tempfile

import pytest

_HOME = tempfile.mkdtemp(prefix="stochpylib-test-home-")
os.environ.pop("STOCHPYLIB_PROFILE", None)
os.environ["STOCHPYLIB_HOME"] = _HOME
os.environ["STOCHPYLIB_PROFILE_FILE"] = os.path.join(_HOME, "profile.json")


@pytest.fixture(autouse=True)
def _isolated_options():
    from stochpylib import _config

    _config._forget()
    yield
    _config._forget()
