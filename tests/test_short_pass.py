"""--short N:T, the watcher's second full search over shorter windows."""
import argparse

import pytest

from kreutz import live


def test_short_takes_frames_and_threshold():
    assert live.orbit_long("4:7.0") == (4, 7.0)
    with pytest.raises(argparse.ArgumentTypeError):
        live.orbit_long("4")
    with pytest.raises(argparse.ArgumentTypeError):
        live.orbit_long("1:7.0")
    assert live.SHORT_SEP_PX >= live.ORBIT_SEP_PX  # a short candidate beside a first-pass one is the same object
