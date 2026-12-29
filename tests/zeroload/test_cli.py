import numpy as np
import pytest

from tests.zeroload.conftest import write_safetensors
from zeromodels.conversion.zeroload import Checkpoint
from zeromodels.conversion.zeroload.__main__ import main


@pytest.fixture
def path(tmp_path):
    return write_safetensors(
        tmp_path / "model.safetensors", {"a": np.ones((4, 5), "float32")}
    )


def test_show(path, tmp_path, capsys):
    assert main(["show", str(path), "--names"]) == 0
    assert "a  float32[4, 5]" in capsys.readouterr().out
    plan = Checkpoint(path).compile(lambda c: {"b": c["a"].T})
    plan.save(tmp_path / "m.zmap")
    assert main(["show", str(tmp_path / "m.zmap"), "--names"]) == 0
    assert "b  float32[5, 4]" in capsys.readouterr().out


def test_errors_are_short(capsys):
    assert main(["show", "nowhere"]) == 1
    assert "zeroload: 'nowhere' is not a path" in capsys.readouterr().err
    assert main(["plan", "json", "a/b"]) == 1
    assert "module:Class" in capsys.readouterr().err
