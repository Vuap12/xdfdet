import sys
import types
from argparse import Namespace

from xdfdet import cli


def test_train_creates_output_directory_before_training(tmp_path, monkeypatch):
    seen = {}

    def fake_train(config, train_pairs, val_pairs, out):
        seen["out"] = out
        seen["parent_exists"] = (tmp_path / "nested").is_dir()

    fake_module = types.ModuleType("xdfdet.train")
    fake_module.train = fake_train
    monkeypatch.setitem(sys.modules, "xdfdet.train", fake_module)
    monkeypatch.setattr(cli, "_splits", lambda args: ([], [], []))

    out = tmp_path / "nested" / "model.keras"
    cli.cmd_train(Namespace(config="aug-cutout-black", out=str(out)))

    assert seen == {"out": str(out), "parent_exists": True}
