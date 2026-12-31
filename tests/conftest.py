import builtins

import pytest
import torch

torch.set_num_threads(1)


@pytest.fixture(autouse=True)
def deterministic():
    torch.manual_seed(17)


@pytest.fixture
def imports(monkeypatch):
    """Record package imports even when the interpreter already cached a module."""
    seen = set()
    original = builtins.__import__

    def track(name, globals=None, locals=None, fromlist=(), level=0):
        if globals and globals.get("__package__") == "weight_features":
            if level == 1:
                seen.update([name] if name else fromlist)
            if name.startswith("weight_features."):
                seen.add(name.split(".")[1])
        return original(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", track)
    return seen
