import pytest
import torch

torch.set_num_threads(1)


@pytest.fixture(autouse=True)
def deterministic():
    torch.manual_seed(17)
