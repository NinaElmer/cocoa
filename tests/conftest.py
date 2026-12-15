import numpy as np
import pytest
import torch


@pytest.fixture(autouse=True)
def float64_and_seed():
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    yield
    torch.set_default_dtype(previous)


@pytest.fixture(scope="module")
def data_file(tmp_path_factory):
    rng = np.random.default_rng(0)
    n = 3000
    momenta = rng.normal(0.0, 50.0, size=(n, 5, 4))
    momenta[..., 0] = np.linalg.norm(momenta[..., 1:], axis=-1) + 1.0
    amp = np.exp(-0.01 * momenta[:, 2, 0] + 0.1 * rng.normal(size=n)) * 1e-6
    path = tmp_path_factory.mktemp("data") / "toy.npy"
    np.save(path, np.concatenate([momenta.reshape(n, -1), amp[:, None]], axis=1))
    return str(path)


def run_args(data_file, results, *extra):
    """Command-line overrides for a fast cocoa-run on the toy data."""
    base = [
        f"data.file={data_file}",
        f"results_dir={results}",
        "device=cpu",
        "predictor.epochs=2",
        "heads.epochs=2",
        "predictor.rank=3",
        "heads.rank=3",
        "heads.corr_restarts=2",
        "predictor.layers=2",
        "predictor.units=16",
        "heads.layers=2",
        "heads.units=16",
        "predictor.batch_size=256",
        "heads.batch_size=256",
    ]
    out = []
    for item in base + list(extra):
        out += ["-o", item]
    return out
