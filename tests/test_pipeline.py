"""End-to-end run of all stages on a small synthetic data set, continued and copied runs."""

import os

import numpy as np
import pytest
import torch

from cocoa import coverage, history, io
from cocoa.config import load_config
from cocoa.run import run as main


@pytest.fixture(autouse=True)
def float32_default():
    # cocoa-run sets its own dtypes, the global default of conftest must not matter
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    yield
    torch.set_default_dtype(previous)


from conftest import run_args as args  # noqa: E402


def test_all_stages_and_outputs(data_file, tmp_path):
    run_dir = main(args(data_file, tmp_path, "predictor.members=3"))
    for stage in range(1, 6):
        assert io.stage_done(run_dir, stage)
    out1 = io.load_stage(run_dir, 1, "test")
    assert out1["mu"].shape[1] == 3 and out1["loading"].shape[1:] == (3, 3)
    assert "loading" not in io.load_stage(run_dir, 1, "train")
    prep = io.load_prep(run_dir)
    assert prep["train_stop"] == 2100 and prep["test_stop"] == 2700
    for stage in (1, 5):
        run = io.load_run(run_dir, stage)
        assert run["momenta"].shape == (600, 5, 4)
        assert run["mu"].shape[0] == run["y_true"].shape[0] == 600
        assert run["factor"].shape[-1] == 3
    # the conditioned prediction moves by the learned correlated part
    out3, out4 = io.load_stage(run_dir, 3, "test"), io.load_stage(run_dir, 4, "test")
    latent = np.load(os.path.join(run_dir, "stage4", "latent.npz"))
    # the surrogate evaluates only the mean of stage 1 and reproduces its saved output
    run1 = io.load_run(run_dir, 1)
    amp = io.load_surrogate(run_dir)(run1["momenta"])
    prep = io.load_prep(run_dir)
    np.testing.assert_allclose(
        np.log(amp), run1["mu"].mean(1) * prep["y_std"] + prep["y_mean"], rtol=1e-6
    )
    assert np.allclose(
        out4["mu"],
        out3["mu"] + out3["factor"].astype(np.float64) @ latent["zhat"],
        atol=1e-5,
    )


def test_heteroscedastic_surrogate_and_continued_run(data_file, tmp_path):
    run_dir = main(args(data_file, tmp_path, "predictor.rank=0", "stages=[1,2]"))
    out1 = io.load_stage(run_dir, 1, "train")
    assert "rho" not in out1 and out1["mu"].shape[1] == 1
    assert not io.stage_done(run_dir, 3)
    main(args(data_file, tmp_path, f"run_dir={run_dir}", "stages=[3,4,5]"))
    assert io.stage_done(run_dir, 5)
    # rerunning stages in place removes their old outputs and cached coverage
    stale = os.path.join(run_dir, "coverage_stage4.json")
    open(stale, "w").write("{}")
    main(
        args(
            data_file, tmp_path, f"run_dir={run_dir}", "stages=[2,3]", "heads.epochs=3"
        )
    )
    assert not os.path.exists(stale)
    assert io.stage_done(run_dir, 3) and not io.stage_done(run_dir, 4)
    assert len(open(os.path.join(run_dir, "stage2", "history.csv")).readlines()) == 4


def test_from_run_reuses_earlier_stages(data_file, tmp_path):
    first = main(args(data_file, tmp_path, "stages=[1,2,3]"))
    second = main(
        args(data_file, tmp_path, f"from_run={first}", "stages=[3,4,5]", "heads.rank=2")
    )
    assert second != first
    np.testing.assert_array_equal(
        io.load_stage(first, 2, "test")["logs2"],
        io.load_stage(second, 2, "test")["logs2"],
    )
    assert io.load_stage(second, 5, "test")["factor"].shape[1] == 2


def test_coverage_reads_runs(data_file, tmp_path):
    run_dir = main(args(data_file, tmp_path))
    rng = np.random.default_rng(0)
    res, _ = coverage.evaluate(coverage.load_run(run_dir, 5), 50, rng)
    assert 0.0 <= res["amplitude"]["coverage_total"]["0.683"] <= 1.0
    assert "full" in res["observables"]["relative"]


def test_history_plot(data_file, tmp_path, capsys):
    run_dir = main(args(data_file, tmp_path, "stages=[1,2,3]"))
    history.main([run_dir])
    assert os.path.exists(os.path.join(run_dir, "history.pdf"))
    out = capsys.readouterr().out
    assert "stage 1, surrogate: best validation loss" in out and "restart 1" in out


def test_paper_steps_in_the_log(data_file, tmp_path, capsys):
    main(
        args(
            data_file,
            tmp_path,
            "stages=[1,2,3,4,5,6]",
            "data.head_fraction=0.2",
            "kernel.steps=5",
            "kernel.anchors=200",
            "kernel.features=50",
        )
    )
    out = capsys.readouterr().out
    for stage, name, step in (
        (1, "surrogate", 1),
        (2, "width", 2),
        (3, "correlations", 3),
        (4, "conditioning", 3),
        (5, "width refit", 3),
        (6, "kernel", 4),
    ):
        assert f"==== stage {stage}: {name} (paper step {step})" in out
    assert "stages 1 to 4 fit on " in out and "stages 5 and 6 on the " in out


def test_paper_runcard():
    """configs/paper.yaml gives every entry, with the settings of the paper."""
    import yaml

    from cocoa.config import DEFAULTS

    path = os.path.join(os.path.dirname(__file__), "..", "configs", "paper.yaml")
    with open(path) as f:
        user = yaml.safe_load(f)
    for section, entries in DEFAULTS.items():
        if isinstance(entries, dict):
            assert set(user[section]) == set(entries), section
    cfg = load_config(path, ["predictor.rank=0", "seed=2"])
    p, h, k = cfg["predictor"], cfg["heads"], cfg["kernel"]
    assert cfg["stages"] == [1, 2, 3, 4, 5, 6] and cfg["data"]["head_fraction"] == 0.2
    assert (
        p["layers"],
        p["units"],
        p["epochs"],
        p["corr_warmup"],
        p["batch_size"],
    ) == (5, 128, 6250, 375, 1024)
    assert (h["layers"], h["units"], h["epochs"], h["rank"], h["corr_restarts"]) == (
        4,
        128,
        300,
        128,
        3,
    )
    assert p["lr"] == h["lr"] == 2.5e-4 and p["dtype"] == h["dtype"] == "float64"
    assert (
        k["anchors"],
        k["neighbours"],
        k["clip"],
        k["steps"],
        k["lr"],
        k["features"],
    ) == (100000, 16, 4.0, 500, 0.05, 2000)
    assert p["rank"] == 0 and cfg["seed"] == 2


def test_stage_lists():
    assert load_config(None, ["stages=2,3,4,5"])["stages"] == [2, 3, 4, 5]
    assert load_config(None, ["stages=[5, 2]"])["stages"] == [2, 5]
    assert load_config(None, ["stages=1"])["stages"] == [1]


def test_unknown_runcard_entries_fail():
    with pytest.raises(KeyError):
        load_config(None, ["predictor.rnak=3"])
    with pytest.raises(KeyError):
        load_config(None, ["heads.foo=1"])


def test_correlation_warmup(data_file, tmp_path):
    run_dir = main(
        args(
            data_file,
            tmp_path,
            "stages=1",
            "predictor.corr_warmup=1",
            "predictor.epochs=4",
        )
    )
    assert io.stage_done(run_dir, 1)
    assert len(open(os.path.join(run_dir, "stage1", "history.csv")).readlines()) == 5
