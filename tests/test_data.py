"""Splits with training rows held out from the surrogate."""

import os

import numpy as np
import pytest
import torch

from cocoa import io
from cocoa.data import load_data, momenta_of_split, split_slices
from cocoa.likelihood import condition_latent
from cocoa.run import run as main
from conftest import run_args as args


@pytest.fixture(autouse=True)
def float32_default():
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    yield
    torch.set_default_dtype(previous)


def test_split_slices_with_held_out_rows():
    plain = split_slices(1000, (0.7, 0.2, 0.1))
    assert plain["fit"] == plain["train"] == slice(0, 700)
    held = split_slices(1000, (0.7, 0.2, 0.1), head_fraction=0.2)
    assert held["fit"] == slice(0, 560) and held["train"] == slice(560, 700)
    assert held["test"] == plain["test"] and held["valid"] == plain["valid"]


def test_load_data_keeps_preprocessing_and_shares_rows(data_file):
    plain, prep_plain = load_data(data_file)
    held, prep_held = load_data(data_file, head_fraction=0.2)
    assert plain["fit"] is plain["train"]
    # the preprocessing uses all training rows in both cases
    np.testing.assert_allclose(prep_held["x_mean"], prep_plain["x_mean"])
    assert prep_held["y_std"] == prep_plain["y_std"]
    assert len(held["fit"]["y"]) + len(held["train"]["y"]) == len(plain["train"]["y"])
    np.testing.assert_allclose(
        held["train"]["y"], plain["train"]["y"][len(held["fit"]["y"]) :]
    )
    assert prep_held["train_start"] == prep_held["fit_stop"]


def test_run_with_held_out_rows(data_file, tmp_path):
    run_dir = main(
        args(
            data_file,
            tmp_path,
            "data.head_fraction=0.2",
            "stages=[1,2,3,4,5,6]",
            "kernel.steps=5",
            "kernel.anchors=200",
            "kernel.features=50",
        )
    )
    prep = io.load_prep(run_dir)
    n_train = int(prep["train_stop"] - prep["train_start"])
    n_fit = int(prep["fit_stop"] - prep["fit_start"])
    assert n_train == 420 and n_fit == 1680
    # every stage is saved on the held-out training rows, stages 1-3 also on the fit rows
    for stage in range(1, 7):
        assert io.load_stage(run_dir, stage, "train")["mu"].shape[0] == n_train
        fit_file = os.path.join(io.stage_dir(run_dir, stage), "fit.npz")
        assert os.path.exists(fit_file) == (stage <= 3)
    assert io.load_stage(run_dir, 3, "fit")["factor"].shape[0] == n_fit
    assert io.load_targets(run_dir, "train").shape == (n_train,)
    # the conditioning of stage 4 uses the fit rows
    splits, _ = load_data(data_file, head_fraction=0.2)
    s3 = io.load_stage(run_dir, 3, "fit")
    fac = torch.as_tensor(s3["factor"], dtype=torch.float64)
    d = torch.exp(torch.as_tensor(s3["logs2"], dtype=torch.float64)) - fac.pow(2).sum(
        -1
    )
    residual = torch.as_tensor(splits["fit"]["y"] - s3["mu"], dtype=torch.float64)
    zhat, _ = condition_latent(fac, d, residual)
    with np.load(os.path.join(io.stage_dir(run_dir, 4), "latent.npz")) as f:
        np.testing.assert_allclose(f["zhat"], zhat.numpy(), rtol=1e-6, atol=1e-9)
    # the kernel coordinates of the training split are those of the held-out rows
    assert momenta_of_split(prep, "train").shape[0] == n_train


def test_held_out_rows_on_a_surrogate_without_fit_outputs(data_file, tmp_path):
    first = main(args(data_file, tmp_path, "data.head_fraction=0.2", "stages=[1]"))
    fit_file = os.path.join(io.stage_dir(first, 1), "fit.npz")
    saved = io.load_stage(first, 1, "fit")
    os.remove(
        fit_file
    )  # like a stage 1 of the first held-out runs, which did not save the fit rows
    second = main(args(data_file, tmp_path, f"from_run={first}", "stages=[2,3,4,5]"))
    again = io.load_stage(second, 1, "fit")
    np.testing.assert_allclose(again["mu"], saved["mu"], rtol=1e-5, atol=1e-6)
    assert io.stage_done(second, 5)
