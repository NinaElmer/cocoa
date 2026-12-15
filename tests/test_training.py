"""Gradient clipping, the guard against non-finite batches and the roll-back after a blow-up."""

import csv

import pytest
import torch

from cocoa.likelihood import LOGS2_MAX, LOGS2_MIN, bound_logs2
from cocoa.nets import EnsembleMLP
from cocoa.training import fit


def data(n=512, bad=()):
    x = torch.randn(n, 3)
    y = x.sum(1)
    flag = torch.zeros(n)
    flag[list(bad)] = 1.0
    return dict(x=x, y=y, flag=flag)


def loss_fn(net, b):
    err = (net(b["x"])[0, :, 0] - b["y"]).pow(2)
    # a flagged point makes the loss of its batch NaN, or its gradient huge in training
    poison = b["flag"].sum()
    return err.mean() + torch.where(
        poison > 0, torch.tensor(float("nan")), torch.tensor(0.0)
    )


def test_non_finite_batches_are_skipped(tmp_path):
    torch.manual_seed(0)
    net = EnsembleMLP(3, 1, 2, 16, 1)
    hist = tmp_path / "h.csv"
    fit(
        net,
        loss_fn,
        data(bad=[5]),
        data(),
        epochs=3,
        batch_size=64,
        lr=1e-2,
        history_file=hist,
    )
    rows = list(csv.DictReader(open(hist)))
    assert all(int(r["skipped"]) == 1 for r in rows)
    assert all(torch.isfinite(p).all() for p in net.parameters())


def test_too_many_non_finite_batches_roll_back_then_stop(tmp_path):
    torch.manual_seed(0)
    net = EnsembleMLP(3, 1, 2, 16, 1)
    # every epoch has more than max_skips poisoned batches, so each one is rolled back
    with pytest.raises(FloatingPointError, match="after 2 roll-backs"):
        fit(
            net,
            loss_fn,
            data(bad=range(0, 512, 16)),
            data(),
            epochs=3,
            batch_size=16,
            lr=1e-2,
            max_skips=10,
            max_rollbacks=2,
        )
    assert all(torch.isfinite(p).all() for p in net.parameters())


def test_blowup_is_rolled_back(tmp_path):
    mse = lambda n, b: (n(b["x"])[0, :, 0] - b["y"]).pow(2).mean()
    runs = {}
    for name in ("clean", "kicked"):
        torch.manual_seed(0)
        train, valid = data(), data()
        net = EnsembleMLP(3, 1, 2, 16, 1)

        def kick(epoch):
            # a sudden jump of the output, as from one huge step
            if name == "kicked" and epoch == 3:
                with torch.no_grad():
                    net.last.bias += 1.0e3

        hist = tmp_path / f"{name}.csv"
        fit(
            net,
            mse,
            train,
            valid,
            epochs=8,
            batch_size=64,
            lr=1e-2,
            history_file=hist,
            on_epoch=kick,
        )
        runs[name] = list(csv.DictReader(open(hist)))
    clean, kicked = runs["clean"], runs["kicked"]
    assert [int(r["rollback"]) for r in kicked] == [0, 0, 0, 1, 0, 0, 0, 0]
    # back to the state after epoch 2, and the rest of the schedule at half the learning rate
    assert float(kicked[4]["valid_loss"]) < float(kicked[2]["valid_loss"]) + 1.0
    for e in range(4, 8):
        assert float(kicked[e]["lr"]) == pytest.approx(0.5 * float(clean[e]["lr"]))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_soft_floor_of_logs2(dtype):
    floor = LOGS2_MIN[dtype]
    raw = torch.tensor(
        [floor - 5.0, floor, -10.0, 0.0, LOGS2_MAX + 5.0],
        dtype=dtype,
        requires_grad=True,
    )
    logs2 = bound_logs2(raw)
    assert (logs2 >= floor).all() and (logs2 <= LOGS2_MAX).all()
    assert logs2[2:4].tolist() == pytest.approx(raw[2:4].tolist(), abs=1e-6)
    logs2.sum().backward()
    # below the floor the gradient is small but not zero, so the width can recover
    assert 0.0 < raw.grad[0] < 0.01 and raw.grad[1] == pytest.approx(0.5)


def test_clipping_counts_clipped_steps(tmp_path):
    torch.manual_seed(0)
    train = data()
    train["y"][7] = 1.0e4  # one point with a huge gradient
    hist = tmp_path / "h.csv"
    net = EnsembleMLP(3, 1, 2, 16, 1)
    fit(
        net,
        lambda n, b: (n(b["x"])[0, :, 0] - b["y"]).pow(2).mean(),
        train,
        data(),
        epochs=4,
        batch_size=64,
        lr=1e-3,
        history_file=hist,
        clip=50.0,
    )
    clipped = [int(r["clipped"]) for r in csv.DictReader(open(hist))]
    # only the batch with the outlier exceeds the norm, at most once per epoch
    assert 1 <= sum(clipped) <= 4


def test_peak_of_the_learning_rate(tmp_path):
    mse = lambda n, b: (n(b["x"])[0, :, 0] - b["y"]).pow(2).mean()
    peak = {}
    for pct in (0.1, 0.5):
        torch.manual_seed(0)
        hist = tmp_path / f"{pct}.csv"
        fit(
            EnsembleMLP(3, 1, 2, 16, 1),
            mse,
            data(),
            data(),
            epochs=10,
            batch_size=64,
            lr=1e-3,
            history_file=hist,
            pct_start=pct,
        )
        lrs = [float(r["lr"]) for r in csv.DictReader(open(hist))]
        peak[pct] = lrs.index(max(lrs))
    # 8 steps per epoch, the peak at 10% or 50% of the 80 steps ends epoch 0 or epoch 4
    assert peak == {0.1: 0, 0.5: 4}
