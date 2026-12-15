"""Mini-batch training with AdamW, a one-cycle schedule and the best validation epoch."""

import copy
import csv
import time

import numpy as np
import torch


def batches(n: int, batch_size: int, device, shuffle: bool):
    idx = (
        torch.randperm(n, device=device) if shuffle else torch.arange(n, device=device)
    )
    for start in range(0, n, batch_size):
        yield idx[start : start + batch_size]


@torch.no_grad()
def evaluate(net, loss_fn, data: dict, batch_size: int) -> float:
    """Mean batch loss over a split, in file order."""
    net.eval()
    n = len(data["y"])
    total, weight = 0.0, 0
    for idx in batches(n, batch_size, data["y"].device, shuffle=False):
        total += loss_fn(net, {k: v[idx] for k, v in data.items()}).item() * len(idx)
        weight += len(idx)
    return total / weight


def snapshot(net, opt):
    return copy.deepcopy(net.state_dict()), copy.deepcopy(opt.state_dict())


def roll_back(net, opt, good, factor: float):
    """
    Weights and Adam moments from the snapshot `good`, the learning rate of the current step
    and of the rest of the one-cycle schedule scaled by `factor`.
    """
    net_state, opt_state = good
    opt_state = copy.deepcopy(
        opt_state
    )  # the snapshot stays intact for a later roll-back
    opt_state["param_groups"] = opt.state_dict()["param_groups"]
    net.load_state_dict(net_state)
    opt.load_state_dict(opt_state)
    for group in opt.param_groups:
        for key in ("lr", "initial_lr", "max_lr", "min_lr"):
            if key in group:
                group[key] *= factor


def fit(
    net,
    loss_fn,
    train: dict,
    valid: dict,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float = 0.0,
    eps: float = 1e-8,
    val_interval: int = 1,
    label: str = "",
    log_every: int = 10,
    history_file=None,
    on_epoch=None,
    clip=None,
    max_skips: int = 10,
    blowup: float = 10.0,
    max_rollbacks: int = 5,
    pct_start: float = 0.3,
):
    """
    Minimise loss_fn(net, batch) over shuffled mini-batches of the training split.
    The validation split is only used to select the epoch with the lowest loss, whose
    weights are loaded at the end. Returns the best validation loss.
    on_epoch(epoch) is called at the start of every epoch.
    pct_start is the position of the peak of the one-cycle learning rate, as a fraction of
    all steps.

    clip: None, or the maximum norm of the gradient of a step. A batch with a non-finite
    loss or gradient contributes a zero gradient. All of this stays on the device, with one
    synchronisation per epoch.

    An epoch blows up if more than max_skips of its batches are non-finite, or if its
    validation loss is non-finite or exceeds the best one by more than `blowup`. Such an epoch
    is undone: weights and Adam moments go back to the end of the last good epoch, and the
    learning rate is halved for the rest of the schedule. The training stops after
    max_rollbacks of these.
    """
    opt = torch.optim.AdamW(net.parameters(), lr=lr, eps=eps, weight_decay=weight_decay)
    params = [p for p in net.parameters() if p.requires_grad]
    n = len(train["y"])
    device = train["y"].device
    steps_per_epoch = (n + batch_size - 1) // batch_size
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=epochs * steps_per_epoch, pct_start=pct_start
    )
    best, best_state, history = np.inf, copy.deepcopy(net.state_dict()), []
    good, good_epoch, rollbacks = snapshot(net, opt), -1, 0
    for epoch in range(epochs):
        if on_epoch is not None:
            on_epoch(epoch)
        t0 = time.time()
        net.train()
        total = torch.zeros((), dtype=torch.float64, device=device)
        used = torch.zeros((), dtype=torch.float64, device=device)
        bad = torch.zeros((), dtype=torch.int64, device=device)
        clipped = torch.zeros((), dtype=torch.int64, device=device)
        for idx in batches(n, batch_size, device, shuffle=True):
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(net, {k: v[idx] for k, v in train.items()})
            loss.backward()
            norm = torch.linalg.vector_norm(
                torch.stack([torch.linalg.vector_norm(p.grad) for p in params])
            )
            ok = torch.isfinite(loss) & torch.isfinite(norm)
            scale = torch.ones((), dtype=norm.dtype, device=device)
            if clip is not None:
                scale = torch.clamp(clip / (norm + 1e-30), max=1.0)
                clipped += (ok & (scale < 1.0)).long()
            scale = torch.where(ok, scale, torch.zeros_like(scale))
            for p in params:
                # where, not a product, so that NaN gradients become zero
                p.grad = torch.where(
                    ok, p.grad * scale.to(p.grad.dtype), torch.zeros_like(p.grad)
                )
            opt.step()
            sched.step()
            bad += (~ok).long()
            total += torch.where(
                ok, loss.detach().double() * len(idx), torch.zeros_like(total)
            )
            used += ok.double() * len(idx)

        n_bad, n_clipped = int(bad), int(clipped)
        if n_bad:
            print(
                f"WARNING: {label} epoch {epoch}: {n_bad} batch(es) with a non-finite loss or gradient "
                f"were skipped",
                flush=True,
            )
        reason = None
        if n_bad > max_skips or float(used) == 0:
            reason = f"{n_bad} non-finite batches"
        train_loss = float(total / used) if float(used) > 0 else np.nan
        row = dict(
            epoch=epoch,
            train_loss=train_loss,
            valid_loss=np.nan,
            lr=sched.get_last_lr()[0],
            clipped=n_clipped,
            skipped=n_bad,
            rollback=0,
        )
        validate = (epoch + 1) % val_interval == 0 or epoch == epochs - 1
        if validate and reason is None:
            val = evaluate(net, loss_fn, valid, batch_size)
            row["valid_loss"] = val
            if not np.isfinite(val) or val > best + blowup:
                reason = f"validation loss {val:+.4g} against best {best:+.4g}"
        if reason is not None:
            rollbacks += 1
            if rollbacks > max_rollbacks:
                raise FloatingPointError(
                    f"{label}: epoch {epoch} blew up ({reason}) after "
                    f"{max_rollbacks} roll-backs"
                )
            roll_back(net, opt, good, 0.5)
            row["rollback"] = 1
            print(
                f"WARNING: {label} epoch {epoch} blew up ({reason}), back to the end of epoch "
                f"{good_epoch} with the learning rate scaled by {0.5 ** rollbacks:g}",
                flush=True,
            )
        elif validate:
            if val < best:
                best = val
                best_state = copy.deepcopy(net.state_dict())
            good, good_epoch = snapshot(net, opt), epoch
        row["seconds"] = time.time() - t0
        history.append(row)
        if epoch % log_every == 0 or epoch == epochs - 1:
            print(
                f"{label} epoch {epoch:4d}  train {train_loss:+.5f}  valid {row['valid_loss']:+.5f}  "
                f"best {best:+.5f}  {row['seconds']:.1f}s",
                flush=True,
            )
    net.load_state_dict(best_state)
    net.eval()
    if history_file is not None:
        with open(history_file, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)
    return best
