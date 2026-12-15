"""
Data loading, splitting and preprocessing.

The data file is a numpy array with one row per phase-space point: the four-momenta
(E, px, py, pz) of the five particles g g -> y y g, followed by the amplitude.
The rows are taken in file order, the first fraction is the training split, then
the test split, then the validation split. With head_fraction > 0 the last part of the
training rows is held out: stages 1-4, which shape the prediction, train on the "fit"
rows, and stages 5 and 6, which set the quoted uncertainty, on the held-out rows, the
training split, whose residuals the prediction has not seen. Without it, "fit" and
"train" are the same rows.

Inputs are the 20 momentum components and the logarithms of the 10 invariants
p_i . p_j. Inputs and the log-amplitude are standardised with the mean and standard
deviation of the training split only. The target is

    y = (log A - y_mean) / y_std .
"""

import itertools
import os

import numpy as np

N_PARTICLES = 5
SPLITS = ("train", "valid", "test")


def log_invariants(momenta: np.ndarray) -> np.ndarray:
    """log(p_i . p_j) for all pairs i < j, momenta [N, n, 4] with (E, px, py, pz)."""
    pairs = np.array(list(itertools.combinations(range(momenta.shape[1]), 2)))
    p1, p2 = momenta[:, pairs[:, 0]], momenta[:, pairs[:, 1]]
    dot = p1[..., 0] * p2[..., 0] - (p1[..., 1:] * p2[..., 1:]).sum(-1)
    return np.log(dot)


def features(momenta: np.ndarray) -> np.ndarray:
    """Network inputs before standardisation: momentum components and log invariants."""
    return np.concatenate(
        [momenta.reshape(len(momenta), -1), log_invariants(momenta)], axis=1
    )


def split_slices(n_events: int, fractions, head_fraction: float = 0.0) -> dict:
    n_train = int(fractions[0] * n_events)
    n_test = int(fractions[1] * n_events)
    n_head = int(head_fraction * n_train)
    return {
        "fit": slice(0, n_train - n_head),
        "train": slice(n_train - n_head if n_head else 0, n_train),
        "test": slice(n_train, n_train + n_test),
        "valid": slice(n_train + n_test, n_events),
    }


def read_rows(data_file: str, n_events=None):
    data = np.load(data_file, mmap_mode="r")
    n = len(data) if n_events is None else min(int(n_events), len(data))
    rows = np.asarray(data[:n], dtype=np.float64)
    return rows[:, :-1].reshape(n, N_PARTICLES, 4), rows[:, -1]


def fit_preprocessing(x_train: np.ndarray, log_amp_train: np.ndarray) -> dict:
    x_std = x_train.std(axis=0)
    # constant inputs, like the transverse momenta of the incoming gluons, stay zero
    x_std = np.where(x_std > 0, x_std, 1.0)
    return dict(
        x_mean=x_train.mean(axis=0),
        x_std=x_std,
        y_mean=float(log_amp_train.mean()),
        y_std=float(log_amp_train.std()),
    )


def load_data(
    data_file: str,
    n_events=None,
    split_fractions=(0.7, 0.2, 0.1),
    prep=None,
    head_fraction: float = 0.0,
):
    """
    Returns the splits as dicts with x (standardised inputs), y (standardised
    log-amplitude) and the preprocessing. If `prep` is given, its statistics are used
    instead of new ones, so a continued run sees exactly the same inputs. The
    preprocessing always uses all training rows, held out or not.
    """
    if not os.path.exists(data_file):
        raise FileNotFoundError(f"data file {data_file} not found")
    momenta, amp = read_rows(data_file, n_events)
    slices = split_slices(len(amp), split_fractions, head_fraction)
    x_all = features(momenta)
    log_amp = np.log(amp)
    if prep is None:
        tr = slice(0, slices["train"].stop)
        prep = fit_preprocessing(x_all[tr], log_amp[tr])
    prep = dict(prep)
    prep.update(
        data_file=os.path.abspath(data_file),
        n_events=len(amp),
        split_fractions=np.asarray(split_fractions, dtype=np.float64),
        head_fraction=float(head_fraction),
        **{f"{s}_start": slices[s].start for s in (*SPLITS, "fit")},
        **{f"{s}_stop": slices[s].stop for s in (*SPLITS, "fit")},
    )
    splits = {}
    for name in SPLITS:
        sl = slices[name]
        splits[name] = dict(
            x=(x_all[sl] - prep["x_mean"]) / prep["x_std"],
            y=(log_amp[sl] - prep["y_mean"]) / prep["y_std"],
        )
    sl = slices["fit"]
    splits["fit"] = (
        splits["train"]
        if sl == slices["train"]
        else dict(
            x=(x_all[sl] - prep["x_mean"]) / prep["x_std"],
            y=(log_amp[sl] - prep["y_mean"]) / prep["y_std"],
        )
    )
    return splits, prep


def momenta_of_split(prep: dict, split: str, data_file=None) -> np.ndarray:
    """Four-momenta [N, 5, 4] of one split, read from the data file of the run."""
    path = data_file or str(prep["data_file"])
    data = np.load(path, mmap_mode="r")
    start, stop = int(prep[f"{split}_start"]), int(prep[f"{split}_stop"])
    return np.asarray(data[start:stop, :-1], dtype=np.float64).reshape(
        -1, N_PARTICLES, 4
    )
