"""
Runcard handling. A runcard is a yaml file with the sections below; every entry
that is not given takes its default. Unknown entries are an error, so typos do
not go unnoticed. Entries can be overridden on the command line with
-o section.key=value, values are parsed as yaml.

The section predictor configures the surrogate of stage 1 (step 1 of the paper), the
section heads the uncertainty networks of stages 2, 3 and 5 (steps 2 and 3), and the
section kernel stage 6 (step 4). The defaults are general starting values, the settings
of the paper are in configs/paper.yaml.
"""

import copy

import yaml

DEFAULTS = {
    # run
    "run_name": "cocoa",
    "results_dir": "results",
    "run_dir": None,       # existing run directory to continue, with stages that are not done yet
    "from_run": None,      # copy the stages before the first requested one from this run into a new run
    "stages": [1, 2, 3, 4, 5],
    "device": "auto",      # auto, cpu, cuda, cuda:1, ...
    "seed": 1,
    "allow_tf32": False,   # TF32 matmuls on Ampere GPUs lose precision below 1e-3, keep off
    "data": {
        "file": "data/gg2aag.npy",
        "n_events": None,                    # only the first n_events rows of the file
        "split_fractions": [0.7, 0.2, 0.1],  # train, test, validation, in file order
        "head_fraction": 0.0,                # training rows held out from stages 1-4, for stages 5-6
    },
    # stage 1: the surrogate, a single MLP (members: 1) or an ensemble of independent MLPs
    "predictor": {
        "members": 1,
        "layers": 4,
        "units": 128,
        "activation": "gelu",
        "rank": 64,                 # rank R of the correlated loss, 0 is the heteroscedastic loss
        "rho_max": 0.95,
        "rho_init": 0.1,
        "corr_warmup": 0,           # epochs with rho = 0 before rho is ramped up over as many epochs
        "epochs": 300,
        "batch_size": 1024,
        "lr": 1.0e-3,               # maximum of the one-cycle schedule
        "pct_start": 0.3,           # position of that maximum, as a fraction of all steps
        "weight_decay": 0.0,
        "eps": 1.0e-6,
        "clip": 1.0,                # maximum gradient norm per step, null: no clipping
        "val_interval": 1,
        "dtype": "float32",
        "save_loadings": ["test"],  # splits for which the member loadings u_ia are saved (large)
    },
    # stages 2, 3, 5: width, correlation and refit networks on the trained surrogate, stage 4 has
    # no parameters
    "heads": {
        "layers": 3,
        "units": 128,
        "activation": "gelu",
        "rank": 64,                 # rank of the correlation network of stage 3
        "rho_max": 0.95,
        "rho_init": 0.1,
        "corr_restarts": 3,         # restarts of stage 3, the best validation loss is kept
        "epochs": 100,
        "batch_size": 1024,
        "lr": 1.0e-3,
        "pct_start": 0.3,
        "weight_decay": 0.0,
        "eps": 1.0e-8,
        "clip": 1.0,
        "val_interval": 1,
        "dtype": "float64",
        "max_corr_fraction": 0.9,   # stage 5 keeps sum_a F_a^2 below this fraction of sigma^2
    },
    # stage 6: kernel of the local correlations of the independent part, see cocoa.kernel
    "kernel": {
        "base_stage": None,         # stage the kernel is fitted on, null: the last finished of 1-5
        "metric": "diagonal",       # diagonal: one length per coordinate, full: lower triangular metric
        "neighbours": 16,           # nearest training neighbours per anchor point, in physical coordinates
        "anchors": 100000,          # random training points whose neighbours form the pairs, null: all
        "steps": 500,               # Adam updates of the lengths in the pair likelihood
        "lr": 0.05,
        "clip": 4.0,                # normalised residuals are clipped at this value in the pair likelihood
        "features": 2000,           # random Fourier features of the replicas
    },
    "log_every": 10,
}


def _merge(base: dict, new: dict, path: str = "") -> dict:
    out = copy.deepcopy(base)
    for key, value in (new or {}).items():
        if key not in base:
            raise KeyError(f"unknown runcard entry '{path}{key}'")
        if isinstance(base[key], dict):
            if not isinstance(value, dict):
                raise TypeError(f"runcard entry '{path}{key}' must be a section")
            out[key] = _merge(base[key], value, f"{path}{key}.")
        else:
            out[key] = value
    return out


def apply_overrides(cfg: dict, overrides) -> dict:
    """Apply KEY=VALUE overrides, KEY may be dotted (heads.rank=8)."""
    cfg = copy.deepcopy(cfg)
    for item in overrides or []:
        key, sep, value = item.partition("=")
        if not sep or not key.strip():
            raise ValueError(f"override '{item}' must have the form KEY=VALUE")
        *parents, leaf = key.strip().split(".")
        node = cfg
        for p in parents:
            if p not in node or not isinstance(node[p], dict):
                raise KeyError(f"unknown runcard section '{p}' in override '{item}'")
            node = node[p]
        if leaf not in node:
            raise KeyError(f"unknown runcard entry '{key}' in override '{item}'")
        node[leaf] = yaml.safe_load(value)
    return cfg


def load_config(path=None, overrides=None) -> dict:
    user = {}
    if path is not None:
        with open(path) as f:
            user = yaml.safe_load(f) or {}
    cfg = apply_overrides(_merge(DEFAULTS, user), overrides)
    stages = cfg["stages"]
    if isinstance(stages, (int, str)):
        # -o stages=2,3,4,5 or -o stages=1, without brackets that the shell would expand
        stages = [s for s in str(stages).replace(" ", "").split(",") if s]
    cfg["stages"] = sorted({int(s) for s in stages})
    if not set(cfg["stages"]) <= {1, 2, 3, 4, 5, 6}:
        raise ValueError("stages must be a subset of [1, 2, 3, 4, 5, 6]")
    if not 0.0 <= float(cfg["data"]["head_fraction"]) < 1.0:
        raise ValueError("data.head_fraction must be in [0, 1)")
    return cfg


def dump(cfg: dict, path: str):
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, default_flow_style=None)
