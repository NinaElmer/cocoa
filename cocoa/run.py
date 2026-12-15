"""
Run the stages of CoCoA from a runcard.

    cocoa-run configs/mlp.yaml                       all stages in a new run directory
    cocoa-run configs/paper.yaml                     the settings of the runs in the paper
    cocoa-run configs/mlp.yaml -o stages=1           only the surrogate
    cocoa-run configs/mlp.yaml -o run_dir=results/<run> -o stages=2,3,4,5
                                                     continue an existing run
    cocoa-run configs/mlp.yaml -o from_run=results/<run> -o stages=3,4,5 -o heads.rank=8
                                                     new run that reuses stages 1 and 2 of another
    cocoa-run configs/mlp.yaml -o run_dir=results/<run> -o stages=6
                                                     short-range kernel on the last finished stage

The data and predictor sections (the surrogate of stage 1) of a continued run are taken from
the run itself, so later stages always see the same data, splits and preprocessing as stage 1.

The paper groups the six stages into four steps: stage 1 is step 1 (surrogate), stage 2 is
step 2 (width), stages 3 to 5 are step 3 (conditioning) and stage 6 is step 4 (local correlations).
"""

import argparse
import glob
import os
import shutil
import time

import numpy as np
import torch
import yaml

from cocoa import io
from cocoa.config import dump, load_config
from cocoa.data import load_data
from cocoa.stages import STAGES, Context, summary


def resolve_device(name: str) -> str:
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if name.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"device {name} requested but CUDA is not available")
    return name


def prepare_run_dir(cfg: dict) -> str:
    first = cfg["stages"][0]
    if cfg["run_dir"] and cfg["from_run"]:
        raise ValueError(
            "give either run_dir or from_run, not both (set the other to null)"
        )
    if cfg["run_dir"]:
        run_dir = cfg["run_dir"]
        if not os.path.isdir(run_dir):
            raise FileNotFoundError(f"run_dir {run_dir} does not exist")
        return run_dir
    stamp = time.strftime("%Y%m%d_%H%M%S")
    base = os.path.join(cfg["results_dir"], f"{stamp}_{cfg['run_name']}")
    run_dir, k = base, 1
    while os.path.exists(run_dir):
        k += 1
        run_dir = f"{base}_{k}"
    os.makedirs(run_dir)
    if cfg["from_run"]:
        src = cfg["from_run"]
        for name in ("preprocessing.npz", "targets.npz", "params.yaml"):
            shutil.copy(os.path.join(src, name), os.path.join(run_dir, name))
        for stage in range(1, first):
            shutil.copytree(io.stage_dir(src, stage), io.stage_dir(run_dir, stage))
        with open(os.path.join(run_dir, "from_run.txt"), "w") as f:
            f.write(os.path.abspath(src) + "\n")
    return run_dir


def clear_stages(run_dir: str, first: int):
    """
    Remove the outputs of stage `first` and all later stages of a continued run, with
    their coverage files and plots, since they would no longer match the new stages.
    """
    for stage in range(first, 7):
        removed = []
        d = io.stage_dir(run_dir, stage)
        if os.path.isdir(d):
            shutil.rmtree(d)
            removed.append(os.path.basename(d))
        for path in glob.glob(os.path.join(run_dir, f"*_stage{stage}.*")) + glob.glob(
            os.path.join(run_dir, f"*_stage{stage}_*")
        ):
            os.remove(path)
            removed.append(os.path.basename(path))
        if removed:
            print(f"INFO: removed old outputs of stage {stage}: {', '.join(removed)}")


def run(argv=None) -> str:
    """Run the requested stages and return the run directory."""
    parser = argparse.ArgumentParser(
        description="Run the stages of CoCoA from a runcard"
    )
    parser.add_argument("runcard", nargs="?", help="yaml runcard, see configs/")
    parser.add_argument(
        "-o",
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a runcard entry, e.g. -o predictor.rank=8 -o stages=1,2",
    )
    args = parser.parse_args(argv)
    # tiny optimizer states become subnormal late in training and slow down CPUs
    torch.set_flush_denormal(True)

    cfg = load_config(args.runcard, args.override)
    device = resolve_device(cfg["device"])
    torch.backends.cuda.matmul.allow_tf32 = bool(cfg["allow_tf32"])
    torch.backends.cudnn.allow_tf32 = bool(cfg["allow_tf32"])
    run_dir = prepare_run_dir(cfg)

    params_file = os.path.join(run_dir, "params.yaml")
    if os.path.exists(params_file):
        # continued run: data and surrogate (the predictor section) as in stage 1
        with open(params_file) as f:
            saved = yaml.safe_load(f)
        for section in ("data", "predictor"):
            if saved[section] != cfg[section]:
                print(f"INFO: using the {section} section of {params_file}")
            cfg[section] = saved[section]
        prep = io.load_prep(run_dir)
    else:
        prep = None
    data_cfg = cfg["data"]
    splits, prep = load_data(
        data_cfg["file"],
        data_cfg["n_events"],
        data_cfg["split_fractions"],
        prep,
        data_cfg.get("head_fraction", 0.0),
    )
    if not os.path.exists(params_file):
        io.save_prep(run_dir, prep)
        np.savez(
            os.path.join(run_dir, "targets.npz"),
            **{s: splits[s]["y"] for s in ("train", "valid", "test")},
        )
        dump(cfg, params_file)

    print(f"INFO: run directory {run_dir}")
    print(
        f"INFO: device {device}, stages {cfg['stages']}, "
        + ", ".join(f"{s} {len(splits[s]['y'])}" for s in ("train", "valid", "test")),
        flush=True,
    )
    if splits["fit"] is not splits["train"]:
        print(
            f"INFO: stages 1 to 4 fit on {len(splits['fit']['y'])} training points, stages 5 and 6 on the "
            f"{len(splits['train']['y'])} held-out training points",
            flush=True,
        )
    ctx = Context(cfg, run_dir, device, splits)
    clear_stages(run_dir, cfg["stages"][0])
    for stage in cfg["stages"]:
        torch.manual_seed(int(cfg["seed"]) + stage)
        np.random.seed(int(cfg["seed"]) + stage)
        t0 = time.time()
        print(
            f"\n==== stage {stage}: {io.STAGE_NAMES[stage]} (paper step {io.PAPER_STEPS[stage]})",
            flush=True,
        )
        STAGES[stage](ctx)
        dump(cfg, os.path.join(io.stage_dir(run_dir, stage), "config.yaml"))
        summary(run_dir, stage, splits, prep["y_std"])
        print(f"INFO: stage {stage} took {time.time() - t0:.0f}s", flush=True)
    return run_dir


def main(argv=None):
    run(argv)


if __name__ == "__main__":
    main()
