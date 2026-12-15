"""All paper figures and the table from small runs, without LaTeX."""

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch
import yaml

from conftest import run_args
from cocoa.figures import paper
from cocoa.run import run


@pytest.fixture(autouse=True)
def float32_default():
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    yield
    torch.set_default_dtype(previous)


def test_all_figures(data_file, tmp_path):
    het = run(run_args(data_file, tmp_path, "predictor.rank=0", "run_name=het"))
    corr = run(run_args(data_file, tmp_path, "run_name=corr"))
    ens = run(run_args(data_file, tmp_path, "predictor.members=3", "run_name=ens"))
    # with the kernel stage, used by the distributions, the other runs stop at stage 5
    corr2 = run(
        run_args(
            data_file,
            tmp_path,
            "seed=2",
            "run_name=corr2",
            "stages=[1,2,3,4,5,6]",
            "kernel.steps=5",
            "kernel.anchors=200",
            "kernel.features=50",
        )
    )
    cfg_file = tmp_path / "figures.yaml"
    cfg_file.write_text(
        yaml.safe_dump(
            dict(
                out_dir=str(tmp_path / "figures"),
                usetex=False,
                n_rep=50,
                grid={"MLP": {"het": het, "corr": corr}, "ensemble": {"corr": ens}},
                rank_scan={0: het, 3: [corr, corr2]},
                distributions=[corr, corr2],
                distribution_bins=10,
                distribution_observables=["m_aa", "y_aa", "pt_a1", "dR_aj"],
                pooled={"corr": [corr, corr2]},
                neighbours={"corr": [corr2]},
                toy=False,
            )
        )
    )
    paper.main([str(cfg_file)])
    out = tmp_path / "figures"
    for name in (
        "pulls_l",
        "pulls_a",
        "calibration",
        "accuracy",
        "observables_relative",
        "observables_flat",
        "rank_scan",
        "distributions",
        "pooled",
        "neighbours_relative",
        "neighbours_flat",
    ):
        assert os.path.getsize(out / f"{name}.pdf") > 0, name
    rows = json.loads((out / "table.json").read_text())
    assert len(rows) == 6 and {r["eval"] for r in rows} == {"as trained", "staged"}
    # coverage is cached in the run directories for the next call
    assert os.path.exists(os.path.join(corr, "coverage_stage5.json"))
    assert os.path.exists(os.path.join(corr, "coverage_stage1.json"))


def test_staged_stage_takes_the_kernel_only_on_the_last_stage(data_file, tmp_path):
    kernel = [
        "stages=[1,2,3,4,5,6]",
        "kernel.steps=5",
        "kernel.anchors=200",
        "kernel.features=50",
    ]
    on_last = run(run_args(data_file, tmp_path, "run_name=on5", *kernel))
    on_width = run(
        run_args(data_file, tmp_path, "run_name=on2", "kernel.base_stage=2", *kernel)
    )
    assert paper.final_stage(on_last) == 6
    # a kernel on the width fit of stage 2 would replace stages 3-5
    assert paper.final_stage(on_width) == 5


def test_paper_figure_file():
    """configs/figures.yaml is a valid figure file with the runs of configs/paper.yaml."""
    cfg = paper.load(
        os.path.join(os.path.dirname(__file__), "..", "configs", "figures.yaml")
    )
    assert sorted(cfg["rank_scan"]) == [0, 1, 2, 4, 8, 16, 32, 64, 128, 256]
    assert list(cfg["neighbours"]) == ["Heteroscedastic", "$R=128$"]


def test_grid_entries_take_a_pattern_of_one_run(tmp_path):
    for name in ("x_paper_r0_s1", "x_paper_r128_s1", "x_paper_r128_s2"):
        (tmp_path / name).mkdir()
    cfg = {**paper.DEFAULTS, "grid": {"MLP": {"het": str(tmp_path / "*_r0_s1")}}}
    assert paper.expand_patterns(cfg)["grid"]["MLP"]["het"] == str(
        tmp_path / "x_paper_r0_s1"
    )
    cfg = {**paper.DEFAULTS, "grid": {"MLP": {"corr": str(tmp_path / "*_r128_s?")}}}
    with pytest.raises(ValueError, match="matches 2 run directories"):
        paper.expand_patterns(cfg)
    # a plain path stays as it is, whether it exists or not
    cfg = {**paper.DEFAULTS, "grid": {"MLP": {"het": "results/some_run"}}}
    assert paper.expand_patterns(cfg)["grid"]["MLP"]["het"] == "results/some_run"


def test_unfinished_runs_are_flagged(data_file, tmp_path, capsys):
    stage1 = run(run_args(data_file, tmp_path, "stages=1", "run_name=only1"))
    cfg = {**paper.DEFAULTS, "grid": {"MLP": {"het": stage1}}, "toy": False}
    paper.check_runs(cfg)
    assert "stage 1  WARNING: not conditioned" in capsys.readouterr().out


def test_neighbour_panels_from_pooled_results():
    def result(p_kernel, p_full, n_xi):
        entry = lambda p: {
            "neighbours": {
                s: {"0.683": p, "0.954": min(p + 0.25, 1.0)}
                for s in ("10", "100", "1000")
            }
        }
        per = {
            "kernel": entry(p_kernel),
            "full": entry(p_full),
            "diagonal": entry(p_full),
        }
        return {
            "observables": {"relative": per, "flat": per},
            "neighbour_counts": {"10": 300.0, "100": 300.0, "1000": 111.0},
            "neighbour_n_xi": {"10": n_xi, "100": 4 * n_xi, "1000": 8 * n_xi},
        }

    pooled = {"het": (result(0.70, 0.40, 2.0), 5), "corr": (result(0.68, 0.45, 1.5), 5)}
    fig = paper.draw_neighbours(pooled, "relative", usetex=False)
    axs = fig.axes
    assert [ax.get_title(loc="left") for ax in axs] == ["het", "corr"]
    assert all(ax.get_title(loc="right") == paper.PROCESS for ax in axs)
    for ax, (d, n_runs) in zip(axs, pooled.values()):
        bars = ax.containers
        # kernel and full at both levels, side by side at every size
        assert len(bars) == 4
        x_kernel, x_full = bars[0].lines[0].get_xdata(), bars[2].lines[0].get_xdata()
        assert np.all(x_kernel < np.array([10, 100, 1000])) and np.all(
            x_full > np.array([10, 100, 1000])
        )
        assert np.allclose(bars[2].lines[0].get_ydata(), 0.40 if ax is axs[0] else 0.45)
        # binomial error of a calibrated model for the sums of all trainings
        seg = bars[0].lines[2][0].get_segments()[0]
        assert np.isclose(
            0.5 * (seg[1][1] - seg[0][1]), np.sqrt(0.683 * 0.317 / (n_runs * 300))
        )
        assert [t.get_text() for t in ax.texts][
            0
        ] == rf"$n_\xi = {d['neighbour_n_xi']['10']:.1f}$"
    plt.close(fig)


def test_run_patterns(tmp_path, monkeypatch):
    for name in ("a_r1_s2", "a_r1_s1", "a_r128_s1", "a_r1_s1_refit_wd"):
        (tmp_path / name).mkdir()
    (tmp_path / "a_r1_s3").write_text("not a run directory")
    monkeypatch.chdir(tmp_path)
    assert paper.expand_runs("*_r1_s?", "test") == ["a_r1_s1", "a_r1_s2"]
    assert paper.expand_runs(["a_r128_s1", "*_r1_s?"], "test") == [
        "a_r128_s1",
        "a_r1_s1",
        "a_r1_s2",
    ]
    cfg = paper.expand_patterns(
        {**paper.DEFAULTS, "rank_scan": {1: "*_r1_s?", 128: "a_r128_s1"}}
    )
    assert cfg["rank_scan"] == {1: ["a_r1_s1", "a_r1_s2"], 128: ["a_r128_s1"]}
    with pytest.raises(ValueError, match="no run directory matches"):
        paper.expand_runs("*_r2_s?", "rank_scan 2")


def test_unknown_entries_fail(tmp_path):
    cfg_file = tmp_path / "figures.yaml"
    cfg_file.write_text("gird: {}\n")
    with pytest.raises(KeyError):
        paper.load(str(cfg_file))
