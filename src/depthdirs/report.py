"""Turn the result CSVs into the paper's tables and figures.

Everything is read from outputs/ on Drive, so this runs without a GPU and can be repeated at any
time. Models or layers that are not finished yet are left as XX.X.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from .config import output_dir
from .encoders import SPECS
from .probe import ALL, layer_names
from .subspace import k95

STYLE = {"dinov2": ("#0072B2", "o"), "mae": ("#E69F00", "s"), "ijepa": ("#009E73", "^"), "vjepa2": ("#CC79A7", "D")}
DEPTHS = ["1/4", "1/2", "3/4", "end", "all four"]
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
MISSING = "XX.X"


def load_results(cfg: dict) -> pd.DataFrame:
    files = sorted((output_dir(cfg) / "subspace").glob("*.csv"))
    if not files:
        raise FileNotFoundError("No subspace results yet. Run notebooks/04_subspace_test.ipynb first.")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def summarise(cfg: dict, results: pd.DataFrame) -> pd.DataFrame:
    """One line per probe: full score, k=0 score, k95."""
    rows = []
    for (model, layer, seed), g in results.groupby(["model", "layer", "seed"], sort=False):
        top = g[g.kind == "top"].sort_values("k")
        rows.append({"model": model, "layer": layer, "relative_depth": DEPTHS[layer_names(model).index(layer)],
                     "seed": seed, "delta1_full": g[g.kind == "full"].delta1.item(),
                     "delta1_k0": top.delta1.iloc[0],
                     "k95": k95(top.k.astype(int).tolist(), top.recovery.tolist(), cfg["subspace"]["recovery_target"])})
    return pd.DataFrame(rows)


def main_table(cfg: dict, summary: pd.DataFrame) -> pd.DataFrame:
    """Rows: models. Columns: delta1 (%) and k95 for each layer, first seed."""
    first = summary[summary.seed == cfg["seeds"][0]]
    table = {}
    for model, spec in SPECS.items():
        for depth in DEPTHS:
            hit = first[(first.model == model) & (first.relative_depth == depth)]
            table[spec["label"], f"delta1 {depth}"] = f"{100 * hit.delta1_full.item():.1f}" if len(hit) else MISSING
            table[spec["label"], f"k95 {depth}"] = hit.k95.item() if len(hit) else MISSING
    columns = [f"{m} {d}" for m in ("delta1", "k95") for d in DEPTHS]
    return pd.Series(table).unstack().loc[[s["label"] for s in SPECS.values()], columns]


def layer_share_table(cfg: dict) -> pd.DataFrame:
    """Same layout as Table 2 of Zhou et al.: contribution (%) of each layer to the four-layer probe."""
    table = pd.DataFrame(MISSING, index=[s["label"] for s in SPECS.values()], columns=DEPTHS[:4])
    for model, spec in SPECS.items():
        path = output_dir(cfg) / "layer_share" / f"{model}_seed{cfg['seeds'][0]}.csv"
        if path.exists():
            table.loc[spec["label"]] = [f"{v:.1f}" for v in pd.read_csv(path).share_percent]
    return table


def seed_table(results: pd.DataFrame) -> pd.DataFrame:
    """Four-layer probe over seeds: mean and standard deviation of delta1 (%) at each k."""
    g = results[(results.layer == ALL) & (results.kind == "top")].groupby(["model", "k"]).delta1
    out = (100 * g.agg(["mean", "std"])).round(2)
    out["seeds"] = g.count()
    return out


def _clean(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.set_axisbelow(True)


def plot_recovery(cfg: dict, results: pd.DataFrame, path: Path) -> None:
    """Recovery against k, one panel per layer. Solid: top k directions. Dotted: k random directions."""
    ks = cfg["subspace"]["ks"]
    first = results[results.seed == cfg["seeds"][0]]
    fig, axes = plt.subplots(1, 5, figsize=(13, 3), sharey=True)
    for i, (ax, depth) in enumerate(zip(axes, DEPTHS)):
        for model, (colour, marker) in STYLE.items():
            g = first[(first.model == model) & (first.layer == layer_names(model)[i])]
            for kind, line in (("top", "-"), ("random", ":")):
                curve = g[g.kind == kind].sort_values("k")
                if len(curve):
                    ax.plot(range(len(curve)), 100 * curve.recovery, line, color=colour, lw=1.8,
                            marker=marker if kind == "top" else None, ms=5, mec="white", mew=0.7,
                            label=SPECS[model]["label"] if kind == "top" else None)
        ax.axhline(100 * cfg["subspace"]["recovery_target"], color=MUTED, lw=0.8, ls="--")
        ax.set_xticks(range(len(ks)), ks)
        ax.set_xlabel("k, directions kept", color=INK, fontsize=9)
        ax.set_title(f"Layer: {depth}" if depth != "all four" else "All four layers", color=INK, fontsize=10)
        _clean(ax)
    axes[0].set_ylabel("Recovery (%)", color=INK, fontsize=9)
    handles, labels = max((ax.get_legend_handles_labels() for ax in axes), key=lambda hl: len(hl[0]))
    fig.legend(handles, labels, ncols=4, loc="lower center", bbox_to_anchor=(0.5, -0.09), frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_k95(cfg: dict, summary: pd.DataFrame, path: Path) -> None:
    """Grid of k95: models by layers. Darker means depth is spread over more directions."""
    ks = [str(k) for k in cfg["subspace"]["ks"]] + [f"above {max(cfg['subspace']['ks'])}"]
    first = summary[summary.seed == cfg["seeds"][0]]
    cmap = LinearSegmentedColormap.from_list("blue", ["#cce3fd", "#257de0", "#0e3d7e"])
    grid = np.full((len(SPECS), len(DEPTHS)), np.nan)
    fig, ax = plt.subplots(figsize=(6, 2.8))
    for r, model in enumerate(SPECS):
        for c, depth in enumerate(DEPTHS):
            hit = first[(first.model == model) & (first.relative_depth == depth)]
            text = hit.k95.item() if len(hit) else MISSING
            if text in ks:
                grid[r, c] = ks.index(text)
            dark = text in ks and ks.index(text) >= len(ks) / 2
            ax.text(c, r, text, ha="center", va="center", fontsize=10, color="white" if dark else INK)
    ax.imshow(grid, cmap=cmap, vmin=0, vmax=len(ks) - 1, aspect="auto")
    ax.set_xticks(np.arange(-0.5, len(DEPTHS)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(SPECS)), minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="both", length=0)
    ax.set_xticks(range(len(DEPTHS)), DEPTHS)
    ax.set_yticks(range(len(SPECS)), [s["label"] for s in SPECS.values()])
    ax.set_xlabel("Layer the probe reads", color=INK)
    ax.set_title("k95: smallest k that recovers 95% of the depth score", fontsize=10, color=INK)
    ax.spines[:].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def make_all(cfg: dict) -> None:
    out = output_dir(cfg) / "report"
    out.mkdir(exist_ok=True)
    results = load_results(cfg)
    summary = summarise(cfg, results)
    tables = {"summary": summary, "table_main": main_table(cfg, summary),
              "table_layer_share": layer_share_table(cfg), "table_seeds": seed_table(results)}
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=name != "summary")
        print(f"\n{name}\n{table.to_string()}")
    plot_recovery(cfg, results, out / "fig_recovery.png")
    plot_k95(cfg, summary, out / "fig_k95.png")
    print(f"\nSaved to {out}")
