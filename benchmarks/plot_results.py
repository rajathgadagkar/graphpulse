#!/usr/bin/env python3
"""Generate publication-quality plots for GraphPulse."""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "benchmarks" / "results"
PLOTS = ROOT / "docs" / "plots"

plt.rcParams.update({
    "figure.dpi": 150,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "legend.frameon": True,
})


def load_csv(path: Path):
    with open(path, "r", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def plot_mpi_scaling():
    datasets = [
        ("triangle_mpi_benchmarks.csv", "MPI Triangle Counting"),
        ("floyd_warshall_mpi_benchmarks.csv", "MPI Floyd-Warshall APSP"),
        ("cc_mpi_benchmarks.csv", "MPI Connected Components"),
    ]
    colors = ["#2563eb", "#059669", "#d97706", "#dc2626"]
    markers = ["o", "s", "^", "D"]

    fig, axes = plt.subplots(3, 2, figsize=(13, 12.5))
    for row_idx, (fname, title) in enumerate(datasets):
        rows = load_csv(RESULTS / fname)
        labels = []
        for r in rows:
            if r["size_label"] not in labels:
                labels.append(r["size_label"])
        procs = sorted({int(r["procs"]) for r in rows})
        ax_s, ax_e = axes[row_idx]
        ax_s.plot(procs, procs, "k--", alpha=0.45, label="Ideal Linear")
        ax_e.axhline(1.0, color="k", linestyle="--", alpha=0.45, label="Ideal Efficiency")

        for i, lbl in enumerate(labels):
            pts = sorted([r for r in rows if r["size_label"] == lbl], key=lambda x: int(x["procs"]))
            xs = [int(p["procs"]) for p in pts]
            ax_s.plot(xs, [float(p["speedup"]) for p in pts], marker=markers[i], color=colors[i], linewidth=2, label=lbl)
            ax_e.plot(xs, [float(p["efficiency"]) for p in pts], marker=markers[i], color=colors[i], linewidth=2, label=lbl)

        ax_s.set_title(f"{title} — Speedup vs P")
        ax_s.set_xlabel("MPI Processes (P)")
        ax_s.set_ylabel("Speedup S(P)")
        ax_s.set_xticks(procs)
        ax_s.legend(fontsize=8)

        ax_e.set_title(f"{title} — Parallel Efficiency vs P")
        ax_e.set_xlabel("MPI Processes (P)")
        ax_e.set_ylabel("Efficiency E(P)")
        ax_e.set_xticks(procs)
        ax_e.set_ylim(0, 1.15)
        ax_e.legend(fontsize=8)

    fig.tight_layout()
    out = PLOTS / "mpi_graph_scaling.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Generated {out}")


def plot_comm_vs_comp():
    tc = [r for r in load_csv(RESULTS / "triangle_mpi_benchmarks.csv") if "Very Large" in r["size_label"]]
    fw = [r for r in load_csv(RESULTS / "floyd_warshall_mpi_benchmarks.csv") if "Very Large" in r["size_label"]]
    cc = [r for r in load_csv(RESULTS / "cc_mpi_benchmarks.csv") if "Very Large" in r["size_label"]]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    panels = [
        (axes[0], tc, "Triangle Counting (100K V, 1M E)"),
        (axes[1], fw, "Floyd-Warshall APSP (N = 800)"),
        (axes[2], cc, "Connected Components (100K V, 1M E)"),
    ]
    for ax, data, title in panels:
        data = sorted(data, key=lambda r: int(r["procs"]))
        x = np.arange(len(data))
        comp = [float(r["compute_s"]) * 1000 for r in data]
        comm = [float(r["comm_s"]) * 1000 for r in data]
        ax.bar(x, comp, label="Computation (ms)", color="#2563eb", alpha=0.88)
        ax.bar(x, comm, bottom=comp, label="MPI Communication (ms)", color="#f97316", alpha=0.88)
        for i, (c, m) in enumerate(zip(comp, comm)):
            tot = c + m
            pct = (100.0 * m / tot) if tot > 0 else 0.0
            ax.text(i, tot * 1.02, f"{pct:.1f}%\ncomm", ha="center", va="bottom", fontsize=8)
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels([f"P={r['procs']}" for r in data])
        ax.set_ylabel("Time (ms)")
        ax.legend(fontsize=8)

    fig.suptitle("MPI Graph Algorithms — Computation vs. Communication Time", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    out = PLOTS / "comm_vs_comp.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Generated {out}")


def plot_mapreduce_analysis():
    tc_cmp = load_csv(RESULTS / "triangle_mpi_vs_mr.csv")
    sssp = load_csv(RESULTS / "sssp_mr_benchmarks.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))

    # Panel 1: MPI vs MapReduce Triangle Counting
    labels = [r["size_label"] for r in tc_cmp]
    x = np.arange(len(labels))
    w = 0.36
    ax1.bar(x - w / 2, [float(r["mpi_total_s"]) * 1000 for r in tc_cmp], w, label="MPI Triangle Count (P=4)", color="#2563eb")
    ax1.bar(x + w / 2, [float(r["mr_total_s"]) * 1000 for r in tc_cmp], w, label="2-Stage MapReduce (M=R=4)", color="#10b981")
    ax1.set_yscale("log")
    ax1.set_title("Triangle Counting: MPI vs. 2-Stage MapReduce")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=12)
    ax1.set_ylabel("Runtime (ms, log scale)")
    ax1.legend(fontsize=8)

    # Panel 2: Iterative MapReduce SSSP stage breakdown (W=4)
    w4 = [r for r in sssp if int(r["workers"]) == 4]
    s_labels = [f"{r['size_label']}\n({r['iterations']} iters)" for r in w4]
    x2 = np.arange(len(w4))
    m_ms = [float(r["mr_map_s"]) * 1000 for r in w4]
    sh_ms = [float(r["mr_shuffle_s"]) * 1000 for r in w4]
    r_ms = [float(r["mr_reduce_s"]) * 1000 for r in w4]
    ax2.bar(x2, m_ms, label="Map + Combiner (ms)", color="#10b981")
    ax2.bar(x2, sh_ms, bottom=m_ms, label="Shuffle/Sort (ms)", color="#f59e0b")
    ax2.bar(x2, r_ms, bottom=[a + b for a, b in zip(m_ms, sh_ms)], label="Reduce (ms)", color="#ef4444")
    ax2.set_title("Iterative MapReduce SSSP — Stage Breakdown (W=4)")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(s_labels, fontsize=8.5)
    ax2.set_ylabel("Cumulative Time Across Iterations (ms)")
    ax2.legend(fontsize=8)

    fig.tight_layout()
    out = PLOTS / "mapreduce_graph_analysis.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Generated {out}")


def main() -> None:
    PLOTS.mkdir(parents=True, exist_ok=True)
    plot_mpi_scaling()
    plot_comm_vs_comp()
    plot_mapreduce_analysis()


if __name__ == "__main__":
    main()
