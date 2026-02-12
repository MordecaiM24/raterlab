"""Build the report from a run directory: results.json, the forest plot,
clusters.json, and report.md. Consumes only ratings.jsonl + data/ — no API
keys needed."""

from __future__ import annotations

import json
from pathlib import Path

from .analysis import analyze_run, load_ratings
from .datasets import load_attributes

# categorical slots from the validated reference palette (light mode);
# the magenta's low surface contrast is relieved by the printed estimate column
C_HH = "#2a78d6"  # human-human
C_MM = "#008300"  # model-model
C_HM = "#e87ba4"  # human-model
INK = "#0b0b0b"
INK2 = "#52514e"
SURFACE = "#fcfcfb"
GRID = "#e4e3e0"

CELLS = [
    ("human_human", "human–human", C_HH),
    ("model_model", "model–model", C_MM),
    ("human_model", "human–model", C_HM),
]


def forest_plot(results: dict, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = results["three_by_three"]
    # order attributes by human-human (falling back to human-model) alpha
    rows = sorted(
        rows,
        key=lambda r: -(r.get("human_human") or r.get("human_model") or {}).get("alpha", 0),
    )
    n_attr = len(rows)
    fig_h = 1.05 * n_attr + 1.4
    fig, ax = plt.subplots(figsize=(8.6, fig_h), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)

    y = 0
    yticks, ylabels = [], []
    for r in rows:
        group_top = y
        for cell_key, cell_label, color in CELLS:
            cell = r.get(cell_key)
            if not cell:
                continue
            a = cell["alpha"]
            lo, hi = cell.get("ci_low"), cell.get("ci_high")
            if lo is not None:
                ax.plot([lo, hi], [y, y], color=color, lw=2, solid_capstyle="round",
                        zorder=3)
            marker = "s" if r.get("human_model_is_gold") and cell_key == "human_model" else "o"
            ax.plot([a], [y], marker, color=color, ms=7, zorder=4,
                    markeredgecolor=SURFACE, markeredgewidth=1)
            ci_txt = f" [{lo:.2f}, {hi:.2f}]" if lo is not None else ""
            ax.text(1.06, y, f"{a:.2f}{ci_txt}", va="center", ha="left",
                    fontsize=8, color=INK2, family="monospace")
            y += 1
        mid = (group_top + y - 1) / 2
        yticks.append(mid)
        label = r["attr"]
        if r.get("human_model_is_gold"):
            label += " *"
        ylabels.append(f"{label}\n({r['level']}, n={r['n_items']})")
        y += 0.8  # gap between attribute groups

    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels, fontsize=9, color=INK)
    ax.invert_yaxis()
    ax.axvline(0, color=INK2, lw=1, ls=":", zorder=1)
    ax.axvline(0.8, color=GRID, lw=1, ls="--", zorder=1)
    ax.text(0.8, -0.9, "α=0.8\n(reliable)", fontsize=7, color=INK2, ha="center")
    ax.set_xlim(-0.35, 1.45)
    ax.set_xticks([-0.2, 0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Krippendorff's α (95% bootstrap CI over items)",
                  fontsize=9, color=INK)
    ax.tick_params(colors=INK2, labelsize=8)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.xaxis.grid(True, color=GRID, lw=0.7, zorder=0)
    ax.set_axisbelow(True)

    handles = [
        plt.Line2D([], [], color=c, marker="o", ls="-", lw=2, ms=7,
                   markeredgecolor=SURFACE, label=lbl)
        for _, lbl, c in CELLS
    ]
    ax.legend(handles=handles, loc="lower left", frameon=False, fontsize=8,
              ncol=3, bbox_to_anchor=(0.0, 1.005), labelcolor=INK)
    ax.set_title(
        "Inter-rater reliability: human pools vs LLM ensembles\n"
        "(* = human side is a single gold/consensus label)",
        fontsize=10, color=INK, loc="left", pad=28,
    )
    fig.tight_layout()
    fig.savefig(out_path, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


def _fmt_cell(cell: dict | None) -> str:
    if not cell:
        return "—"
    s = f"{cell['alpha']:.2f}"
    if cell.get("ci_low") is not None:
        s += f" [{cell['ci_low']:.2f}, {cell['ci_high']:.2f}]"
    return s


def write_markdown(results: dict, clusters: list[dict], run_dir: Path) -> Path:
    lines = ["# RaterLab run report", ""]
    lines += ["## 3×3 reliability comparison", "",
              "| attribute | level | n | human–human | model–model | human–model |",
              "|---|---|---|---|---|---|"]
    for r in results["three_by_three"]:
        star = " \\*" if r.get("human_model_is_gold") else ""
        lines.append(
            f"| {r['attr']}{star} | {r['level']} | {r['n_items']} | "
            f"{_fmt_cell(r.get('human_human'))} | {_fmt_cell(r.get('model_model'))} | "
            f"{_fmt_cell(r.get('human_model'))} |"
        )
    lines += ["", "\\* human side is a single gold/consensus label, not a rater pool.", ""]

    lines += ["## Herding: model–model agreement when the model majority is wrong", "",
              "| attribute | n right | n wrong | α when right | α when wrong |",
              "|---|---|---|---|---|"]
    for h in results["herding"]:
        lines.append(
            f"| {h['attr']} | {h['n_majority_right']} | {h['n_majority_wrong']} | "
            f"{_fmt_cell(h['mm_alpha_when_majority_right'])} | "
            f"{_fmt_cell(h['mm_alpha_when_majority_wrong'])} |"
        )

    lines += ["", "## Axis dominance: what moves labels more, model or persona?", "",
              "| attribute | same model, diff persona | same persona, diff model | diff both |",
              "|---|---|---|---|"]
    for a in results["axis_dominance"]:
        def f(v):
            return f"{v:.3f}" if v is not None else "—"
        lines.append(
            f"| {a['attr']} | {f(a['same_model_diff_persona'])} | "
            f"{f(a['same_persona_diff_model'])} | {f(a['diff_both'])} |"
        )

    lines += ["", "## Error decomposition vs gold (model pool)", "",
              "| attribute | all correct | systematic | idiosyncratic | split | shared-error rate |",
              "|---|---|---|---|---|---|"]
    for d in results["decomposition"]:
        c = d["counts"]
        lines.append(
            f"| {d['attr']} | {c['all_correct']} | {c['systematic']} | "
            f"{c['idiosyncratic']} | {c['split']} | {d['shared_error_rate']:.2f} |"
        )

    if clusters:
        lines += ["", "## Disagreement clusters", ""]
        for c in clusters:
            lines.append(f"### Cluster {c['cluster']} (n={c['size']}) — terms: "
                         f"{', '.join(c['top_terms'])}")
            for ex in c["exemplars"]:
                txt = ex["text"][:180].replace("\n", " ")
                lines.append(f"- `{ex['attr']}` {ex['id']} (split={ex['model_split']}, "
                             f"vs-human={ex['human_model_dist']}): {txt}…")
            lines.append("")

    lines += ["", "## Coverage", "",
              "| attribute | raters | ratings obtained / expected |", "|---|---|---|"]
    for c in results["coverage"]:
        lines.append(f"| {c['attr']} | {c['raters']} | {c['rated']} / {c['expected']} |")

    out = run_dir / "report.md"
    out.write_text("\n".join(lines) + "\n")
    return out


def build_report(run_dir: Path, data_dir: Path, n_boot: int = 1000) -> dict:
    results = analyze_run(run_dir, data_dir, n_boot)
    (run_dir / "results.json").write_text(json.dumps(results, indent=2))
    forest_plot(results, run_dir / "forest.png")
    forest_plot(results, run_dir / "forest.svg")
    try:
        from .clusters import run_clustering

        clusters = run_clustering(run_dir, load_attributes(data_dir), load_ratings(run_dir))
    except Exception as e:  # clustering is optional; never block the stats
        print(f"clustering skipped: {e}")
        clusters = []
    md = write_markdown(results, clusters, run_dir)
    print(f"report -> {md}, figure -> {run_dir / 'forest.png'}")
    return results
