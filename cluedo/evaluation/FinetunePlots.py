import csv
import json
import os
import statistics
import matplotlib.pyplot as plt

from evaluation.Analysis import read_rows, behaviour, moving_average

ROOT = "evaluation/finetune_analysis"
GULLIBLE, NORMAL = "falls_for_bluffs", "normal_knowledge"
ARMS = {"ft_gullible": "Gullible bots", "ft_mixed": "Mixed arena", "ft_self": "Self-play (control)"}
COLORS = {"ft_gullible": "#f47230", "ft_mixed": "#00b894", "ft_self": "#257de0"}
FAIR_SHARE = statistics.mean(1 / n for n in (3, 4, 5, 6))

def metrics(run, checkpoint, pool):
    root = os.path.join(ROOT, run)
    per_count = []
    for n in (3, 4, 5, 6):
        games = read_rows(root, checkpoint, n, pool, "game")
        actions = read_rows(root, checkpoint, n, pool, "actions")
        wrong = [row for row in actions if row["label"] != checkpoint
                and row["kind"] == "ACCUSE" and row["correct"] == "False"]
        fooled = sum(checkpoint in row["holders"].split() for row in wrong)
        per_count.append({
            "win_rate": sum(row["winner"] == checkpoint for row in games) / len(games),
            "bluff": behaviour(root, checkpoint, n, pool)["bluff"],
            "fooled": fooled / len(games),
            "other_wrong": (len(wrong) - fooled) / len(games),
        })
    return {key: statistics.mean(row[key] for row in per_count) for key in per_count[0]}

def arm_points(run):
    with open(os.path.join("checkpoints", run, "config.json")) as f:
        base = os.path.basename(os.path.normpath(json.load(f)["init_path"]))
    names = [name for name in os.listdir(os.path.join(ROOT, run)) if name.startswith("batch_")]
    batches = sorted(int(name.removeprefix("batch_")) for name in names)
    return [(0, base, "final")] + [(batch, run, f"batch_{batch}") for batch in batches]

def summarise():
    rows = []
    for run in sorted(os.listdir(ROOT)):
        if run.startswith("ft_"):
            points = arm_points(run)
        elif run.startswith("gullible_run"):
            points = [("final", run, "final")]
        else:
            continue
        for batch, folder, checkpoint in points:
            for pool in (GULLIBLE, NORMAL):
                rows.append({"run": run, "batch": batch, "pool": pool, **metrics(folder, checkpoint, pool)})
    with open(os.path.join(ROOT, "summary.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return rows

def curve(rows, prefix, pool, key):
    by_batch = {}
    for row in rows:
        if row["run"].startswith(prefix) and row["pool"] == pool:
            by_batch.setdefault(row["batch"], []).append(row[key])
    batches = sorted(by_batch)
    return batches, [statistics.mean(by_batch[batch]) for batch in batches]

def plot_tradeoff(rows):
    fig, ax = plt.subplots(figsize=(7.5, 5.5), layout="constrained")
    for arm, name in ARMS.items():
        x = curve(rows, arm, NORMAL, "win_rate")[1]
        y = curve(rows, arm, GULLIBLE, "win_rate")[1]
        ax.scatter(x[1:], y[1:], s=20, color=COLORS[arm], alpha=0.35, linewidths=0)
        x, y = moving_average(x, 3), moving_average(y, 3)
        ax.plot(x, y, color=COLORS[arm], linewidth=2, label=name)
        ax.scatter(x[-1], y[-1], s=80, color=COLORS[arm], edgecolors="white", zorder=3)

    for prefix, marker, color, name in (("ft_", "s", "black", "Self-play base (start)"),
                                        ("gullible_run", "D", "gray", "Gullible-trained from scratch")):
        x = curve(rows, prefix, NORMAL, "win_rate")[1][0]
        y = curve(rows, prefix, GULLIBLE, "win_rate")[1][0]
        ax.scatter(x, y, s=90, marker=marker, color=color, edgecolors="white", zorder=4, label=name)

    ax.axhline(FAIR_SHARE, color="gray", linestyle="--", linewidth=1)
    ax.axvline(FAIR_SHARE, color="gray", linestyle="--", linewidth=1)
    ax.set_xlabel("Win rate against normal bots (robustness)")
    ax.set_ylabel("Win rate against gullible bots (exploitation)")
    ax.set_title("Exploitation vs robustness (dashed: fair share)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left")
    fig.savefig(os.path.join(ROOT, "tradeoff.png"), dpi=200)
    plt.close(fig)

def plot_curves(rows):
    panels = {
        "win_rate": "Win rate (dashed: fair share)",
        "bluff": "Suggestions naming an own card",
        "fooled": "Wrong bot accusations per game\nthat name a model card",
        "other_wrong": "Wrong bot accusations per game\nthat name no model card",
    }
    fig, axes = plt.subplots(2, 4, figsize=(15, 7), sharex=True, layout="constrained")
    for row_axes, pool, pool_name in zip(axes, (GULLIBLE, NORMAL), ("gullible", "normal")):
        for ax, (key, title) in zip(row_axes, panels.items()):
            for arm, name in ARMS.items():
                ax.plot(*curve(rows, arm, pool, key), color=COLORS[arm], linewidth=2,
                        marker="o", markersize=4, label=name)
            ax.set_title(title, fontsize=10)
            ax.set_ylim(0, {"win_rate": 0.4, "bluff": 0.6}.get(key, 1))
            ax.grid(alpha=0.3)
        row_axes[0].axhline(FAIR_SHARE, color="gray", linestyle="--", linewidth=1)
        row_axes[0].set_ylabel(f"Against {pool_name} bots")
    for ax in axes[1]:
        ax.set_xlabel("Fine-tuning batches")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=3)
    fig.savefig(os.path.join(ROOT, "finetune_curves.png"), dpi=200)
    plt.close(fig)

if __name__ == "__main__":
    rows = summarise()
    plot_tradeoff(rows)
    plot_curves(rows)