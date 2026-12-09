"""Строит графики по данным, полученным в experiments.py."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, PercentFormatter


DATA = Path(__file__).with_name("results")


def save(fig, name: str) -> None:
    fig.savefig(DATA / name, dpi=220, facecolor="white")
    plt.close(fig)


def full_timings() -> None:
    full = json.loads((DATA / "timing.json").read_text(encoding="utf-8"))["full"]
    b_values = [int(b) for b in full]
    fig, axis = plt.subplots(figsize=(8, 3.25), layout="constrained")
    for style, marker, name in zip(("-", "--", "-."), ("o", "s", "^"), next(iter(full.values()))):
        times = [entry[name]["seconds"] for entry in full.values()]
        axis.loglog(b_values, times, color="black", linestyle=style, marker=marker,
                    label=name, linewidth=1.3, markersize=4)
    axis.set(xlabel="Модуль b", ylabel="Время одного вызова, с")
    axis.set_xticks(b_values, [f"{b:,}".replace(",", " ") for b in b_values])
    axis.grid(alpha=0.25, which="major")
    axis.legend(loc="upper left", frameon=False)
    save(fig, "full_timings.png")


def distribution() -> None:
    with (DATA / "distribution.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    counts = {int(row["N"]): int(row["points"]) for row in rows}
    keys = sorted(counts)
    fig, axis = plt.subplots(figsize=(8, 2.8), layout="constrained")
    axis.bar(keys, [counts[key] for key in keys], width=0.77, color="0.35", log=True)
    axis.set(xlabel="Число решений N", ylabel="Число точек", xlim=(-0.8, 50.8), ylim=(0.8, 90000))
    axis.xaxis.set_major_locator(MultipleLocator(5))
    axis.grid(alpha=0.25, axis="y")
    axis.set_axisbelow(True)
    for n in (0, 1, 2):
        axis.annotate(f"{counts[n]:,}".replace(",", " "), (n, counts[n]),
                      xytext=(3, 5), textcoords="offset points", fontsize=9)
    save(fig, "distribution.png")


def changed_share() -> None:
    with (DATA / "changed_by_b.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    fig, axis = plt.subplots(figsize=(8, 3.0), layout="constrained")
    for color, style, key, label in zip(
        ("0.05", "0.28", "0.38", "0.45"), ("-", "--", "-.", ":"), ("any", "a", "b_axis", "c"),
        ("Любой параметр", "Возмущения a", "Возмущения b", "Возмущения c"),
    ):
        axis.plot([int(row["b"]) for row in rows],
                  [int(row[key]) / int(row["total"]) for row in rows],
                  color=color, linestyle=style, label=label, linewidth=1.4)
    axis.set(xlabel="Исходный модуль b", ylabel="Доля точек с изменением N", ylim=(0, 1.05))
    axis.yaxis.set_major_formatter(PercentFormatter(1))
    axis.xaxis.set_major_locator(MultipleLocator(5))
    axis.grid(alpha=0.25)
    axis.legend(loc="lower left", frameon=True, ncols=2, fontsize=9)
    save(fig, "changed_share.png")


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    full_timings()
    distribution()
    changed_share()
