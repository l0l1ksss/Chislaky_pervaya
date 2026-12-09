"""Проверки, полный перебор возмущений и воспроизводимые замеры."""

import argparse
import csv
import json
import math
import platform
import signal
import statistics
import timeit
from collections import Counter as Histogram
from fractions import Fraction
from functools import cache
from pathlib import Path

from model import (
    Counter,
    Point,
    count_fastpow,
    count_iter,
    count_naive,
    count_sp_fastpow,
    count_sp_iter,
    count_sp_naive,
    perturbations,
    sparse_exponents,
)


FULL = (count_naive, count_fastpow, count_iter)
SPARSE = (count_sp_naive, count_sp_fastpow, count_sp_iter)
CHECKS = (
    (2, 7, 4, 2),
    (2, 7, 3, 0),
    (3, 11, 1, 3),
    (0, 7, 0, 6),
    (0, 7, 1, 1),
)
SPARSE_CHECKS = (
    (0, 2, 0), (1, 499, 1), (2, 500, 1),
    (2, 1000, 1), (0, 1000, 0), (3, 1000, 27),
    (6, 10000, 0), (2, 100000, 1), (1, 100000, 1),
    (3, 100000, 7), (0, 100000, 0),
)
SELECTED = (
    (2, 7, 4), (2, 7, 3), (3, 11, 1), (0, 7, 0), (0, 7, 1),
    (2, 11, 1), (3, 13, 2), (5, 17, 1), (1, 17, 2), (2, 17, 0),
)
OUTPUT = Path(__file__).with_name("results")


@cache
def histogram(a: int, b: int) -> tuple[int, ...]:
    counts = [0] * b
    for y in range(b):
        counts[pow(a, y, b)] += 1
    return tuple(counts)


def lookup(a: int, b: int, c: int) -> int:
    return histogram(a, b)[c]


def check() -> dict:
    full = []
    for *p, expected in CHECKS:
        values = [counter(*p) for counter in FULL]
        assert values == [expected] * 3, (p, values, expected)
        full.append([p, values])

    sparse = []
    for p in SPARSE_CHECKS:
        values = [counter(*p) for counter in SPARSE]
        assert values[0] == values[1] == values[2], (p, values)
        sparse.append([p, values])

    exhaustive = 0
    for b in range(2, 51):
        for a in range(b):
            for c, expected in enumerate(histogram(a, b)):
                values = [counter(a, b, c) for counter in FULL]
                assert values == [expected] * 3, ((a, b, c), values, expected)
                exhaustive += 1
    for b in (2, 499, 500, 501, 10**15):
        assert len(sparse_exponents(b)) == min(b, 500)
    return {"full": full, "sparse": sparse, "full_exhaustive": exhaustive}


def summarize(p: Point, counter: Counter = lookup) -> dict:
    count, changes = perturbations(p, counter)
    kappa = max(row.sensitivity for row in changes)
    return {
        "point": p,
        "count": count,
        "kappa": str(kappa),
        "changes": {
            row.operation: {
                "point": row.point,
                "count": row.count,
                "d": str(row.input_change),
                "s": str(row.sensitivity),
            }
            for row in changes
        },
    }


def write_csv(name: str, header: list, rows: list) -> None:
    with (OUTPUT / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def sensitivity_study() -> dict:
    labels = ("a-", "a+", "b-", "b+", "c-", "c+")
    rows = []
    for b in (7, 11, 13, 17):
        for a in (2, 3, 5):
            for c in range(b):
                point = summarize((a, b, c))
                rows.append([
                    a, b, c, point["count"],
                    *(point["changes"][label]["count"] for label in labels),
                ])
    write_csv("perturbations_7_11_13_17.csv", ["a", "b", "c", "N", *labels], rows)

    distribution: Histogram[int] = Histogram()
    best = Fraction(-1)
    maxima = []
    stable = None
    changed_by_b = []
    for b in range(2, 51):
        changed: Histogram[str] = Histogram()
        for a in range(b):
            for c in range(b):
                p = (a, b, c)
                count, changes = perturbations(p, lookup)
                distribution[count] += 1
                affected = {row.operation[0] for row in changes if row.count != count}
                changed.update(affected)
                changed["any"] += bool(affected)

                kappa = max(row.sensitivity for row in changes)
                if kappa > best:
                    best, maxima = kappa, []
                if kappa == best:
                    maxima.append(p)
                if (
                    stable is None and not affected and count > 0
                    and 0 < a < b - 1 and 0 < c < b - 1 and len(changes) == 6
                ):
                    stable = p
        changed_by_b.append([b, b**2, *(changed[key] for key in ("any", "a", "b", "c"))])

    write_csv("changed_by_b.csv", ["b", "total", "any", "a", "b_axis", "c"], changed_by_b)
    write_csv("distribution.csv", ["N", "points"], sorted(distribution.items()))
    return {
        "selected": [summarize(p) for p in SELECTED],
        "maxima": [summarize(p) for p in maxima],
        "stable": summarize(stable) if stable is not None else None,
        "distribution": dict(sorted(distribution.items())),
        "changed_by_b": changed_by_b,
        "sparse": [
            [summarize((a, b, c), count_sp_fastpow) for a, c in ((2, 1), (1, 2), (2, 0))]
            for b in (10**6, 10**9, 10**12)
        ],
        "sparse_examples": [
            [a, count_sp_fastpow(a, 10**12, 1)]
            for a in (0, 1, 2, 3, 10**12 - 1)
        ],
    }


class BenchmarkTimeout(Exception):
    pass


def _stop_benchmark(signum: int, frame: object) -> None:
    raise BenchmarkTimeout


def benchmark(counter: Counter, p: Point) -> dict:
    timer = timeit.Timer(lambda: counter(*p))
    previous = signal.signal(signal.SIGALRM, _stop_benchmark)
    try:
        signal.setitimer(signal.ITIMER_REAL, 60)
        first = timer.timeit(number=1)
    except BenchmarkTimeout:
        return {"timeout": True}
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
    if first >= 5:
        return {"seconds": first, "repeats": 1, "batch": 1}
    batch = min(100000, max(1, math.ceil(0.06 / max(first, 1e-12))))
    repeats = 3 if first >= 0.25 else 7
    samples = [elapsed / batch for elapsed in timer.repeat(repeat=repeats, number=batch)]
    return {"seconds": statistics.median(samples), "repeats": repeats, "batch": batch}


def sparse_work(counter: Counter, b: int) -> int:
    if counter == count_sp_naive:
        return sum(sparse_exponents(b))
    return b - 1


def time_experiments() -> dict:
    full = {}
    for b in (100, 300, 1000, 3000, 10000):
        full[b] = {fn.__name__: benchmark(fn, (2, b, 1)) for fn in FULL}
        print("Полный диапазон", b, full[b], flush=True)

    sparse = {}
    calibration = {}
    for b in (10**3, 10**5, 10**7, 10**9, 10**12, 10**15):
        sparse[b] = {}
        for fn in SPARSE:
            estimate = None
            if fn in calibration:
                base_b, base_time = calibration[fn]
                estimate = base_time * sparse_work(fn, b) / sparse_work(fn, base_b)
            if estimate is not None and estimate > 60:
                entry = {"estimated_seconds": estimate, "calibration_b": base_b}
            else:
                entry = benchmark(fn, (2, b, 1))
                if entry.get("timeout") and estimate is not None:
                    entry.update(estimated_seconds=estimate, calibration_b=base_b)
                if fn != count_sp_fastpow and "seconds" in entry:
                    calibration[fn] = b, entry["seconds"]
            sparse[b][fn.__name__] = entry
        print("Разреженный диапазон", b, sparse[b], flush=True)

    return {
        "python": platform.python_implementation() + " " + platform.python_version(),
        "full": full,
        "sparse": sparse,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("check", "study", "timing"), nargs="?", default="study")
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True)
    name, task = {
        "check": ("checks", check),
        "study": ("study", sensitivity_study),
        "timing": ("timing", time_experiments),
    }[args.part]
    result = task()
    (OUTPUT / f"{name}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Готово: results/{name}.json")


if __name__ == "__main__":
    main()
