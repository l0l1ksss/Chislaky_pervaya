"""Число решений сравнения a**y ≡ c (mod b)."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from fractions import Fraction


K = 500
Point = tuple[int, int, int]
Counter = Callable[[int, int, int], int]


def _naive_power(a: int, y: int, b: int) -> int:
    residue = 1
    for _ in range(y):
        residue = (residue * a) % b
    return residue


def count_naive(a: int, b: int, c: int) -> int:
    return sum(_naive_power(a, y, b) == c for y in range(b))


def count_fastpow(a: int, b: int, c: int) -> int:
    return sum(pow(a, y, b) == c for y in range(b))


def count_iter(a: int, b: int, c: int) -> int:
    residue = 1
    count = int(c == 1)
    for _ in range(1, b):
        residue = (residue * a) % b
        count += residue == c
    return count


def sparse_exponents(b: int) -> set[int]:
    return {i * (b - 1) // (K - 1) for i in range(K)}


def count_sp_naive(a: int, b: int, c: int) -> int:
    return sum(_naive_power(a, y, b) == c for y in sparse_exponents(b))


def count_sp_fastpow(a: int, b: int, c: int) -> int:
    return sum(pow(a, y, b) == c for y in sparse_exponents(b))


def count_sp_iter(a: int, b: int, c: int) -> int:
    exponents = sparse_exponents(b)
    residue = 1
    count = int(c == 1)
    for y in range(1, b):
        residue = (residue * a) % b
        if y in exponents:
            count += residue == c
    return count


def neighbors(p: Point) -> Iterator[tuple[str, Point]]:
    a, b, c = p
    for step, sign in ((-1, "-"), (1, "+")):
        yield f"a{sign}", ((a + step) % b, b, c)
        yield f"c{sign}", (a, b, (c + step) % b)
        new_b = b + step
        if new_b >= 2:
            yield f"b{sign}", (a % new_b, new_b, c % new_b)


@dataclass(frozen=True)
class Perturbation:
    operation: str
    point: Point
    count: int
    input_change: Fraction
    sensitivity: Fraction


def perturbations(
    p: Point, counter: Counter = count_iter
) -> tuple[int, list[Perturbation]]:
    original = counter(*p)
    rows = []
    for operation, point in neighbors(p):
        input_change = max(
            Fraction(abs(changed - base), max(abs(base), 1))
            for base, changed in zip(p, point)
        )
        if input_change == 0:
            continue
        count = counter(*point)
        relative_output = Fraction(abs(count - original), max(original, 1))
        rows.append(Perturbation(
            operation, point, count, input_change, relative_output / input_change
        ))
    return original, rows


def condition_number(p: Point, counter: Counter = count_iter) -> Fraction:
    _, rows = perturbations(p, counter)
    return max((row.sensitivity for row in rows), default=Fraction(0))
