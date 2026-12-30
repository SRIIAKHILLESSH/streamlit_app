"""Thirty pre-draw rules for chronological Daily 3 histories, newest result first."""
import numpy as np


def _digits(x):
    return x // 100, x // 10 % 10, x % 10


def _digit_set(a, b, c):
    return (1 << a) | (1 << b) | (1 << c)


def _double_slots(a, b, c):
    # One bit for each equal pair. A triple sets all three bits.
    return (a == b) + 2 * (a == c) + 4 * (b == c)


def _sorted_number(a, b, c):
    lowest = np.minimum(np.minimum(a, b), c)
    highest = np.maximum(np.maximum(a, b), c)
    return 100 * lowest + 10 * (a + b + c - lowest - highest) + highest


def relation_rules(past):
    """Yield name, description, candidate mask and optional active rows.

    Column n is the straight number n, including 000 through 099. Each row
    of past contains the 14 latest recorded results available before a draw.
    """
    past = np.asarray(past)
    if past.ndim != 2 or past.shape[1] != 14:
        raise ValueError("Expected 14 past draws per row")
    x, y, z = past[:, :3].astype(np.int16).T[:, :, None]
    n = np.arange(1000, dtype=np.int16)
    a, b, c = _digits(n)
    u, v, w = _digits(x)
    i, j, k = _digits(y)

    def fixed(mask):
        return np.broadcast_to(mask, (len(past), 1000))

    def two_matches(first, second, third):
        return (a == first).astype(np.int8) + (b == second) + (c == third) >= 2

    # 1-10. Digits carried or moved between positions.
    yield ("Same position", "At least one digit stays in its previous position.",
           (a == u) | (b == v) | (c == w), None)
    stable = (u == i) | (v == j) | (w == k)
    yield ("Held for three draws",
           "If a position repeated across the last two draws, at least one such position repeats again.",
           ((a == u) & (u == i)) | ((b == v) & (v == j)) | ((c == w) & (w == k)), stable[:, 0])
    yield ("Digit returns",
           "If the last two draws differ, at least one changed position returns to its digit from two draws ago.",
           ((a == i) & (u != i)) | ((b == j) & (v != j)) | ((c == k) & (w != k)), (x != y)[:, 0])
    yield ("Rotate left", "At least two positions match the previous digits rotated left from ABC to BCA.",
           two_matches(v, w, u), None)
    yield ("Rotate right", "At least two positions match the previous digits rotated right from ABC to CAB.",
           two_matches(w, u, v), None)
    yield ("Reverse the digits", "At least two positions match the previous digits reversed from ABC to CBA.",
           two_matches(w, v, u), None)
    yield ("Rearranged digits",
           "Unless all previous digits are identical, the same three digits appear in a different order.",
           (_sorted_number(a, b, c) == _sorted_number(u, v, w)) & (n != x), ((u != v) | (v != w))[:, 0])
    slots = _double_slots(u, v, w)
    double = ((slots > 0) & (slots < 7))[:, 0]
    digit = np.where(u == v, u, w)
    yield ("Repeated digit returns",
           "After exactly two identical digits, that digit appears at least twice again.",
           two_matches(digit, digit, digit), double)
    yield ("Double in the same places",
           "After a double, the next draw has a double in the same positions. The digit may change and triples do not count.",
           _double_slots(a, b, c) == slots, double)
    digits = _digit_set(a, b, c)
    yield ("Both draws represented",
           "At least one digit from each of the last two draws appears anywhere. A shared digit can count for both.",
           ((digits & _digit_set(u, v, w)) != 0) & ((digits & _digit_set(i, j, k)) != 0), None)

    # 11-20. Numeric steps, changes of direction and transitions between ranges.
    yield ("Reset after a high", "After 900–999, the next number is 000–100.",
           fixed(n <= 100), (x >= 900)[:, 0])
    yield ("Higher after a low", "After 000–100, the next number is strictly higher.",
           n > x, (x <= 100)[:, 0])
    yield ("Change halves", "After two draws in the same half, 000–499 or 500–999, the next crosses to the other half.",
           (n < 500) != (x < 500), ((x < 500) == (y < 500))[:, 0])
    projection = 2 * x - y
    yield ("Third increase",
           "After two increases, the next increase is at least as large as the last one. Only count cases where this can fit below 1000.",
           n >= projection, ((z < y) & (y < x) & (projection <= 999))[:, 0])
    gap = np.abs(x - y)
    yield ("Smaller step", "After an unequal pair of draws, the next absolute change is strictly smaller.",
           np.abs(n - x) < gap, (gap > 0)[:, 0])
    yield ("Repeat the step",
           "If repeating the last nonzero signed change stays in 000–999, the next draw is within 50 of that projection.",
           np.abs(n - projection) <= 50, ((gap > 0) & (projection >= 0) & (projection <= 999))[:, 0])
    yield ("Back to the middle", "After 000–100 or 900–999, the next draw lands in 400–599.",
           fixed((n >= 400) & (n < 600)), ((x <= 100) | (x >= 900))[:, 0])
    median = np.sort(past[:, :3], axis=1)[:, 1:2].astype(np.int16)
    yield ("Near the recent median", "The next draw is within 100 of the median of the last three results.",
           np.abs(n - median) <= 100, None)
    yield ("Inside a large step", "After a change of at least 300, the next result lies strictly between the last two.",
           (n > np.minimum(x, y)) & (n < np.maximum(x, y)), (gap >= 300)[:, 0])
    yield ("Climb to a high", "After 000–100 followed by 101–899, the next result reaches 900–999.",
           fixed(n >= 900), ((y <= 100) & (x > 100) & (x < 900))[:, 0])

    # 21-30. Digit sums, parity, order and spacing.
    total = a + b + c
    previous_sum = u + v + w
    yield ("Same digit sum", "The digit sum equals the previous digit sum.",
           total == previous_sum, None)
    yield ("Middle digit sum", "After a digit sum below 10 or above 17, the next sum is 10–17.",
           fixed((total >= 10) & (total <= 17)), ((previous_sum < 10) | (previous_sum > 17))[:, 0])
    yield ("Same digit range", "The difference between the largest and smallest digits matches the previous draw.",
           np.ptp([a, b, c], axis=0) == np.ptp([u, v, w], axis=0), None)
    yield ("Same odd count", "The number of odd digits matches the previous draw.",
           (a % 2 + b % 2 + c % 2) == (u % 2 + v % 2 + w % 2), None)
    yield ("Switch parity", "After two even or two odd results, the next number switches parity.",
           n % 2 != x % 2, (x % 2 == y % 2)[:, 0])
    yield ("Gap moves left", "The gap between the first two digits equals the previous gap between the last two, in absolute value.",
           np.abs(a - b) == np.abs(v - w), None)
    yield ("Same outer gap", "The absolute difference between the first and last digits matches the previous draw.",
           np.abs(a - c) == np.abs(u - w), None)
    yield ("Same digit order", "Both adjacent digit comparisons repeat the previous pattern of rises, falls or ties.",
           (np.sign(b - a) == np.sign(v - u)) & (np.sign(c - b) == np.sign(w - v)), None)
    yield ("Same remainder", "Dividing the result by 3 gives the same remainder as the previous draw.",
           n % 3 == x % 3, None)
    yield ("Digit product ending", "Multiplying all three digits gives the same final digit as the previous product.",
           a * b * c % 10 == u * v * w % 10, None)
