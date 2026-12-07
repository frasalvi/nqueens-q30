"""Independent recomputation of the work units of the translation-sharing count
(`necklace_fc <n> <mode> units`) and the combination of unit results into Q(n).

A unit is a class of balanced row sets (as many even as odd rows) under
rotation, reversal and complement of the n-bit mask; it is named by its
smallest member r0. Q(n) is the sum over all classes of
walk_sum * class_size / period (halved when transposition is off, mode flag 2).
The classes partition the balanced sets, so a collection of distinct units is
complete exactly when their class sizes sum to C(n, n/2).
"""

from math import comb


def class_data(r, n):
    """Class of an n-bit row set under rotation, reversal and complement.

    Args:
        r: row set as an integer below 2**n.
        n: board size.

    Returns:
        Tuple (is_smallest, class_size, period): whether r is the smallest
        member of its class, the number of distinct members, and the size of
        the rotation orbit of r.
    """
    full = (1 << n) - 1
    rev = int(format(r, "0%db" % n)[::-1], 2)
    members = set()
    period = 0
    for base in (r, rev, full ^ r, full ^ rev):
        x = base
        for j in range(n):
            members.add(x)
            x = ((x << 1) | (x >> (n - 1))) & full
            if base == r and period == 0 and x == r:
                period = j + 1
    return min(members) == r, len(members), period


def is_balanced(r, n):
    """Tells whether a row set has as many even as odd rows.

    Args:
        r: row set as an integer below 2**n.
        n: board size (even).

    Returns:
        True when the numbers of set bits at even and odd positions agree.
    """
    even = int("01" * (n // 2), 2)
    return bin(r & even).count("1") == bin(r & (even << 1)).count("1")


def combine(records, n, mode):
    """Checks unit records and adds them up.

    Args:
        records: iterable of dicts with the integer fields r0, k, size,
            period, walk_sum, contribution of one unit line each.
        n: board size.
        mode: mode flags of the run.

    Returns:
        Dict with: q (sum of the contributions of the distinct units),
        units (number of distinct units), duplicates (repeated lines with the
        same result), errors (list of messages; empty when every line is
        consistent), covered (sum of class sizes), expected (C(n, n/2)),
        complete (covered == expected and no error).
    """
    seen = {}
    errors = []
    duplicates = 0
    q = 0
    covered = 0
    halve = 2 if mode & 2 else 1
    for rec in records:
        r0 = rec["r0"]
        if r0 in seen:
            if seen[r0] != rec["walk_sum"]:
                errors.append("unit %x has two different sums" % r0)
            duplicates += 1
            continue
        seen[r0] = rec["walk_sum"]
        if r0 >> n or not is_balanced(r0, n):
            errors.append("unit %x is not a balanced row set" % r0)
            continue
        smallest, size, period = class_data(r0, n)
        if not smallest:
            errors.append("unit %x is not the smallest set of its class" % r0)
            continue
        if (size, period) != (rec["size"], rec["period"]):
            errors.append("unit %x: class size or period differs from the recomputed %d, %d" % (r0, size, period))
        if size % period or (rec["walk_sum"] * (size // period)) % halve:
            errors.append("unit %x: weight is not integral" % r0)
            continue
        contribution = rec["walk_sum"] * (size // period) // halve
        if contribution != rec["contribution"]:
            errors.append("unit %x: contribution differs from the recomputed one" % r0)
        q += contribution
        covered += size
    expected = comb(n, n // 2)
    return {
        "q": q,
        "units": len(seen),
        "duplicates": duplicates,
        "errors": errors,
        "covered": covered,
        "expected": expected,
        "complete": covered == expected and not errors,
    }
