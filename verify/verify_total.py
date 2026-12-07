#!/usr/bin/env python3
"""Re-adds a count from its unit lines without the code of the other reader: strict parsing, one line per unit, the
weight identity of every line, the unit set against a unit list made earlier on another machine, the class sizes
against C(n, n/2), the forced-zero class types, the residue modulo 8 and the totals by class type.

Usage: verify_total.py <n> <merged line file> <unit list> [<reference line file>...]
"""

import sys
from math import comb


def read_lines(path, n):
    """Parses unit lines strictly.

    Args:
        path: file of unit lines.
        n: board size every line must carry.

    Returns:
        List of dicts, one per line.

    Raises:
        SystemExit: on any line that is not a complete unit line of this n in mode 0.
    """
    out = []
    with open(path) as handle:
        for number, line in enumerate(handle, 1):
            f = line.split()
            if not f or f[0].startswith("#"):
                continue
            if len(f) != 16 or f[0] != "U" or f[15] != "ok" or not line.endswith("\n") or f[1] != str(n) or f[2] != "0":
                sys.exit(f"BAD LINE {path}:{number}: {line!r}")
            out.append(
                {
                    "r0": int(f[3], 16),
                    "k": int(f[4]),
                    "size": int(f[5]),
                    "period": int(f[6]),
                    "walk": int(f[7]),
                    "contrib": int(f[8]),
                    "tables": int(f[9]),
                    "leaves": int(f[10]),
                    "steps": int(f[11]),
                    "redone": int(f[12]),
                    "seconds": float(f[13]) + float(f[14]),
                }
            )
    return out


def read_list(path):
    """Reads a unit list.

    Args:
        path: file with lines "r0 k class_size period" (r0 in hex), comments with #.

    Returns:
        Dict r0 -> (k, size, period).
    """
    units = {}
    with open(path) as handle:
        for line in handle:
            f = line.split()
            if not f or f[0].startswith("#"):
                continue
            units[int(f[0], 16)] = (int(f[1]), int(f[2]), int(f[3]))
    return units


def main(argv):
    """Runs every check and prints a verdict.

    Args:
        argv: n, merged line file, unit list, optional reference line files.

    Returns:
        0 when every check passed, 1 otherwise.
    """
    n, lines_path, list_path, refs = int(argv[1]), argv[2], argv[3], argv[4:]
    half = n // 2
    recs = read_lines(lines_path, n)
    units = read_list(list_path)
    bad = []

    # one line per unit, and exactly the units of the list with the list's class data
    by_r0 = {}
    for r in recs:
        if r["r0"] in by_r0:
            bad.append(f"unit {r['r0']:x} has two lines")
        by_r0[r["r0"]] = r
    if set(by_r0) != set(units):
        bad.append(f"unit set differs from the list: {len(set(by_r0) - set(units))} extra, {len(set(units) - set(by_r0))} missing")
    wrong_class = sum(1 for r0, r in by_r0.items() if units.get(r0) != (r["k"], r["size"], r["period"]))
    if wrong_class:
        bad.append(f"{wrong_class} lines carry class data other than the list's")

    # the weight identity of every line, the class sizes, the rotation steps
    wrong_weight = sum(1 for r in recs if r["contrib"] * r["period"] != r["walk"] * r["size"])
    if wrong_weight:
        bad.append(f"{wrong_weight} lines with contribution != walk sum x size / period")
    sizes = sum(r["size"] for r in by_r0.values())
    if sizes != comb(n, half):
        bad.append(f"class sizes sum to {sizes}, not C({n},{half}) = {comb(n, half)}")
    steps = sum(r["period"] for r in by_r0.values())

    # totals by class type, forced zeros, counters
    total = sum(r["contrib"] for r in by_r0.values())
    by_type = {}
    for r in by_r0.values():
        t = min(r["k"], half - r["k"])
        e = by_type.setdefault(t, [0, 0, 0, 0, 0, 0.0, 0])
        e[0] += 1
        e[1] += r["contrib"]
        e[2] += r["leaves"]
        e[3] += r["steps"]
        e[4] += r["tables"]
        e[5] += r["seconds"]
        e[6] += 1 if r["walk"] == 0 else 0
    print("type | units | zero units | contribution | share | leaves | steps | tables | core-hours")
    for t in sorted(by_type, reverse=True):
        e = by_type[t]
        print(f"{t:4d} | {e[0]} | {e[6]} | {e[1]} | {e[1] / total:.6f} | {e[2]:.4e} | {e[3]:.4e} | {e[4]} | {e[5] / 3600:.1f}")
    redone = max(r["redone"] for r in recs)
    nonzero_units = sum(1 for r in by_r0.values() if r["walk"] != 0)
    odd_walks = sum(1 for r in by_r0.values() if r["walk"] % 2)
    not_mult8 = sum(1 for r in by_r0.values() if r["contrib"] % 8)
    print(f"lines {len(recs)}, units {len(by_r0)}, list {len(units)}, class sizes {sizes}, rotation steps {steps}")
    print(f"largest redone {redone}; units with a non-zero walk sum {nonzero_units}; odd walk sums {odd_walks}; contributions not 0 mod 8: {not_mult8}")
    print(f"largest walk sum {max(r['walk'] for r in recs)}; largest contribution {max(r['contrib'] for r in recs)}")
    print(f"leaves {sum(r['leaves'] for r in recs):.6e}, steps {sum(r['steps'] for r in recs):.6e}, tables {sum(r['tables'] for r in recs)}, core-hours {sum(r['seconds'] for r in recs) / 3600:.1f}")
    print(f"TOTAL {total}   mod 8 = {total % 8}   = {total:.6e}")
    if redone:
        bad.append(f"redone > 0 in {sum(1 for r in recs if r['redone'])} lines")

    # reference lines: walk sum and contribution of every common unit
    for ref in refs:
        common = differ = 0
        for r in read_lines(ref, n):
            mine = by_r0.get(r["r0"])
            if mine is None:
                continue
            common += 1
            if (mine["walk"], mine["contrib"]) != (r["walk"], r["contrib"]):
                differ += 1
        print(f"reference {ref.rsplit('/', 1)[-1]}: {common} common units, {differ} differ in walk sum or contribution")
        if differ:
            bad.append(f"{differ} units differ from {ref}")

    for b in bad:
        print("FAILED:", b)
    print("VERDICT:", "FAILED" if bad else "ALL CHECKS PASSED")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
