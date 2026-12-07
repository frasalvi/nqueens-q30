#!/usr/bin/env python3
"""Reads the unit lines written by `necklace_fc <n> <mode> run ...`, checks
them with unit_classes.combine (every unit a class minimum, no conflicting
duplicates, all classes present) and prints Q(n) and the work totals.

Usage: aggregate_units.py <n> <mode> [--list <unit list>] <line file>...
Exit status 0 only when the unit set is complete and consistent.
"""

import sys

from unit_classes import combine


def read_checkpoints(paths, n, mode):
    """Parses unit lines.

    Args:
        paths: files of unit lines.
        n: board size the lines must carry.
        mode: mode flags the lines must carry.

    Returns:
        Tuple (records, invalid): the parsed unit lines as dicts, and the
        list of (path, line number) of lines that are not complete unit lines
        of this n and mode.
    """
    records, invalid = [], []
    for path in paths:
        with open(path) as handle:
            for number, line in enumerate(handle, 1):
                f = line.split()
                if not f or f[0].startswith("#"):
                    continue
                if len(f) != 16 or f[0] != "U" or f[15] != "ok" or not line.endswith("\n") or int(f[1]) != n or int(f[2]) != mode:
                    invalid.append((path, number))
                    continue
                records.append(
                    {
                        "r0": int(f[3], 16),
                        "k": int(f[4]),
                        "size": int(f[5]),
                        "period": int(f[6]),
                        "walk_sum": int(f[7]),
                        "contribution": int(f[8]),
                        "tables": int(f[9]),
                        "leaves": int(f[10]),
                        "steps": int(f[11]),
                        "redone": int(f[12]),
                        "seconds": float(f[13]) + float(f[14]),
                        "line": line,
                        "path": path,
                    }
                )
    return records, invalid


def main(argv):
    """Runs the aggregation.

    Args:
        argv: command line without the program name.

    Returns:
        Process exit status.
    """
    n, mode = int(argv[0]), int(argv[1])
    rest = argv[2:]
    unit_list = None
    if rest and rest[0] == "--list":
        unit_list, rest = rest[1], rest[2:]
    records, invalid = read_checkpoints(rest, n, mode)
    result = combine(records, n, mode)
    first = {}
    for rec in records:
        first.setdefault(rec["r0"], rec)
    distinct = list(first.values())
    print("files=%d unit lines=%d distinct units=%d duplicates=%d invalid lines=%d" % (len(rest), len(records), result["units"], result["duplicates"], len(invalid)))
    for path, number in invalid[:10]:
        print("  invalid line: %s:%d" % (path, number))
    for message in result["errors"][:20]:
        print("  ERROR: " + message)
    print("row sets covered=%d of %d" % (result["covered"], result["expected"]))
    print(
        "tables=%d leaves=%d steps=%d redone=%d seconds=%.1f"
        % tuple(sum(rec[key] for rec in distinct) for key in ("tables", "leaves", "steps", "redone", "seconds"))
    )
    if distinct:
        longest = max(distinct, key=lambda rec: rec["seconds"])
        print("longest unit: %x k=%d %.1f s" % (longest["r0"], longest["k"], longest["seconds"]))
    if unit_list:
        with open(unit_list) as handle:
            wanted = [int(line.split()[0], 16) for line in handle if line.strip() and not line.startswith("#")]
        missing = [(i, r0) for i, r0 in enumerate(wanted) if r0 not in first]
        extra = set(first) - set(wanted)
        print("against the unit list: %d listed, %d missing, %d not in the list" % (len(wanted), len(missing), len(extra)))
        for i, r0 in missing[:20]:
            print("  missing: index %d unit %x" % (i, r0))
    if result["complete"]:
        print("COMPLETE n=%d mode=%d Q=%d" % (n, mode, result["q"]))
        return 0
    print("INCOMPLETE or inconsistent: partial sum=%d (not Q)" % result["q"])
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
