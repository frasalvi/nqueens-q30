# Q(30): the number of solutions of the 30-queens problem

**Q(30) = 337,398,182,595,093,939,472**

**Status: computed once.** Every one of the 1,297,879 work units was computed one time; 1,273 of them have a second, equal result from another program variant or machine. No second computation of the whole count exists yet.

## Method

For even n, queens on white squares attack only white squares along diagonals, so a solution is a pair of non-attacking placements, one on the white and one on the black squares, that use complementary rows and columns. This is the same colour decomposition published by S. Cherepanov (ColorSplit) and P. A. Webb (pnqueens):

    Q(n) = sum over (R, C) of W(R, C) * B(~R, ~C)

where W(R, C) counts the non-attacking placements on white squares that occupy exactly the rows R and columns C, and B does the same for black. Only row sets with as many even as odd rows contribute; there are C(30, 15) = 155,117,520 of them.

On top of it this program uses:

- **Translation sharing.** W and B depend only on the shape of (R, C) up to a shift, so the n cyclic rotations of a row set need n tables in all, not 2n.
- **Row classes.** The sum over C is unchanged when R is reversed or complemented. One row set per class under rotation, reversal and complement is walked: 1,297,879 classes for n = 30, the work units.
- **Transposition.** W(R, C) B(~R, ~C) is symmetric in R and C, so a unit joins only the column sets whose class is not below its row class, with weight 2 or 1.
- **A vector search.** The second half of every placement is enumerated by a forward-checking search that advances 32 states per AVX-512 vector (16 per AVX2 vector) and counts completions in 16-bit saturating lanes; a group with a saturated lane is repeated with 32-bit lanes (this never happened at n = 30).

The header comments of `src/necklace_fc.c` and `src/fc16.h` are the full description.

## Files

| file | content |
|---|---|
| `src/necklace_fc.c`, `src/fc16.h`, `src/v512.h` | the program |
| `Makefile` | its three builds: AVX2, AVX-512, and the AVX-512 form on an emulation of its instructions |
| `data/q30_unit_lines.ck.xz` | one line per unit, 1,297,879 lines, sorted by unit |
| `data/second_results.ck` | second results for 1,273 units |
| `data/q28_unit_lines.ck.xz` | the rehearsal: a whole Q(28) by the same binary, 361,270 lines |
| `verify/aggregate_units.py`, `verify/unit_classes.py` | reader: recomputes every unit's class from its name and adds the total |
| `verify/verify_total.py` | a second reader that shares no code with the first |

A unit line is

    U <n> <mode> <r0> <k> <class size> <period> <walk sum> <contribution> <tables> <leaves> <steps> <redone> <build s> <join s> ok

`r0` (hexadecimal) is the smallest row set of the class, `k` its number of even rows, `period` the length of its rotation orbit. The walk sum is the unit's result; contribution = walk sum x class size / period; Q(30) is the sum of the contributions. `leaves` and `steps` count the work done, `redone` the groups repeated with 32-bit lanes, the last two numbers are CPU seconds.

## Checking it

    make                                             # AVX2 form; "make necklace_fc_avx512" is the form of the count
    ./necklace_fc 16 0                               # Q(16) = 14772512 in a second
    xz -dk data/q30_unit_lines.ck.xz

    # the total, with class sizes that must add up to C(30, 15)
    python3 verify/aggregate_units.py 30 0 data/q30_unit_lines.ck

    # the same with the second reader, against a freshly made unit list and the second results
    ./necklace_fc 30 0 units > units.txt
    python3 verify/verify_total.py 30 data/q30_unit_lines.ck units.txt data/second_results.ck

    # the rehearsal: Q(28) from its own lines
    xz -dk data/q28_unit_lines.ck.xz
    python3 verify/aggregate_units.py 28 0 data/q28_unit_lines.ck

    # any one unit again: take "<r0> <k> <class size> <period>" from its line
    echo "6633333 7 60 30" > one.txt
    OMP_NUM_THREADS=1 ./necklace_fc 30 0 run one.txt 0 1 one.ck
    cat one.ck; xzgrep " 6633333 " data/q30_unit_lines.ck.xz

## What was checked

- Every unit is present exactly once, is the smallest row set of its class, and the class sizes add up to C(30, 15).
- Q(30) is 0 modulo 8, as the count of half-turn symmetric solutions requires.
- A solution of n = 30 has between 7 and 23 white queens, so the 3,818 units with fewer or more must be zero. They are.
- 651 units drawn at random in proportion to their cost were recomputed on another machine with AVX2 and an earlier variant of the search; 603 units with that variant on the cluster; 41 with the present program in its AVX2 form on the other machine; 19 more from the four cluster nodes that had the fewest. All equal. Every one of the 56 nodes of the count computed at least six of these units.
- The same binary counted Q(28) = 2,564,269,152,506,723,832, the published value, on the same cluster after the count (361,270 units, 2,626 core-hours, `data/q28_unit_lines.ck.xz`); the same program and scripts counted Q(26) = 22,317,699,616,364,044 before it.
- Independent estimate: 3.3731e20 by Monte Carlo (Zhang and Ma, Phys. Rev. E 79, 016703, 2009); the count is 0.03% above it.

## What was not checked

A single wrong unit among those computed once would pass every check above. Only a second computation of every unit, best by another program on other hardware, can exclude it.

## The run

1,297,879 units in 47,071 tasks, AVX-512 form (gcc 11.5.0), AMD EPYC 9654 nodes, 92,760 core-hours, 2026-11-30 to 2026-12-07. All 14,193 jobs ended normally; no task failed or was repeated for a fault.

The programs and this text were written by an AI model (Claude, by Anthropic). The author directed the work and ran the computation.

## References

- S. Cherepanov, *ColorSplit: Counting n-Queens Solutions by Splitting the Board into Colors*, Zenodo, 2026, doi:10.5281/zenodo.23901119; https://github.com/SergeyChere/colorsplit-nqueens (Q(28)).
- P. A. Webb, https://github.com/peterallenwebb/n-queens and https://github.com/peterallenwebb/pnqueens (Q(28), Q(29)).
- T. B. Preußer and M. R. Engelhardt, *Putting Queens in Carry Chains, No. 27*, J. Signal Processing Systems 88 (2017) (Q(27)).

## Licence

MIT, see `LICENSE`.
