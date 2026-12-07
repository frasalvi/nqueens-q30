/*
 *
 * Exact count of the n-queens solutions for even n = 2m (n <= 30) by colour splitting with translation sharing.
 *
 * Colour identity. A queen on a white cell ((row + column) even) and a queen on a black cell never share a diagonal,
 * so
 *
 *     Q(n) = sum over (R, C) of W(R, C) * B(~R, ~C),
 *
 * where W(R, C) (B(R, C)) counts the non-attacking placements on white (black) cells that occupy exactly the rows R
 * and the columns C, and ~ is the complement. Only row sets with as many even as odd rows contribute.
 *
 * Translation sharing. A placement shifted by (s, t) stays non-attacking, so W and B depend only on the coloured
 * shape of the key,
 *
 *     W(R, C) = w(R - min R, C - min C, (min R + min C) mod 2),
 *     B(R, C) = w(R - min R, C - min C, (min R + min C + 1) mod 2),
 *
 * where w(S, C0, p) counts placements on rows S and columns C0 (both containing 0) using cells with
 * (r + c) mod 2 = p. A shape table holds w(S, ., .) for one row shape S. Rotating R cyclically by one row changes
 * the shape of exactly one of R and ~R, so the n rotations of a row set need n shape tables in total instead of 2n,
 * and each table is only enumerated on keys that use row 0 and column 0 of the shape.
 *
 * Sub-boards. ra and rd are the even and the odd rows of a row shape S as m-bit masks, ca and cd the even and the odd
 * columns of a column shape. A placement of colour 0 is a part A on the sub-board of even rows and even columns (EE)
 * and a part D on the sub-board of odd rows and odd columns (OO), k queens each. A shape table is stored as
 * tab[rank(ca)][rank(cd)], rank being the index of a set among the sets of its size in ascending order. Only these
 * entries are computed:
 *
 *   pass E  ca contains column 0: shapes of colour p = 0;
 *   pass O  cd contains column m - 1 and the lowest column of ca is above the lowest column of cd: shapes of colour
 *           p = 1 and even width, seen through the column mirror c -> n - 1 - c.
 *
 * A shape of colour 1 and odd width w equals the colour-0 shape reflected in its own box (c -> w - c), which pass E
 * covers. A shape of even width w is mapped to a shape of the same colour by that reflection, so only the one with
 * the smaller first-part column set is enumerated: pass O drops the other D outright, and pass E restricts D to
 * "uses a column at or above the top column of A" (the shapes of odd width) by one seed per row of D.
 *
 * Row classes. J(R) = sum over C of W(R, C) B(~R, ~C) is invariant under R -> ~R and R -> reversed R, so only the
 * smallest row set of each class under rotation, reversal and complement is walked, over its rotations, and weighted
 * by the class size. A class is a work unit.
 *
 * Transposition. f(R, C) = W(R, C) B(~R, ~C) equals f(C, R). Let nu(X) be the smallest code of the 4n images of X
 * under rotation, reversal and complement, where the code of X is (even half << m) | odd half. Summing f over a row
 * class and a column class is symmetric in the two classes, so a walk only adds the C with nu(C) >= nu(R), with
 * weight 2 when larger. The leading half of nu(X) is min(mu(even half), mu(odd half)), mu being the same minimum
 * over the 4m images of an m-bit mask; a first part whose column set has mu below the leading half of nu(R) is not
 * enumerated.
 *
 * Search. A pass lists the placements of its first part (A in pass E, D in pass O), groups them by column set and
 * searches the second part of each with the FC16 kernel (fc16.h), which takes, for every seed, the columns each
 * second-part row may use. The completions of a group are counted by the column set of the second part in 16-bit
 * saturating lanes; a group in which a lane reached its limit is repeated with 32-bit lanes.
 *
 * Seed role. Normally the part that holds the lowest column of the shape is listed and the other part is searched.
 * Where the table leaves the role free (the shapes of odd width: lowest column in A, highest in D) it can be
 * exchanged: pass O then seeds every D that holds column m - 1 and searches A without restriction (D not above its
 * reflection) or A reaching a column at or below the lowest column of D (D above its reflection); pass E keeps only
 * A not above its reflection and searches the D below the top column of A. The role is chosen per table, exchanged
 * when that lists fewer first parts: tables with fewer than 10 queens per part count the first parts of both roles
 * in full, tables with 10 count one piece in 8 (a piece being a pair of queens on the first two rows), larger tables
 * keep the normal role. The entries the join reads are the same in both roles; the others, and so the counters
 * "leaves" and "steps", differ. Modes 1 and 4 always use the normal role.
 *
 * Environment (the sums never depend on these; the counters "steps" and "redone" may):
 *   FC_ORDER    row order of an FC16 search: 1 (default) rows with the fewest allowed cells over a sample of the
 *               seeds first, ties centre-out; 0 centre-out; 2 ascending.
 *   SPLIT_K     tables with at least this many queens per part (default 10) list their first part in pieces, one
 *               per pair of queens on its first two rows, to bound the memory of the list. 0: every table; 99: none.
 *   SPLIT_CAP   pieces are collected and searched together as one batch once they hold this many placements
 *               (default 12000000, about 0.4 GB); 0: every piece alone.
 *   LANE16      1 (default) 16-bit saturating lanes first; 0: 32-bit lanes only.
 *   LANE16_SAT  value at which a 16-bit lane counts as saturated (default 65535); a small value forces the 32-bit
 *               path, for testing it.
 *
 * Times are thread CPU seconds. "leaves" are completed placements, "steps" are FC16 steps (one state taking one
 * cell).
 *
 * Usage: necklace_fc <n> [mode]
 *            the whole count on all cores. mode is a sum of flags, default 0:
 *            1: no column sharing (pass E lists every A); 2: no transposition; 4: no reflection of even-width
 *            shapes. Every mode gives Q(n).
 *        necklace_fc <n> <mode> single <k> <ra_rank> <rd_rank>
 *            one row set, given by the ranks of its even and odd halves among the k-subsets of m rows: builds its
 *            two shape tables and prints J(R). With mode 2 this is the number of solutions whose white queens
 *            occupy exactly these rows.
 *        necklace_fc <n> <mode> units
 *            prints the list of work units, one row class per line: "<r0 hex> <k> <class size> <rotation period>",
 *            ascending r0, r0 the smallest row set of the class and k its number of even rows. Q(n) is the sum over
 *            the units of walk sum * class size / period (halved in mode 2).
 *        necklace_fc <n> <mode> run <unit list> <first> <last> <output file>
 *            walks the units on lines first .. last - 1 (from 0, comment lines not counted) of a unit list, one
 *            thread, and appends one line per finished unit to the output file:
 *            "U <n> <mode> <r0 hex> <k> <class size> <period> <walk sum> <contribution> <tables> <leaves> <steps>
 *            <redone> <build s> <join s> ok". Units already in the file are skipped, so an interrupted run is
 *            simply started again. A unit depends on nothing but its r0.
 */
#include <immintrin.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "fc16.h"

/* Seed role of the table being built (0: normal, 1: exchanged); role_auto: the role is chosen per table. */
static int swapx, role_auto;
#pragma omp threadprivate(swapx)
/* Class of every column set in the first-part list of each role, see get_table. */
static uint8_t role_cls[2][1 << 16];
#pragma omp threadprivate(role_cls)
/* Rule of the choice by queens per part: full count below role_sample_k, one piece in role_stride from there on,
 * the normal role without a count from role_keep_k on. */
static int role_sample_k = 10, role_stride = 8, role_keep_k = 11;

typedef unsigned __int128 u128;

/**
 * Returns the CPU time consumed by the calling thread.
 *
 * Returns:
 *   Seconds of thread CPU time.
 */
static double cpu_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

typedef struct {
    uint16_t cols;
    uint32_t dm, sm;
} cfg_t;

typedef struct {
    cfg_t *v;
    size_t len, cap;
} vec_t;

/**
 * Sets the capacity of a list of placements, keeping its contents.
 *
 * Args:
 *   out: list.
 *   cap: new capacity in placements, at least out->len.
 */
static void vec_reserve(vec_t *out, size_t cap) {
    out->v = realloc(out->v, cap * sizeof(cfg_t));
    out->cap = cap;
}

static int m;
static uint32_t full;
static uint16_t *rk, *mirt;
static uint64_t binom[32][32];

/**
 * Appends a configuration to a growable list.
 *
 * Args:
 *   out: destination list.
 *   c: configuration to append.
 */
static void vec_push(vec_t *out, cfg_t c) {
    if (out->len == out->cap) vec_reserve(out, out->cap ? 2 * out->cap : 1024);
    out->v[out->len++] = c;
}

/**
 * Lists the non-attacking placements of one queen per given row on a sub-board.
 *
 * Args:
 *   rows: row indices, ascending.
 *   k: number of rows.
 *   t: index of the next row to fill.
 *   soff: 0 for the EE sub-board, 1 for the OO sub-board (antidiagonal offset).
 *   cols: columns used so far.
 *   dm: occupied diagonals, bit (j - i + m - 1).
 *   sm: occupied antidiagonals, bit (i + j + soff).
 *   keep: NULL, or a table indexed by column set; placements whose column set has a zero entry are not listed.
 *   out: list receiving the placements, in the order of the search.
 */
static void gen(const int *rows, int k, int t, int soff, uint32_t cols, uint32_t dm, uint32_t sm, const uint8_t *keep,
                vec_t *out) {
    if (t == k) {
        if (!keep || keep[cols]) vec_push(out, (cfg_t){(uint16_t)cols, dm, sm});
        return;
    }
    int i = rows[t];
    uint32_t freeb = full & ~(cols | (dm >> (m - 1 - i)) | (sm >> (i + soff)));
    if (t == k - 1) {
        // last row: no further call
        while (freeb) {
            uint32_t b = freeb & -freeb;
            freeb ^= b;
            if (!keep || keep[cols | b])
                vec_push(out, (cfg_t){(uint16_t)(cols | b), dm | (b << (m - 1 - i)), sm | (b << (i + soff))});
        }
        return;
    }
    while (freeb) {
        uint32_t b = freeb & -freeb;
        freeb ^= b;
        gen(rows, k, t + 1, soff, cols | b, dm | (b << (m - 1 - i)), sm | (b << (i + soff)), keep, out);
    }
}

/**
 * Counts the placements that gen would visit, by the class of their column set.
 *
 * Args:
 *   rows: row indices, ascending.
 *   k: number of rows, at least 1.
 *   t: index of the next row to fill.
 *   soff: 0 for the EE sub-board, 1 for the OO sub-board.
 *   cols: columns used so far.
 *   dm: occupied diagonals.
 *   sm: occupied antidiagonals.
 *   cls: class (0..2) of every column set.
 *   cnt: three counters, one per class.
 */
static void gen_count(const int *rows, int k, int t, int soff, uint32_t cols, uint32_t dm, uint32_t sm, const uint8_t *cls,
                      uint64_t *cnt) {
    int i = rows[t];
    uint32_t freeb = full & ~(cols | (dm >> (m - 1 - i)) | (sm >> (i + soff)));
    if (t == k - 1) {
        for (; freeb; freeb &= freeb - 1) cnt[cls[cols | (freeb & -freeb)]]++;
        return;
    }
    for (; freeb; freeb &= freeb - 1) {
        uint32_t b = freeb & -freeb;
        gen_count(rows, k, t + 1, soff, cols | b, dm | (b << (m - 1 - i)), sm | (b << (i + soff)), cls, cnt);
    }
}

/**
 * Counts, by class, the placements of gen in one of every `stride` pieces (a piece is a pair of queens on the first
 * two rows, numbered in the order of the search).
 *
 * Args:
 *   rows: row indices, ascending.
 *   k: number of rows, at least 3.
 *   soff: 0 for the EE sub-board, 1 for the OO sub-board.
 *   stride: one piece in this many is counted (pieces 0, stride, 2 * stride, ...).
 *   cls: class (0..2) of every column set.
 *   cnt: three counters, one per class.
 */
static void gen_count_sample(const int *rows, int k, int soff, int stride, const uint8_t *cls, uint64_t *cnt) {
    int i0 = rows[0], i1 = rows[1], piece = 0;
    for (uint32_t f0 = full; f0; f0 &= f0 - 1) {
        uint32_t b0 = f0 & -f0, dm0 = b0 << (m - 1 - i0), sm0 = b0 << (i0 + soff);
        for (uint32_t f1 = full & ~(b0 | (dm0 >> (m - 1 - i1)) | (sm0 >> (i1 + soff))); f1; f1 &= f1 - 1) {
            uint32_t b1 = f1 & -f1;
            if (piece++ % stride) continue;
            gen_count(rows, k, 2, soff, b0 | b1, dm0 | (b1 << (m - 1 - i1)), sm0 | (b1 << (i1 + soff)), cls, cnt);
        }
    }
}

/* Column sets of the first part that a pass lists (see half_table). */
static uint8_t gen_keep[1 << 16];
#pragma omp threadprivate(gen_keep)

static uint64_t stat_leaves1, stat_steps, stat_redo;
#pragma omp threadprivate(stat_leaves1, stat_steps, stat_redo)
#define STAT1(x) (stat_leaves1 += (x))

#define LANES 16
#define MAXR 16

static __m256i bits_lo, bits_hi;

/**
 * Expands a 16-bit mask into two vectors of 32-bit lanes, all-ones where set.
 *
 * Args:
 *   f: mask of selected lanes.
 *   lo: receives lanes 0..7.
 *   hi: receives lanes 8..15.
 */
static inline __attribute__((always_inline)) void lane_masks(uint32_t f, __m256i *lo, __m256i *hi) {
    __m256i v = _mm256_set1_epi32((int)f);
    *lo = _mm256_cmpeq_epi32(_mm256_and_si256(v, bits_lo), bits_lo);
    *hi = _mm256_cmpeq_epi32(_mm256_and_si256(v, bits_hi), bits_hi);
}

static __m256i bits16;
static int fc_order = 1, lane16 = 1;
static uint32_t lane16_sat = 65535;

/* Leaf states are handled in blocks of LEAF_BLOCK: the ranks of a block are looked up before its lane blocks are
 * updated, so that an update never waits for the rank lookup of an earlier one. */
#define LEAF_BLOCK 16

/**
 * Counts the allowed cells of a batch of leaf states, i.e. the completed placements.
 *
 * Args:
 *   last: allowed cells of the last row of each state.
 *   n: number of states.
 *
 * Returns:
 *   The total number of set bits.
 */
static inline uint64_t count_cells(const uint16_t *last, uint32_t n) {
    uint64_t s = 0;
    uint32_t q = 0;
    for (; q + 4 <= n; q += 4) {
        uint64_t w;
        memcpy(&w, last + q, sizeof(w));
        s += (uint64_t)__builtin_popcountll(w);
    }
    for (; q < n; q++) s += (uint64_t)__builtin_popcount(last[q]);
    return s;
}

/* Context of the FC16 leaf handlers of one column-set group. */
typedef struct {
    uint32_t *lanes;
    uint16_t *lanes16;
} leaf_t;

/**
 * FC16 leaf handler: adds one per completion to the 16-bit lane blocks, saturating.
 *
 * Args:
 *   ctx: leaf_t with the 16-bit lane blocks.
 *   cols: columns used by each state.
 *   last: allowed cells of the last row of each state.
 *   n: number of states.
 */
static void leaf_count_lanes16(void *ctx, const uint16_t *cols, const uint16_t *last, uint32_t n) {
    leaf_t *lc = ctx;
    const __m256i one = _mm256_set1_epi16(1);
    uint16_t idx[LEAF_BLOCK];
    for (uint32_t q0 = 0; q0 < n; q0 += LEAF_BLOCK) {
        uint32_t nq = n - q0 < LEAF_BLOCK ? n - q0 : LEAF_BLOCK;
        for (uint32_t q = 0; q < nq; q++) {
            idx[q] = rk[cols[q0 + q]];
        }
#if FC_W == 32
        // the allowed cells of the last row are the lane mask of the add
        for (uint32_t q = 0; q < nq; q++) {
            __m256i *p = (__m256i *)(lc->lanes16 + (size_t)LANES * idx[q]);
            _mm256_store_si256(p, v256_mask_adds16(_mm256_load_si256(p), last[q0 + q], one));
        }
#else
        for (uint32_t q = 0; q < nq; q++) {
            uint32_t f = last[q0 + q];
            __m256i inc = _mm256_min_epu16(_mm256_and_si256(_mm256_set1_epi16((short)f), bits16), one);
            __m256i *p = (__m256i *)(lc->lanes16 + (size_t)LANES * idx[q]);
            _mm256_store_si256(p, _mm256_adds_epu16(_mm256_load_si256(p), inc));
        }
#endif
    }
    STAT1(count_cells(last, n));
}


/**
 * FC16 leaf handler: adds one per completion to the 32-bit lane blocks.
 *
 * Args:
 *   ctx: leaf_t with the lane blocks.
 *   cols: columns used by each state.
 *   last: allowed cells of the last row of each state.
 *   n: number of states.
 */
static void leaf_count_lanes(void *ctx, const uint16_t *cols, const uint16_t *last, uint32_t n) {
    leaf_t *lc = ctx;
    for (uint32_t q = 0; q < n; q++) {
        __m256i lo, hi;
        lane_masks(last[q], &lo, &hi);
        STAT1(__builtin_popcount(last[q]));
        uint32_t *p = lc->lanes + (size_t)LANES * rk[cols[q]];
        _mm256_store_si256((__m256i *)p, _mm256_sub_epi32(_mm256_load_si256((__m256i *)p), lo));
        _mm256_store_si256((__m256i *)(p + 8), _mm256_sub_epi32(_mm256_load_si256((__m256i *)(p + 8)), hi));
    }
}

/**
 * Chooses the fill order of the rows of a second part and prepares its seed shifts.
 *
 * Any order gives the same counts; the choice only affects the number of steps.
 *
 * Args:
 *   k: number of rows.
 *   rows: row indices, ascending.
 *   soff: antidiagonal offset of the second part against the first (1 when the second part is D).
 *   seeds: first-part placements that will be used as seeds.
 *   nseeds: number of seeds.
 *   pos: receives the row indices in fill order.
 *   shd: receives the diagonal shift of each row, in fill order.
 *   shs: receives the antidiagonal shift of each row, in fill order.
 */
static void choose_order(int k, const int *rows, int soff, const cfg_t *seeds, size_t nseeds, int *pos, uint8_t *shd,
                         uint8_t *shs) {
    int ord[MAXR];
    uint64_t load[MAXR] = {0}, key[MAXR];
    // allowed cells per row over a sample of the seeds
    size_t stride = nseeds / 8192 + 1;
    if (fc_order == 1)
        for (size_t q = 0; q < nseeds; q += stride)
            for (int v = 0; v < k; v++)
                load[v] += (uint64_t)__builtin_popcount(full & ~((seeds[q].dm >> (m - 1 - rows[v])) |
                                                                 (seeds[q].sm >> (rows[v] + soff))));
    for (int v = 0; v < k; v++) {
        uint64_t centre = fc_order == 2 ? 0 : (uint64_t)abs(2 * rows[v] - (m - 1));
        ord[v] = v;
        key[v] = (load[v] << 16) | (centre << 8) | (uint64_t)v;
    }
    for (int a = 1; a < k; a++) {
        int x = ord[a], b = a - 1;
        while (b >= 0 && key[ord[b]] > key[x]) {
            ord[b + 1] = ord[b];
            b--;
        }
        ord[b + 1] = x;
    }
    for (int v = 0; v < k; v++) {
        pos[v] = rows[ord[v]];
        shd[v] = (uint8_t)(m - 1 - pos[v]);
        shs[v] = (uint8_t)(pos[v] + soff);
    }
}

/**
 * Adds one first-part placement as a seed of an FC16 search.
 *
 * Args:
 *   S: enumeration context.
 *   shd: diagonal shift of each row, in fill order.
 *   shs: antidiagonal shift of each row, in fill order.
 *   dm: diagonals occupied by the first part.
 *   sm: antidiagonals occupied by the first part.
 *   allow: for every row, in fill order, the columns it may use.
 */
static inline void seed_fc(fc16_t *S, const uint8_t *shd, const uint8_t *shs, uint32_t dm, uint32_t sm,
                           const uint32_t *allow) {
    uint16_t a[MAXR];
    for (int v = 0; v < S->k; v++) a[v] = (uint16_t)(allow[v] & ~((dm >> shd[v]) | (sm >> shs[v])));
    fc16_seed(S, 0, a);
}

/**
 * Expands a row mask into an ascending list of row indices.
 *
 * Args:
 *   mask: set of rows.
 *   rows: output array.
 *
 * Returns:
 *   The number of rows written.
 */
static int mask_rows(uint32_t mask, int *rows) {
    int k = 0;
    for (int i = 0; i < m; i++)
        if (mask >> i & 1) rows[k++] = i;
    return k;
}

/**
 * Sorts a list of placements by the rank of their column set.
 *
 * Args:
 *   in: placements to sort.
 *   out: receives the sorted placements (resized as needed).
 *   bucket: scratch array of at least nc + 1 entries.
 *   nc: number of distinct column sets.
 */
static void sort_by_cols(const vec_t *in, vec_t *out, size_t *bucket, size_t nc) {
    if (out->cap < in->len) {
        out->len = 0;
        vec_reserve(out, in->len);
    }
    out->len = in->len;
    memset(bucket, 0, (nc + 1) * sizeof(size_t));
    for (size_t q = 0; q < in->len; q++) bucket[rk[in->v[q].cols] + 1]++;
    for (size_t x = 0; x < nc; x++) bucket[x + 1] += bucket[x];
    for (size_t q = 0; q < in->len; q++) out->v[bucket[rk[in->v[q].cols]]++] = in->v[q];
}

#define NCACHE 4
#define EVEN 0x55555555u
#define ODD 0xAAAAAAAAu

typedef struct {
    uint32_t shape;
    size_t nc;
    uint32_t *tab;
    uint64_t stamp;
    int pinned;
} table_t;

typedef struct {
    uint32_t *lanes;
    uint16_t *lanes16;
    vec_t list, sorted;
    size_t *bucket;
    fc16_t *fc;
    table_t cache[NCACHE];
    uint64_t clock, built, leaves_k[32], first_k[32];
    uint32_t astar;
    double t_build, t_join;
} scratch_t;

static int nn, mode;
static uint32_t fulln;
static uint16_t *byrank[32], *mu;
static uint8_t (*minim)[4], *nmin;

/**
 * Searches the second part for the first-part placements in sc->list and adds the counts to a shape table.
 *
 * The list is grouped by column set; for every first-part placement all compatible second-part placements are
 * counted by column set. The list may be the whole first part of a pass or one batch of it (see half_table).
 *
 * Args:
 *   sc: scratch memory; sc->list holds the first-part placements.
 *   tb: table to fill.
 *   k: queens per part.
 *   rows_second: rows of the second part.
 *   first_is_d: 0 when the first part is A (pass E), 1 when it is D (pass O).
 *   add: 0 when the list is the whole first part of the pass (entries are written), 1 when it is one batch of it
 *        (counts are added to the entries, which the caller has cleared).
 */
static void pass_groups(scratch_t *sc, table_t *tb, int k, const int *rows_second, int first_is_d, int add) {
    size_t nc = tb->nc, nc6 = binom[m][k - 1];
    const uint16_t *masks = byrank[k];
    uint8_t shd[32], shs[32];

    sc->first_k[k] += sc->list.len;
    sort_by_cols(&sc->list, &sc->sorted, sc->bucket, nc);

    // second part: A is attacked through sm >> i, D through sm >> (i + 1)
    const cfg_t *fl = sc->sorted.v;
    size_t nf = sc->sorted.len;
    fc16_t *fc = sc->fc;
    leaf_t lc = {sc->lanes, sc->lanes16};
    uint64_t steps0 = fc->steps;
    int pos[MAXR];
    choose_order(k, rows_second, first_is_d ? 0 : 1, fl, nf, pos, shd, shs);
    fc16_setup(fc, k, pos, leaf_count_lanes16, &lc);
    for (size_t q = 0; q < nf;) {
        uint32_t c1 = fl[q].cols;
        size_t q1 = q;
        while (q1 < nf && fl[q1].cols == c1) q1++;
        // pass O: part A may only use columns above the lowest column of D
        uint32_t allow = first_is_d && !swapx ? full & ~((2u << __builtin_ctz(c1)) - 1) : full, av[MAXR];
        if (!allow) {
            q = q1;
            continue;
        }
        // pass E, A above its own reflection: only D reaching the top column of A (shapes of odd width)
        int top = 31 - __builtin_clz(c1);
        int must = !first_is_d && !(mode & 5) && c1 > (uint32_t)(mirt[c1] >> (m - 1 - top));
        uint32_t high = full & ~((1u << top) - 1);
        if (swapx && first_is_d) {
            // exchanged roles, pass O: A anywhere; D above its reflection only gives shapes of odd width, in
            // which A reaches a column at or below the lowest column of D
            allow = full;
            must = c1 > (uint32_t)mirt[c1] << __builtin_ctz(c1);
            high = (2u << __builtin_ctz(c1)) - 1;
        } else if (swapx) {
            // exchanged roles, pass E: only the shapes of even width, D below the top column of A
            allow = full & ((1u << top) - 1);
            must = 0;
            if (!allow) {
                q = q1;
                continue;
            }
        }
        // 16-bit saturating lanes first; a lane at the limit may have overflowed, then the group is repeated
        for (int narrow = lane16;; narrow = 0) {
            uint64_t leaves0 = stat_leaves1, fsteps0 = fc->steps;
            uint32_t sat = 0;
            if (narrow)
                memset(sc->lanes16, 0, nc6 * LANES * sizeof(uint16_t));
            else
                memset(sc->lanes, 0, nc6 * LANES * sizeof(uint32_t));
            fc->leaf = narrow ? leaf_count_lanes16 : leaf_count_lanes;
            for (int t = 0; t < k; t++) av[t] = allow;
            for (size_t qq = q; qq < q1; qq++) {
                if (!must) {
                    seed_fc(fc, shd, shs, fl[qq].dm, fl[qq].sm, av);
                    continue;
                }
                // seed t: rows filled before t stay below the top column, row t is at or above it. The masks
                // are built once per first part; seeds with an empty row are skipped here, not in the kernel.
                uint16_t a[MAXR];
                uint32_t dm = fl[qq].dm, sm = fl[qq].sm, live = 1;
                for (int v = 0; v < k; v++) {
                    a[v] = (uint16_t)(full & ~((dm >> shd[v]) | (sm >> shs[v])));
                    live &= a[v] != 0;
                }
                for (int t = 0; live && t < k; t++) {
                    uint16_t x = a[t];
                    a[t] = (uint16_t)(x & high);
                    if (a[t]) fc16_seed(fc, 0, a);
                    a[t] = (uint16_t)(x & ~high);
                    live = a[t] != 0;
                }
            }
            fc16_flush(fc);
            // a piece adds to the entries, so the counts of a group that will be repeated are taken out again
            for (int undo = 0; undo < 2; undo++) {
                for (size_t y = 0; y < nc; y++) {
                    uint32_t c2 = masks[y], v = 0;
                    if (c2 & ~allow) continue;
                    for (uint32_t r = c2; r; r &= r - 1) {
                        uint32_t b = r & -r;
                        size_t e = (size_t)LANES * rk[c2 ^ b] + (unsigned)__builtin_ctz(b);
                        uint32_t l = narrow ? sc->lanes16[e] : sc->lanes[e];
                        sat |= narrow && l >= lane16_sat;
                        v += l;
                    }
                    size_t e = first_is_d ? y * nc + rk[c1] : (size_t)rk[c1] * nc + y;
                    if (swapx && first_is_d) {
                        // A reaching the lowest column of D or below: the shape of odd width, stored where
                        // pass E would put it (both column sets moved down until A holds column 0)
                        int s = __builtin_ctz(c2);
                        if (s <= __builtin_ctz(c1))
                            e = (size_t)rk[c2 >> s] * nc + rk[c1 >> s];
                        else if (must)
                            continue;
                    }
                    tb->tab[e] = !add ? v : undo ? tb->tab[e] - v : tb->tab[e] + v;
                }
                if (!(add && sat)) break;
            }
            if (!sat) break;
            stat_leaves1 = leaves0;
            fc->steps = fsteps0;
            stat_redo++;
        }
        q = q1;
    }
    stat_steps += fc->steps - steps0;
}

/* Tables with at least this many queens per part list their first part in pieces (SPLIT_K). */
static int split_k = 10;
/* Pieces are searched together once they hold this many placements (SPLIT_CAP). */
static size_t split_cap = 12000000;

/**
 * Enumerates one half of a shape table.
 *
 * The first part is listed and grouped by column set; for every first-part
 * placement all compatible second-part placements are counted by column set.
 * With k >= split_k (and k >= 3) the first part is listed in pieces, one per
 * choice of the queens of its first two rows; the pieces are collected into
 * batches of at least split_cap placements, so that the list in memory is one
 * batch; every batch adds its counts to the same table entries.
 *
 * Args:
 *   sc: scratch memory.
 *   tb: table to fill; the entries of this pass are zero on entry.
 *   k: queens per part.
 *   rows_first: rows of the first part.
 *   rows_second: rows of the second part.
 *   first_is_d: 0 when the first part is A (pass E), 1 when it is D (pass O).
 */
static void half_table(scratch_t *sc, table_t *tb, int k, const int *rows_first, const int *rows_second, int first_is_d) {
    size_t nc = tb->nc;
    const uint16_t *masks = byrank[k];

    // first part, restricted to the column sets this pass is responsible for
    for (size_t y = 0; y < nc; y++) {
        uint32_t c = masks[y];
        int keep = first_is_d ? (int)(c >> (m - 1) & 1) : ((mode & 1) || (c & 1));
        keep &= mu[c] >= sc->astar;
        // pass O, even width: keep the D whose column set is not above its reflection in the shape's box
        if (first_is_d && !(mode & 4) && !swapx) keep &= c <= (uint32_t)mirt[c] << __builtin_ctz(c);
        // exchanged roles, pass E: only A not above its reflection in its own box
        if (!first_is_d && swapx) keep &= c <= (uint32_t)(mirt[c] >> (m - 1 - (31 - __builtin_clz(c))));
        gen_keep[c] = (uint8_t)keep;
    }
    if (k < split_k || k < 3) {
        sc->list.len = 0;
        gen(rows_first, k, 0, first_is_d, 0, 0, 0, gen_keep, &sc->list);
        pass_groups(sc, tb, k, rows_second, first_is_d, 0);
        return;
    }
    // one piece per pair of queens on the first two rows (same cells and masks as gen)
    int i0 = rows_first[0], i1 = rows_first[1];
    sc->list.len = 0;
    for (uint32_t f0 = full; f0; f0 &= f0 - 1) {
        uint32_t b0 = f0 & -f0, dm0 = b0 << (m - 1 - i0), sm0 = b0 << (i0 + first_is_d);
        for (uint32_t f1 = full & ~(b0 | (dm0 >> (m - 1 - i1)) | (sm0 >> (i1 + first_is_d))); f1; f1 &= f1 - 1) {
            uint32_t b1 = f1 & -f1;
            gen(rows_first, k, 2, first_is_d, b0 | b1, dm0 | (b1 << (m - 1 - i1)), sm0 | (b1 << (i1 + first_is_d)),
                gen_keep, &sc->list);
            // a batch is full: search it and start the next one
            if (sc->list.len && sc->list.len >= split_cap) {
                pass_groups(sc, tb, k, rows_second, first_is_d, 1);
                sc->list.len = 0;
            }
        }
    }
    if (sc->list.len) pass_groups(sc, tb, k, rows_second, first_is_d, 1);
}

/**
 * Returns the table of a row shape, building it if it is not cached.
 *
 * Args:
 *   sc: scratch memory holding the cache.
 *   shape: row shape as an n-bit mask with bit 0 set.
 *
 * Returns:
 *   The shape table.
 */
static const table_t *get_table(scratch_t *sc, uint32_t shape) {
    table_t *tb = NULL;
    for (int i = 0; i < NCACHE; i++) {
        if (sc->cache[i].stamp && sc->cache[i].shape == shape) {
            sc->cache[i].stamp = ++sc->clock;
            return &sc->cache[i];
        }
        // the two tables of the first step of a walk stay until the walk ends
        if (!sc->cache[i].pinned && (!tb || sc->cache[i].stamp < tb->stamp)) tb = &sc->cache[i];
    }
    double t0 = cpu_now();
    int rows_a[32], rows_d[32];
    uint32_t ra = _pext_u32(shape, EVEN), rd = _pext_u32(shape, ODD);
    int k = mask_rows(ra, rows_a);
    mask_rows(rd, rows_d);
    tb->shape = shape;
    tb->stamp = ++sc->clock;
    tb->nc = binom[m][k];
    memset(tb->tab, 0, tb->nc * tb->nc * sizeof(uint32_t));
    uint64_t l0 = stat_leaves1;
    swapx = 0;
    if (role_auto && k < role_keep_k) {
        // class 1: listed in both roles; class 2: listed only when its part seeds the shapes of odd width
        uint64_t cnt[2][3] = {{0, 0, 0}, {0, 0, 0}};
        for (size_t y = 0; y < tb->nc; y++) {
            uint32_t c = byrank[k][y];
            int ok = mu[c] >= sc->astar;
            role_cls[0][c] = !(ok && (c & 1)) ? 0 : c <= (uint32_t)(mirt[c] >> (m - 1 - (31 - __builtin_clz(c)))) ? 1 : 2;
            role_cls[1][c] = !(ok && (c >> (m - 1) & 1)) ? 0 : c <= (uint32_t)mirt[c] << __builtin_ctz(c) ? 1 : 2;
        }
        if (k < role_sample_k || role_stride <= 1 || k < 3) {
            gen_count(rows_a, k, 0, 0, 0, 0, 0, role_cls[0], cnt[0]);
            gen_count(rows_d, k, 0, 1, 0, 0, 0, role_cls[1], cnt[1]);
        } else {
            gen_count_sample(rows_a, k, 0, role_stride, role_cls[0], cnt[0]);
            gen_count_sample(rows_d, k, 1, role_stride, role_cls[1], cnt[1]);
        }
        swapx = cnt[1][2] < cnt[0][2];
    }
    half_table(sc, tb, k, rows_a, rows_d, 0);
    if (!(mode & 1)) half_table(sc, tb, k, rows_d, rows_a, 1);
    sc->leaves_k[k] += stat_leaves1 - l0;
    sc->built++;
    sc->t_build += cpu_now() - t0;
    return tb;
}

/**
 * Looks up w(S, C0, p) in the table of row shape S.
 *
 * Args:
 *   t: table of the row shape.
 *   p: colour of the shape's cells, (r + c) mod 2.
 *   c0: column shape as an n-bit mask with bit 0 set.
 *
 * Returns:
 *   The number of placements with this coloured shape.
 */
static inline uint32_t val(const table_t *t, int p, uint32_t c0) {
    uint32_t ce = _pext_u32(c0, EVEN), co = _pext_u32(c0, ODD), ca, cd;
    int je = 31 - __builtin_clz(ce), jo = co ? 31 - __builtin_clz(co) : -1;
    if (p && je > jo) {
        // colour 1, even width: board mirror, then the smaller of the entry and its reflection in the box
        ca = mirt[co];
        cd = mirt[ce];
        int low = m - 1 - je;
        if (!(mode & 4) && cd > ce << low) {
            cd = ce << low;
            ca = co << (low + 1);
        }
        return t->tab[(size_t)rk[ca] * t->nc + rk[cd]];
    }
    if (p) {
        // colour 1, odd width: reflection inside the shape's own box gives a colour-0 shape of odd width
        int sh = m - 1 - jo;
        ca = mirt[co] >> sh;
        cd = mirt[ce] >> sh;
        return t->tab[(size_t)rk[ca] * t->nc + rk[cd]];
    }
    ca = ce;
    cd = co;
    if (!(mode & 5) && je > jo) {
        // colour 0, even width: the smaller of the entry and its reflection in the box
        uint32_t r = (uint32_t)(mirt[ca] >> (m - 1 - je));
        if (ca > r) {
            ca = r;
            cd = (uint32_t)(mirt[cd] >> (m - je));
        }
    }
    return t->tab[(size_t)rk[ca] * t->nc + rk[cd]];
}

static uint32_t revn(uint32_t x);
static inline uint32_t rot1(uint32_t x);

/**
 * Class code of an n-bit set under rotation, reversal and complement.
 *
 * Args:
 *   x: n-bit mask.
 *
 * Returns:
 *   The smallest value of (even half << m) | odd half over the 4n images of x.
 */
static uint32_t nu(uint32_t x) {
    uint32_t base[4] = {x, revn(x), fulln ^ x, fulln ^ revn(x)}, best = 0xFFFFFFFFu;
    for (int b = 0; b < 4; b++) {
        uint32_t y = base[b];
        for (int j = 0; j < nn; j++, y = rot1(y)) {
            uint32_t code = _pext_u32(y, EVEN) << m | _pext_u32(y, ODD);
            best = code < best ? code : best;
        }
    }
    return best;
}

/**
 * Applies a stored minimiser of one half to the other half of a set.
 *
 * A minimiser g = (t, mirrored, complemented) of an m-bit mask x satisfies
 * g(x) = mu(x). It comes from an n-bit image of the set that has g(x) as its
 * even half; the function returns the odd half of that image.
 *
 * Args:
 *   g: packed minimiser: rotation t in bits 0..4, bit 5 mirrored, bit 6 complemented.
 *   other: the half of the set that g was not computed for.
 *   from_even: 1 when g minimises the even half, 0 when it minimises the odd half.
 *
 * Returns:
 *   The odd half of the image.
 */
static inline uint32_t other_half(uint32_t g, uint32_t other, int from_even) {
    uint32_t t = g & 31, mr = g >> 5 & 1, cp = g >> 6 & 1;
    // images: (rot_t E, rot_t O), (rot_{t+1} O, rot_t E), (rot_t mir O, rot_t mir E), (rot_{t+1} mir E, rot_t mir O)
    uint32_t y = mr ? mirt[other] : other;
    uint32_t sh = (mr == (uint32_t)from_even) ? (t + (uint32_t)m - 1) % (uint32_t)m : t;
    y = ((y << sh) | (y >> ((uint32_t)m - sh))) & full;
    return cp ? full ^ y : y;
}

/**
 * Class code of a column set whose leading half is already known.
 *
 * Args:
 *   e: even half of the set.
 *   o: odd half of the set.
 *   lead: min(mu(e), mu(o)), the leading half of the class code.
 *
 * Returns:
 *   The class code nu of the set.
 */
static uint32_t nu_tie(uint32_t e, uint32_t o, uint32_t lead) {
    uint32_t best = full;
    if (mu[e] == lead)
        for (int i = 0; i < nmin[e]; i++) {
            uint32_t y = other_half(minim[e][i], o, 1);
            best = y < best ? y : best;
        }
    if (mu[o] == lead)
        for (int i = 0; i < nmin[o]; i++) {
            uint32_t y = other_half(minim[o][i], e, 0);
            best = y < best ? y : best;
        }
    return lead << m | best;
}

/**
 * Computes the weighted sum over C of W(R, C) * B(~R, ~C) from two shape tables.
 *
 * Args:
 *   r: row set of the white queens, n-bit mask.
 *   t1: table of the shape of r (unused when r is empty).
 *   t2: table of the shape of ~r (unused when r is full).
 *   nur: class code of r; C counts twice, once or not at all as nu(C) is
 *     above, equal to or below it (0 makes every C count twice).
 *
 * Returns:
 *   The weighted sum.
 */
static u128 join(uint32_t r, const table_t *t1, const table_t *t2, uint32_t nur) {
    int k = __builtin_popcount(r & EVEN);
    uint32_t nr = fulln ^ r;
    int a1 = r ? __builtin_ctz(r) : 0, a2 = nr ? __builtin_ctz(nr) : 0;
    size_t nc = binom[m][k];
    const uint16_t *masks = byrank[k];
    u128 s = 0;
    uint32_t astar = nur >> m;
    for (size_t x = 0; x < nc; x++) {
        uint32_t pe = _pdep_u32(masks[x], EVEN);
        uint64_t part = 0;
        if (mu[masks[x]] < astar) continue;
        for (size_t y = 0; y < nc; y++) {
            uint32_t c = pe | _pdep_u32(masks[y], ODD), ncm = fulln ^ c;
            uint64_t v1 = 1, v2 = 1, wgt = 2;
            uint32_t lead = mu[masks[y]] < mu[masks[x]] ? mu[masks[y]] : mu[masks[x]];
            if (lead < astar) continue;
            if (lead == astar) {
                uint32_t nuc = (nmin[masks[x]] <= 4 && nmin[masks[y]] <= 4) ? nu_tie(masks[x], masks[y], lead) : nu(c);
                if (nuc < nur) continue;
                wgt = nuc > nur ? 2 : 1;
            }
            if (c) {
                int b1 = __builtin_ctz(c);
                v1 = val(t1, (a1 + b1) & 1, c >> b1);
                if (!v1) continue;
            }
            if (ncm) {
                int b2 = __builtin_ctz(ncm);
                v2 = val(t2, (a2 + b2 + 1) & 1, ncm >> b2);
            }
            part += wgt * v1 * v2;
        }
        s += part;
    }
    return s;
}

/**
 * Rotates an n-bit mask cyclically by one position.
 *
 * Args:
 *   x: n-bit mask.
 *
 * Returns:
 *   The mask with bit i moved to bit (i + 1) mod n.
 */
static inline uint32_t rot1(uint32_t x) {
    return ((x << 1) | (x >> (nn - 1))) & fulln;
}

/**
 * Reverses an n-bit mask.
 *
 * Args:
 *   x: n-bit mask.
 *
 * Returns:
 *   The mask with bit i moved to bit n - 1 - i.
 */
static uint32_t revn(uint32_t x) {
    uint32_t r = 0;
    for (int b = 0; b < nn; b++)
        if (x >> b & 1) r |= 1u << (nn - 1 - b);
    return r;
}

/**
 * Class data of a row set under rotation, reversal and complement.
 *
 * Args:
 *   r: row set, n-bit mask.
 *   period: receives the size of the rotation orbit of r.
 *
 * Returns:
 *   The number of distinct row sets in the class if r is its smallest member, otherwise 0.
 */
static int class_weight(uint32_t r, int *period) {
    uint32_t img[4 * 32], base[4] = {r, revn(r), fulln ^ r, fulln ^ revn(r)};
    int cnt = 0, per = 0;
    for (int b = 0; b < 4; b++) {
        uint32_t x = base[b];
        for (int j = 0; j < nn; j++) {
            if (x < r) return 0;
            img[cnt++] = x;
            x = rot1(x);
            if (b == 0 && !per && x == r) per = j + 1;
        }
    }
    int distinct = 0;
    for (int a = 0; a < cnt; a++) {
        int seen = 0;
        for (int b = 0; b < a; b++) seen |= img[b] == img[a];
        distinct += !seen;
    }
    *period = per;
    return distinct;
}

/**
 * Prints an unsigned 128-bit integer in decimal.
 *
 * Args:
 *   f: output stream.
 *   x: value to print.
 */
static void print_u128(FILE *f, u128 x) {
    char buf[48];
    int i = 47;
    buf[i] = 0;
    do {
        buf[--i] = (char)('0' + (int)(x % 10));
        x /= 10;
    } while (x);
    fputs(buf + i, f);
}

/* Work counters of one unit. */
typedef struct {
    uint64_t tables, leaves, steps, redone;
    double build_s, join_s;
} unit_stat_t;

/**
 * Allocates the scratch memory of one thread.
 *
 * Args:
 *   sc: scratch structure to fill; the table cache is empty afterwards.
 */
static void scratch_alloc(scratch_t *sc) {
    size_t ncmax = binom[m][m / 2];
    memset(sc, 0, sizeof *sc);
    sc->lanes = aligned_alloc(64, ncmax * LANES * sizeof(uint32_t));
    sc->bucket = malloc((ncmax + 1) * sizeof(size_t));
    sc->lanes16 = aligned_alloc(64, (ncmax * LANES * sizeof(uint16_t) + 63) / 64 * 64);
    sc->fc = aligned_alloc(64, (sizeof(fc16_t) + 63) / 64 * 64);
    sc->fc->steps = 0;
    for (int i = 0; i < NCACHE; i++) sc->cache[i].tab = malloc(ncmax * ncmax * sizeof(uint32_t));
}

/**
 * Walks the rotation orbit of one row class and sums J over it.
 *
 * Each step replaces the table of the side whose top row wraps. The result depends only on r0: a cached table is
 * reused only for an equal shape, and a shape belongs to one class.
 *
 * Args:
 *   sc: scratch memory of the calling thread.
 *   r0: smallest row set of the class, n-bit mask.
 *   period: size of the rotation orbit of r0.
 *   us: receives the work counters of this walk, or NULL.
 *
 * Returns:
 *   The sum of J(R) over the rotations R of r0 (every C counted twice when transposition is off).
 */
static u128 walk_class(scratch_t *sc, uint32_t r0, int period, unit_stat_t *us) {
    u128 sum = 0;
    uint32_t r = r0, nur = (mode & 2) ? 0 : nu(r0);
    uint64_t b0 = sc->built, l0 = stat_leaves1, s0 = stat_steps, d0 = stat_redo;
    double tb0 = sc->t_build, tj0 = sc->t_join;
    sc->astar = nur >> m;
    for (int j = 0; j < period; j++, r = rot1(r)) {
        uint32_t nr = fulln ^ r;
        const table_t *t1 = r ? get_table(sc, r >> __builtin_ctz(r)) : NULL;
        const table_t *t2 = nr ? get_table(sc, nr >> __builtin_ctz(nr)) : NULL;
        if (j == 0)
            for (int i = 0; i < NCACHE; i++) sc->cache[i].pinned = &sc->cache[i] == t1 || &sc->cache[i] == t2;
        double t0 = cpu_now();
        sum += join(r, t1, t2, nur);
        sc->t_join += cpu_now() - t0;
    }
    if (us) {
        us->tables = sc->built - b0;
        us->leaves = stat_leaves1 - l0;
        us->steps = stat_steps - s0;
        us->redone = stat_redo - d0;
        us->build_s = sc->t_build - tb0;
        us->join_s = sc->t_join - tj0;
    }
    return sum;
}

/**
 * Orders 32-bit integers ascending (qsort and bsearch callback).
 *
 * Args:
 *   a: pointer to the first value.
 *   b: pointer to the second value.
 *
 * Returns:
 *   Negative, zero or positive as *a is below, equal to or above *b.
 */
static int cmp_u32(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return x < y ? -1 : x > y;
}

/**
 * Formats an unsigned 128-bit integer in decimal.
 *
 * Args:
 *   x: value.
 *   buf: receives the digits and a terminating zero (at least 40 bytes).
 */
static void fmt_u128(u128 x, char *buf) {
    char tmp[48];
    int i = 47;
    tmp[i] = 0;
    do {
        tmp[--i] = (char)('0' + (int)(x % 10));
        x /= 10;
    } while (x);
    strcpy(buf, tmp + i);
}

/**
 * Driver of the run mode: walks a range of the units of a unit list and appends one line per unit.
 *
 * Units whose line is already in the output file are skipped. A line is written and flushed to disk in one
 * piece after its unit is finished; a line cut off by a kill lacks the final "ok" and is ignored.
 *
 * Args:
 *   list_path: unit list as printed by the units mode.
 *   first: index of the first unit of the range.
 *   last: index after the last unit of the range.
 *   ck_path: output file (created if missing).
 *
 * Returns:
 *   Process exit status: 0 when every unit of the range is in the output file.
 */
static int run_units(const char *list_path, long first, long last, const char *ck_path) {
    char line[512];
    // units of the range
    FILE *fl = fopen(list_path, "r");
    if (!fl) {
        fprintf(stderr, "run: cannot read %s\n", list_path);
        return 2;
    }
    size_t nu_ = 0;
    uint32_t *unit = malloc((size_t)(last > first ? last - first : 1) * sizeof(uint32_t));
    for (long idx = 0; idx < last && fgets(line, sizeof line, fl);) {
        if (line[0] == '#') continue;
        if (idx >= first) unit[nu_++] = (uint32_t)strtoul(line, NULL, 16);
        idx++;
    }
    fclose(fl);
    if ((long)nu_ != last - first) {
        fprintf(stderr, "run: the list has only %zu units in [%ld, %ld)\n", nu_, first, last);
        return 2;
    }
    // units already finished by an earlier run
    size_t ndone = 0, capdone = 1024;
    uint32_t *done = malloc(capdone * sizeof(uint32_t));
    int need_newline = 0;
    FILE *fc = fopen(ck_path, "r");
    if (fc) {
        while (fgets(line, sizeof line, fc)) {
            size_t len = strlen(line);
            need_newline = len == 0 || line[len - 1] != '\n';
            int ln, lm, k, w, per, pos = 0;
            unsigned r0;
            if (sscanf(line, "U %d %d %x %d %d %d %*s %*s %*s %*s %*s %*s %*s %*s ok%n", &ln, &lm, &r0, &k, &w, &per, &pos) < 6 ||
                !pos || need_newline)
                continue;
            if (ln != nn || lm != mode) {
                fprintf(stderr, "run: %s holds lines of another n or mode\n", ck_path);
                return 2;
            }
            if (ndone == capdone) done = realloc(done, (capdone *= 2) * sizeof(uint32_t));
            done[ndone++] = r0;
        }
        fclose(fc);
    }
    qsort(done, ndone, sizeof(uint32_t), cmp_u32);
    FILE *fo = fopen(ck_path, "a");
    if (!fo) {
        fprintf(stderr, "run: cannot append to %s\n", ck_path);
        return 2;
    }
    if (need_newline) fputc('\n', fo);

    scratch_t sc;
    scratch_alloc(&sc);
    size_t walked = 0, skipped = 0;
    double c0 = cpu_now();
    for (size_t i = 0; i < nu_; i++) {
        uint32_t r0 = unit[i];
        if (bsearch(&r0, done, ndone, sizeof(uint32_t), cmp_u32)) {
            skipped++;
            continue;
        }
        // a unit is taken only if it is the smallest balanced row set of its class
        int period, weight = r0 <= fulln ? class_weight(r0, &period) : 0;
        if (!weight || __builtin_popcount(r0 & EVEN) != __builtin_popcount(r0 & ODD)) {
            fprintf(stderr, "run: 0x%x is not a unit\n", r0);
            return 2;
        }
        unit_stat_t us;
        u128 sum = walk_class(&sc, r0, period, &us);
        char s1[48], s2[48];
        fmt_u128(sum, s1);
        fmt_u128(sum * (u128)(weight / period) / ((mode & 2) ? 2 : 1), s2);
        fprintf(fo, "U %d %d %x %d %d %d %s %s %llu %llu %llu %llu %.3f %.3f ok\n", nn, mode, r0,
                __builtin_popcount(r0 & EVEN), weight, period, s1, s2, (unsigned long long)us.tables,
                (unsigned long long)us.leaves, (unsigned long long)us.steps, (unsigned long long)us.redone, us.build_s,
                us.join_s);
        if (fflush(fo) || fsync(fileno(fo))) {
            fprintf(stderr, "run: write to %s failed\n", ck_path);
            return 2;
        }
        walked++;
    }
    fclose(fo);
    // peak resident memory of this process, from /proc
    long hwm = 0;
    FILE *fs = fopen("/proc/self/status", "r");
    while (fs && fgets(line, sizeof line, fs))
        if (!strncmp(line, "VmHWM:", 6)) hwm = atol(line + 6);
    if (fs) fclose(fs);
    printf("run n=%d mode=%d units [%ld, %ld): walked=%zu skipped=%zu cpu_s=%.1f peak_rss_kb=%ld complete\n", nn, mode,
           first, last, walked, skipped, cpu_now() - c0, hwm);
    return 0;
}

/**
 * Counts n-queens solutions with translation sharing of the colour-split tables.
 *
 * Args:
 *   argc: argument count.
 *   argv: n (even, 4..30) and optional mode.
 *
 * Returns:
 *   Process exit status.
 */
int main(int argc, char **argv) {
    nn = argc > 1 ? atoi(argv[1]) : 8;
    mode = argc > 2 ? atoi(argv[2]) : 0;
    if (nn % 2 || nn < 4 || nn > 30) {
        fprintf(stderr, "usage: necklace_fc n [mode]   (n even, 4..30; see the comment at the top of the source)\n");
        return 1;
    }
    m = nn / 2;
    full = (1u << m) - 1;
    fulln = (1u << nn) - 1;

    // tables: binomials, rank among equal-popcount masks, bit reversal
    for (int a = 0; a < 32; a++) {
        binom[a][0] = 1;
        for (int b = 1; b <= a; b++) binom[a][b] = binom[a - 1][b - 1] + (b <= a - 1 ? binom[a - 1][b] : 0);
    }
    rk = malloc(sizeof(uint16_t) << m);
    mirt = malloc(sizeof(uint16_t) << m);
    uint32_t cnt[32] = {0};
    for (int k = 0; k <= m; k++) byrank[k] = malloc(binom[m][k] * sizeof(uint16_t));
    for (uint32_t c = 0; c <= full; c++) {
        int k = __builtin_popcount(c);
        byrank[k][cnt[k]] = (uint16_t)c;
        rk[c] = (uint16_t)cnt[k]++;
        uint32_t r = 0;
        for (int b = 0; b < m; b++)
            if (c >> b & 1) r |= 1u << (m - 1 - b);
        mirt[c] = (uint16_t)r;
    }
    // mu: smallest image of an m-bit mask under rotation, reversal and complement, and the images attaining it
    mu = malloc(sizeof(uint16_t) << m);
    minim = malloc(sizeof(*minim) << m);
    nmin = malloc(sizeof(uint8_t) << m);
    for (uint32_t c = 0; c <= full; c++) {
        uint32_t base[4] = {c, mirt[c], full ^ c, full ^ mirt[c]}, best = full;
        for (int b = 0; b < 4; b++) {
            uint32_t y = base[b];
            for (int j = 0; j < m; j++, y = ((y << 1) | (y >> (m - 1))) & full) best = y < best ? y : best;
        }
        mu[c] = (uint16_t)best;
        nmin[c] = 0;
        for (int b = 0; b < 4; b++) {
            uint32_t y = base[b];
            for (int j = 0; j < m; j++, y = ((y << 1) | (y >> (m - 1))) & full)
                if (y == best) {
                    if (nmin[c] < 4) minim[c][nmin[c]] = (uint8_t)(j | (b & 1) << 5 | (b >> 1) << 6);
                    nmin[c]++;
                }
        }
    }
    // self-check of the tie-breaking shortcut against the definition on a sample of sets
    for (uint32_t x = 1; x < fulln; x += 1 + fulln / 200003) {
        uint32_t e = _pext_u32(x, EVEN), o = _pext_u32(x, ODD), lead = mu[e] < mu[o] ? mu[e] : mu[o];
        if (nmin[e] <= 4 && nmin[o] <= 4 && nu_tie(e, o, lead) != nu(x)) {
            fprintf(stderr, "nu_tie mismatch at %x\n", x);
            return 1;
        }
    }
    bits_lo = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    bits_hi = _mm256_setr_epi32(1 << 8, 1 << 9, 1 << 10, 1 << 11, 1 << 12, 1 << 13, 1 << 14, 1 << 15);
    bits16 = _mm256_setr_epi16(1, 2, 4, 8, 16, 32, 64, 128, 1 << 8, 1 << 9, 1 << 10, 1 << 11, 1 << 12, 1 << 13, 1 << 14,
                               (short)(1 << 15));
    fc16_init();
    if (getenv("FC_ORDER")) fc_order = atoi(getenv("FC_ORDER"));
    // the seed role is chosen per table, except in the check modes 1 and 4
    role_auto = !(mode & 5);
    if (getenv("LANE16")) lane16 = atoi(getenv("LANE16"));
    if (getenv("LANE16_SAT")) lane16_sat = (uint32_t)atoi(getenv("LANE16_SAT"));
    if (getenv("SPLIT_K")) split_k = atoi(getenv("SPLIT_K"));
    if (getenv("SPLIT_CAP")) split_cap = (size_t)atol(getenv("SPLIT_CAP"));

    if (argc > 6 && !strcmp(argv[3], "single")) {
        int k = atoi(argv[4]);
        uint32_t r = _pdep_u32(byrank[k][atoi(argv[5])], EVEN) | _pdep_u32(byrank[k][atoi(argv[6])], ODD), nr = fulln ^ r;
        scratch_t sc;
        scratch_alloc(&sc);
        uint32_t nur = (mode & 2) ? 0 : nu(r);
        sc.astar = nur >> m;
        printf("n=%d mode=%d single R=0x%x (rows %d..%d) ~R shape=0x%x\n", nn, mode, r, __builtin_ctz(r),
               31 - __builtin_clz(r), nr >> __builtin_ctz(nr));
        const table_t *t[2];
        for (int side = 0; side < 2; side++) {
            uint32_t x = side ? nr : r;
            uint64_t l0 = stat_leaves1, f0 = sc.first_k[k] + sc.first_k[m - k], s0 = stat_steps, r0 = stat_redo;
            double t0 = cpu_now();
            t[side] = get_table(&sc, x >> __builtin_ctz(x));
            printf("  table %d: shape=0x%x first-part placements=%llu leaves=%llu seconds=%.2f\n", side,
                   x >> __builtin_ctz(x), (unsigned long long)(sc.first_k[k] + sc.first_k[m - k] - f0),
                   (unsigned long long)(stat_leaves1 - l0), cpu_now() - t0);
            printf("           steps=%llu redone groups=%llu\n", (unsigned long long)(stat_steps - s0),
                   (unsigned long long)(stat_redo - r0));
        }
        double t0 = cpu_now();
        u128 j = join(r, t[0], t[1], nur) / ((mode & 2) ? 2 : 1);
        printf("  J(R)=");
        print_u128(stdout, j);
        printf("  join seconds=%.2f\n", cpu_now() - t0);
        return 0;
    }

    if (argc > 3 && !strcmp(argv[3], "units")) {
        printf("# units n=%d mode=%d: r0 k class_size period\n", nn, mode);
        for (uint32_t r0 = 0; r0 <= fulln; r0++) {
            if (__builtin_popcount(r0 & EVEN) != __builtin_popcount(r0 & ODD)) continue;
            int period, weight = class_weight(r0, &period);
            if (weight) printf("%x %d %d %d\n", r0, __builtin_popcount(r0 & EVEN), weight, period);
        }
        return 0;
    }

    if (argc > 7 && !strcmp(argv[3], "run")) return run_units(argv[4], atol(argv[5]), atol(argv[6]), argv[7]);

    u128 total = 0;
    uint64_t classes = 0, edges = 0, built = 0, steps = 0, redo = 0, leaves_k[32] = {0};
    double tb = 0, tj = 0, wall0 = omp_get_wtime();
#pragma omp parallel reduction(+ : total, classes, edges, built, steps, redo, tb, tj)
    {
        scratch_t sc;
        scratch_alloc(&sc);
#pragma omp for schedule(dynamic, 16)
        for (uint32_t r0 = 0; r0 <= fulln; r0++) {
            if (__builtin_popcount(r0 & EVEN) != __builtin_popcount(r0 & ODD)) continue;
            int period, weight = class_weight(r0, &period);
            if (!weight) continue;
            // without transposition every C was counted twice
            total += walk_class(&sc, r0, period, NULL) * (u128)(weight / period) / ((mode & 2) ? 2 : 1);
            classes++;
            edges += (uint64_t)period;
        }
        built += sc.built;
        steps += stat_steps;
        redo += stat_redo;
        tb += sc.t_build;
        tj += sc.t_join;
#pragma omp critical
        for (int k = 0; k < 32; k++) leaves_k[k] += sc.leaves_k[k];
    }

    uint64_t leaves = 0;
    for (int k = 0; k < 32; k++) leaves += leaves_k[k];
    printf("n=%d mode=%d Q=", nn, mode);
    print_u128(stdout, total);
    printf("\n  classes=%llu edges=%llu tables=%llu leaves=%llu steps=%llu redone=%llu  wall=%.2fs thread-seconds: "
           "build=%.2f join=%.2f\n",
           (unsigned long long)classes, (unsigned long long)edges, (unsigned long long)built,
           (unsigned long long)leaves, (unsigned long long)steps, (unsigned long long)redo, omp_get_wtime() - wall0, tb,
           tj);
    printf("  leaves by queens per part:");
    for (int k = 0; k < 32; k++)
        if (leaves_k[k]) printf(" %d:%llu", k, (unsigned long long)leaves_k[k]);
    printf("\n");
    return 0;
}
