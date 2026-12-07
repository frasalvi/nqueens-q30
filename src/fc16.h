/*
 * FC16: forward-checking enumeration of the non-attacking placements of one
 * queen per row on a rectangular part of a board, sixteen states per AVX2
 * vector or thirty-two per AVX-512 vector.
 *
 * A part is a list of k rows (k <= 16) of a board at most 16 cells wide. The
 * caller gives, for every seed, the 16-bit mask of allowed cells of each row;
 * the kernel enumerates every way to pick one allowed cell per row such that
 * no two picked cells share a column or a diagonal. The rows are filled in
 * the order in which the caller lists them, the same order for every seed, so
 * the distance between two rows is a constant of a level.
 *
 * A state holds the columns used so far and, for its own row and each of the
 * r rows after it, the mask of cells still allowed. One step takes the lowest
 * allowed cell b of the own row of each state and removes the cells it
 * attacks from the other rows (a row at distance g loses b, b << g and
 * b >> g). The child is kept if no row became empty; the parent returns to
 * the end of its level while its own row has cells left. Children with one
 * row left are leaves: they are handed to the leaf handler in batches as
 * (columns used, allowed cells of the last row), each allowed cell being one
 * completed placement. Levels are drained depth first when they hold FC_CAP
 * states. A pass takes the two lowest allowed cells of every state at once,
 * and a child with two rows left branches on the row with fewer allowed
 * cells (the gap between its two rows is the same either way).
 *
 * Memory: sizeof(fc16_t) is about 36 MB; only the levels in use are touched.
 * A vector step writes FC_W lanes past the end of a level, which the 64 spare
 * slots of FC_SLOTS and the 32 of the leaf buffers cover.
 */
#ifndef FC16_H
#define FC16_H

#include <immintrin.h>
#include <stdint.h>
#include <stdlib.h>

/* -DFC_AVX512: 32 states per 512-bit vector (Zen 4, Ice Lake and later). -DFC_AVX512_EMU: the same code on the
 * emulation of v512.h, for checking its logic where AVX-512 is absent. Without either: 16 states per AVX2 vector. All
 * three visit the same states. */
#if defined(FC_AVX512) || defined(FC_AVX512_EMU)
#include "v512.h"
#define FC_W 32
#else
#define FC_W 16
#endif

#define FC_CAP 4096
#define FC_MAXR 16
/* Slots a pass may add to its destination before the destination is checked. */
#define FC_ROOM (2 * FC_W)
/* 512-bit form. FC_SEL: the lane indices selected by a mask, moved to the front (one vpcompressw); FC_MOVE: a field
 * permuted by them (one vpermw per field; lanes past the count receive lane 0). FC_CLEAR: a row without the cells a
 * new queen attacks, which come from a 16-entry table per row indexed by the queen's column. */
#define FC_SEL(name, k) const v512 name = v512_compress16((k), iota);
#define FC_MOVE(sel, v) v512_permute16((sel), (v))
#define FC_CLEAR(m, col, lut) v512_andnot(v512_permute16((col), (lut)), (m))
#define FC_SLOTS (FC_CAP * 16 + 64)
#define FC_LEAVES 1024

/* Leaf handler: n states with one row left; cols[q] are the columns used by
 * state q and last[q] (never 0) the allowed cells of its last row. */
typedef void (*fc16_leaf_fn)(void *ctx, const uint16_t *cols, const uint16_t *last, uint32_t n);

typedef struct {
    uint16_t c[FC_MAXR][FC_SLOTS];
    uint16_t msk[FC_MAXR][FC_MAXR][FC_SLOTS];
    uint16_t leaf_c[FC_LEAVES + 32], leaf_f[FC_LEAVES + 32];
    uint32_t cnt[FC_MAXR], nleaf;
    int k, gap[FC_MAXR][FC_MAXR];
#if FC_W == 32
    uint16_t lut[FC_MAXR][FC_MAXR][32];
#endif
    fc16_leaf_fn leaf;
    void *ctx;
    uint64_t steps;
} fc16_t;

static uint8_t fc16_lut[256][16] __attribute__((aligned(64)));
#if FC_W == 32
static const uint16_t fc16_iota[32] = {0,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12, 13, 14, 15,
                                       16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31};
#endif
static void fc16_drain(fc16_t *S, int t);

/**
 * Fills the table of byte shuffles that move selected 16-bit lanes to the front.
 */
static void fc16_init(void) {
    for (int msk = 0; msk < 256; msk++) {
        int c = 0;
        for (int j = 0; j < 8; j++)
            if (msk >> j & 1) {
                fc16_lut[msk][2 * c] = (uint8_t)(2 * j);
                fc16_lut[msk][2 * c + 1] = (uint8_t)(2 * j + 1);
                c++;
            }
        for (; c < 8; c++) fc16_lut[msk][2 * c] = fc16_lut[msk][2 * c + 1] = 0x80;
    }
}

/**
 * Prepares an enumeration over k rows.
 *
 * Args:
 *   S: enumeration context; its step counter is kept.
 *   k: number of rows, 1..16.
 *   pos: board row index of each row, in the order in which the rows are
 *     filled. Any order gives the same placements.
 *   leaf: handler for the states with one row left.
 *   ctx: opaque pointer passed to the handler.
 */
static void fc16_setup(fc16_t *S, int k, const int *pos, fc16_leaf_fn leaf, void *ctx) {
    S->k = k;
    S->leaf = leaf;
    S->ctx = ctx;
    S->nleaf = 0;
    for (int t = 0; t < FC_MAXR; t++) S->cnt[t] = 0;
    for (int v = 0; v < k; v++)
        for (int u = 0; v + u < k; u++) S->gap[v][u] = abs(pos[v + u] - pos[v]);
#if FC_W == 32
    // entry j of the table of level v, row u: the cells of that row a queen in column j attacks; entries 16 to 31 are 0
    for (int v = 0; v < k; v++)
        for (int u = 1; v + u < k; u++)
            for (int j = 0; j < 32; j++)
                S->lut[v][u][j] = j < 16 ? (uint16_t)((1u << j) | (1u << j << S->gap[v][u]) | (1u << j >> S->gap[v][u])) : 0;
#endif
}


/**
 * Hands the buffered states with one row left to the leaf handler.
 *
 * Args:
 *   S: enumeration context.
 */
static inline void fc16_leaves(fc16_t *S) {
    uint32_t n = S->nleaf;
    S->nleaf = 0;
    S->leaf(S->ctx, S->leaf_c, S->leaf_f, n);
}


/* Moves the lanes of v selected by the two byte shuffles to dst, low half first. */
#define FC16_PUT(dst, v, sl, sh, plo)                                                                 \
    {                                                                                                 \
        _mm_storeu_si128((__m128i *)(dst), _mm_shuffle_epi8(_mm256_castsi256_si128(v), sl));          \
        _mm_storeu_si128((__m128i *)((dst) + (plo)), _mm_shuffle_epi8(_mm256_extracti128_si256(v, 1), sh)); \
    }

#if FC_W == 16
/**
 * AVX2: number of set bits of every byte.
 *
 * Args:
 *   a: vector.
 *
 * Returns:
 *   the counts, one per byte.
 */
static inline __attribute__((always_inline)) __m256i fc16_bytecnt(__m256i a) {
    const __m256i nib = _mm256_set1_epi8(0x0F);
    const __m256i lut = _mm256_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, 0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
    return _mm256_add_epi8(_mm256_shuffle_epi8(lut, _mm256_and_si256(a, nib)),
                           _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(a, 4), nib)));
}

/**
 * AVX2: lanes in which the first of two masks has more cells than the second.
 *
 * Args:
 *   qa, qb: byte counts (fc16_bytecnt) of the two masks.
 *
 * Returns:
 *   all ones in the 16-bit lanes where the count of the first is larger, zero elsewhere.
 */
static inline __attribute__((always_inline)) __m256i fc16_more(__m256i qa, __m256i qb) {
    __m256i d = _mm256_maddubs_epi16(_mm256_set1_epi8(1), _mm256_sub_epi8(qa, qb));
    return _mm256_cmpgt_epi16(d, _mm256_setzero_si256());
}

/**
 * Two-row swap, AVX2 form: orders the two masks of a child with two rows left so that the row with fewer allowed
 * cells is the own row (the one that is branched) and the other the last row (the lane row). The gap between two
 * rows is the same either way, so the child stands for the same set of completions.
 *
 * Args:
 *   x1: allowed cells of the next row of each child; receives the thinner row.
 *   x2: allowed cells of the row after it; receives the other row.
 */
static inline __attribute__((always_inline)) void fc16_swap2(__m256i *x1, __m256i *x2) {
    __m256i a = *x1, b = *x2;
    __m256i sw = fc16_more(fc16_bytecnt(a), fc16_bytecnt(b));
    *x1 = _mm256_blendv_epi8(a, b, sw);
    *x2 = _mm256_blendv_epi8(b, a, sw);
}
#else
/**
 * Two-row swap, 512-bit form (see the AVX2 form): two vpopcntw, one compare into a mask register, two blends.
 *
 * Args:
 *   x1: allowed cells of the next row of each child; receives the thinner row.
 *   x2: allowed cells of the row after it; receives the other row.
 */
static inline __attribute__((always_inline)) void fc16_swap2(v512 *x1, v512 *x2) {
    v512 a = *x1, b = *x2;
    k32 sw = v512_gt_epu16(v512_popcnt16(a), v512_popcnt16(b));
    *x1 = v512_blend16(sw, a, b);
    *x2 = v512_blend16(sw, b, a);
}
#endif



/**
 * Processes every state of one level, including the parents re-queued by this call.
 *
 * Args:
 *   S: enumeration context.
 *   t: level (number of rows already filled in each state).
 *   r: number of rows after the own row of a state (k - 1 - t), at least 1.
 */
static inline __attribute__((always_inline)) void fc16_drain_body(fc16_t *S, int t, const int r) {
#if FC_W == 16
    const __m256i zero = _mm256_setzero_si256();
#endif
    const int last = r == 1;
    uint16_t *C = S->c[t], (*M)[FC_SLOTS] = S->msk[t];
    const int t2 = t + 1;
    uint16_t *C2 = last ? S->leaf_c : S->c[t2], (*M2)[FC_SLOTS] = S->msk[t2];
    uint16_t *F2 = last ? S->leaf_f : M2[0];
    size_t h = 0, n = S->cnt[t], n2 = last ? S->nleaf : S->cnt[t2];
    const size_t cap2 = last ? FC_LEAVES : FC_CAP;
#if FC_W == 32
    // attacked cells of every other row by column of the new queen, one table per row
    v512 lutv[FC_MAXR];
    for (int u = 1; u <= r; u++) lutv[u] = v512_loadu(S->lut[t][u]);
    const v512 ones = v512_set1_16(1);
    const v512 iota = v512_loadu(fc16_iota);
    while (h < n) {
        size_t take = n - h < 32 ? n - h : 32;
        k32 valid = take == 32 ? 0xFFFFFFFFu : (1u << take) - 1;
        v512 c = v512_loadu(C + h), f = v512_loadu(M[0] + h);
        v512 mu[FC_MAXR], nu[FC_MAXR];
        // lowest allowed cell of each state and what it leaves of the other rows
        v512 b = v512_and(f, v512_sub16(v512_zero(), f)), least = v512_set1_16(-1);
        v512 col = v512_popcnt16(v512_sub16(b, ones));
        for (int u = 1; u <= r; u++) {
            mu[u] = v512_loadu(M[u] + h);
            nu[u] = FC_CLEAR(mu[u], col, lutv[u]);
            least = v512_min_epu16(least, nu[u]);
        }
        // a child is dropped when some row has no allowed cell left
        k32 live = v512_test16(least) & valid;
        if (r == 2) fc16_swap2(&nu[1], &nu[2]);
        {
            FC_SEL(sel, live)
            v512_storeu(C2 + n2, FC_MOVE(sel, v512_or(c, b)));
            v512_storeu(F2 + n2, FC_MOVE(sel, nu[1]));
            for (int u = 2; u <= r; u++) v512_storeu(M2[u - 1] + n2, FC_MOVE(sel, nu[u]));
            n2 += (size_t)__builtin_popcount(live);
        }
        v512 fr = v512_xor(f, b);
        // second cell of the same pass: the next allowed cell of every state that has one
        v512 b2 = v512_and(fr, v512_sub16(v512_zero(), fr));
        k32 has2 = v512_test16(b2) & valid;
        least = v512_set1_16(-1);
        col = v512_popcnt16(v512_sub16(b2, ones));
        for (int u = 1; u <= r; u++) {
            nu[u] = FC_CLEAR(mu[u], col, lutv[u]);
            least = v512_min_epu16(least, nu[u]);
        }
        k32 live2 = v512_test16(least) & has2;
        if (r == 2) fc16_swap2(&nu[1], &nu[2]);
        {
            FC_SEL(sel2, live2)
            v512_storeu(C2 + n2, FC_MOVE(sel2, v512_or(c, b2)));
            v512_storeu(F2 + n2, FC_MOVE(sel2, nu[1]));
            for (int u = 2; u <= r; u++) v512_storeu(M2[u - 1] + n2, FC_MOVE(sel2, nu[u]));
            n2 += (size_t)__builtin_popcount(live2);
        }
        S->steps += (uint64_t)__builtin_popcount(has2);
        fr = v512_xor(fr, b2);
        // parents with cells left in their own row go back to the end of this level
        k32 surv = v512_test16(fr) & valid;
        FC_SEL(selp, surv)
        v512_storeu(C + n, FC_MOVE(selp, c));
        v512_storeu(M[0] + n, FC_MOVE(selp, fr));
        for (int u = 1; u <= r; u++) v512_storeu(M[u] + n, FC_MOVE(selp, mu[u]));
        n += (size_t)__builtin_popcount(surv);
#else
    __m128i gs[FC_MAXR];
    for (int u = 1; u <= r; u++) gs[u] = _mm_cvtsi32_si128(S->gap[t][u]);
    while (h < n) {
        size_t take = n - h < 16 ? n - h : 16;
        uint32_t valid = (1u << take) - 1;
        __m256i c = _mm256_loadu_si256((const __m256i *)(C + h)), f = _mm256_loadu_si256((const __m256i *)(M[0] + h));
        __m256i mu[FC_MAXR], nu[FC_MAXR];
        // lowest allowed cell of each state and what it leaves of the other rows
        __m256i b = _mm256_and_si256(f, _mm256_sub_epi16(zero, f)), least = _mm256_set1_epi16(-1);
        for (int u = 1; u <= r; u++) {
            mu[u] = _mm256_loadu_si256((const __m256i *)(M[u] + h));
            __m256i att = _mm256_or_si256(b, _mm256_or_si256(_mm256_sll_epi16(b, gs[u]), _mm256_srl_epi16(b, gs[u])));
            nu[u] = _mm256_andnot_si256(att, mu[u]);
            least = _mm256_min_epu16(least, nu[u]);
        }
        // a child is dropped when some row has no allowed cell left
        __m256i dead = _mm256_cmpeq_epi16(least, zero);
        uint32_t live = ~_pext_u32((uint32_t)_mm256_movemask_epi8(dead), 0xAAAAAAAAu) & valid;
        __m128i sl, sh;
        size_t plo;
        if (r == 2) fc16_swap2(&nu[1], &nu[2]);
        {
            sl = _mm_load_si128((const __m128i *)fc16_lut[live & 0xFF]);
            sh = _mm_load_si128((const __m128i *)fc16_lut[live >> 8]);
            plo = (size_t)__builtin_popcount(live & 0xFF);
            FC16_PUT(C2 + n2, _mm256_or_si256(c, b), sl, sh, plo)
            FC16_PUT(F2 + n2, nu[1], sl, sh, plo)
            for (int u = 2; u <= r; u++) FC16_PUT(M2[u - 1] + n2, nu[u], sl, sh, plo)
            n2 += (size_t)__builtin_popcount(live);
        }
        __m256i fr = _mm256_xor_si256(f, b);
        // second cell of the same pass: the next allowed cell of every state that has one
        __m256i b2 = _mm256_and_si256(fr, _mm256_sub_epi16(zero, fr));
        uint32_t has2 = ~_pext_u32((uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi16(b2, zero)), 0xAAAAAAAAu) & valid;
        least = _mm256_set1_epi16(-1);
        for (int u = 1; u <= r; u++) {
            __m256i att = _mm256_or_si256(b2, _mm256_or_si256(_mm256_sll_epi16(b2, gs[u]), _mm256_srl_epi16(b2, gs[u])));
            nu[u] = _mm256_andnot_si256(att, mu[u]);
            least = _mm256_min_epu16(least, nu[u]);
        }
        uint32_t live2 = ~_pext_u32((uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi16(least, zero)), 0xAAAAAAAAu) & has2;
        if (r == 2) fc16_swap2(&nu[1], &nu[2]);
        {
            sl = _mm_load_si128((const __m128i *)fc16_lut[live2 & 0xFF]);
            sh = _mm_load_si128((const __m128i *)fc16_lut[live2 >> 8]);
            plo = (size_t)__builtin_popcount(live2 & 0xFF);
            FC16_PUT(C2 + n2, _mm256_or_si256(c, b2), sl, sh, plo)
            FC16_PUT(F2 + n2, nu[1], sl, sh, plo)
            for (int u = 2; u <= r; u++) FC16_PUT(M2[u - 1] + n2, nu[u], sl, sh, plo)
            n2 += (size_t)__builtin_popcount(live2);
        }
        S->steps += (uint64_t)__builtin_popcount(has2);
        fr = _mm256_xor_si256(fr, b2);
        // parents with cells left in their own row go back to the end of this level
        uint32_t surv = ~_pext_u32((uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi16(fr, zero)), 0xAAAAAAAAu) & valid;
        sl = _mm_load_si128((const __m128i *)fc16_lut[surv & 0xFF]);
        sh = _mm_load_si128((const __m128i *)fc16_lut[surv >> 8]);
        plo = (size_t)__builtin_popcount(surv & 0xFF);
        FC16_PUT(C + n, c, sl, sh, plo)
        FC16_PUT(M[0] + n, fr, sl, sh, plo)
        for (int u = 1; u <= r; u++) FC16_PUT(M[u] + n, mu[u], sl, sh, plo)
        n += (size_t)__builtin_popcount(surv);
#endif
        h += take;
        S->steps += take;
        if (n2 > cap2 - FC_ROOM) {
            if (last) {
                S->nleaf = (uint32_t)n2;
                fc16_leaves(S);
            } else {
                S->cnt[t2] = (uint32_t)n2;
                fc16_drain(S, t2);
            }
            n2 = 0;
        }
    }
    S->cnt[t] = 0;
    if (last)
        S->nleaf = (uint32_t)n2;
    else
        S->cnt[t2] = (uint32_t)n2;
}

/**
 * Processes every state of one level (see fc16_drain_body).
 *
 * Args:
 *   S: enumeration context.
 *   t: level (number of rows already filled in each state).
 */
static void fc16_drain(fc16_t *S, int t) {
    switch (S->k - 1 - t) {
    case 1: fc16_drain_body(S, t, 1); break;
    case 2: fc16_drain_body(S, t, 2); break;
    case 3: fc16_drain_body(S, t, 3); break;
    case 4: fc16_drain_body(S, t, 4); break;
    case 5: fc16_drain_body(S, t, 5); break;
    case 6: fc16_drain_body(S, t, 6); break;
    case 7: fc16_drain_body(S, t, 7); break;
    case 8: fc16_drain_body(S, t, 8); break;
    case 9: fc16_drain_body(S, t, 9); break;
    case 10: fc16_drain_body(S, t, 10); break;
    case 11: fc16_drain_body(S, t, 11); break;
    case 12: fc16_drain_body(S, t, 12); break;
    case 13: fc16_drain_body(S, t, 13); break;
    case 14: fc16_drain_body(S, t, 14); break;
    default: fc16_drain_body(S, t, 15); break;
    }
}

/**
 * Finishes every pending state of every level and calls the leaf handler for the rest.
 *
 * Args:
 *   S: enumeration context.
 */
static void fc16_flush(fc16_t *S) {
    for (int t = 0; t + 1 < S->k; t++)
        if (S->cnt[t]) fc16_drain(S, t);
    if (S->nleaf) fc16_leaves(S);
}


/**
 * Adds one seed: the allowed cells of every row before any queen of the part is placed.
 *
 * Args:
 *   S: enumeration context.
 *   c0: initial value of the "columns used" field (0, or a tag in bits the part never sets).
 *   a: allowed-cell mask of each row, in fill order. A seed with an empty row is dropped.
 */
static inline void fc16_seed(fc16_t *S, uint16_t c0, const uint16_t *a) {
    int k = S->k;
    uint32_t dead = 0;
    for (int v = 0; v < k; v++) dead |= a[v] == 0;
    if (dead) return;
    if (k == 1) {
        S->leaf_c[S->nleaf] = c0;
        S->leaf_f[S->nleaf++] = a[0];
        if (S->nleaf > FC_LEAVES - FC_W) fc16_leaves(S);
        return;
    }
    uint32_t n = S->cnt[0]++;
    S->c[0][n] = c0;
    for (int v = 0; v < k; v++) S->msk[0][v][n] = a[v];
    if (S->cnt[0] >= FC_CAP) {
        fc16_drain(S, 0);
    }
}

#endif
