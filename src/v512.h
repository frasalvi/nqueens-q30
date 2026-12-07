/*
 *
 * The AVX-512 operations of the 32-state form of the FC16 kernel (fc16.h) and of the masked lane update, under
 * neutral names.
 *
 * With -DFC_AVX512 every name is exactly one AVX-512 instruction (F, BW, VL, VBMI2, BITALG; Zen 4, Ice Lake and
 * later). With -DFC_AVX512_EMU the same names are implemented with AVX2 and scalar code, so that the kernel logic
 * written against them can be checked on a machine without AVX-512. The emulation checks the logic of the callers,
 * not the instruction mapping below; the mapping is checked only by exact counts on an AVX-512 machine.
 *
 *   v512              32 lanes of 16 bits
 *   k32               one bit per lane
 *   v512_test16       mask of the lanes that are not zero
 *   v512_compress16   lanes selected by the mask moved to the front in order, the rest zero (vpcompressw)
 *   v512_permute16    lanes permuted by an index vector (vpermw)
 *   v512_popcnt16, v512_gt_epu16, v512_blend16   vpopcntw, vpcmpuw into a mask, vpblendmw
 *   v256_mask_adds16  16 lanes: saturating a + b in the lanes of the mask, a elsewhere
 */
#ifndef V512_H
#define V512_H

#include <immintrin.h>
#include <stdint.h>
#include <string.h>

typedef uint32_t k32;

#ifndef FC_AVX512_EMU

#if !defined(__AVX512BW__) || !defined(__AVX512VL__) || !defined(__AVX512VBMI2__) || !defined(__AVX512BITALG__)
#error "-DFC_AVX512 needs AVX-512 F, BW, VL, VBMI2 and BITALG (e.g. -march=native on Zen 4 or Ice Lake and later)"
#endif

typedef __m512i v512;
#define v512_loadu(p) _mm512_loadu_si512((const void *)(p))
#define v512_storeu(p, a) _mm512_storeu_si512((void *)(p), (a))
#define v512_zero() _mm512_setzero_si512()
#define v512_set1_16(x) _mm512_set1_epi16((short)(x))
#define v512_and(a, b) _mm512_and_si512((a), (b))
#define v512_or(a, b) _mm512_or_si512((a), (b))
#define v512_xor(a, b) _mm512_xor_si512((a), (b))
#define v512_sub16(a, b) _mm512_sub_epi16((a), (b))
#define v512_min_epu16(a, b) _mm512_min_epu16((a), (b))
#define v512_test16(a) ((k32)_mm512_test_epi16_mask((a), (a)))
#define v512_compress16(k, a) _mm512_maskz_compress_epi16((__mmask32)(k), (a))
#define v512_andnot(a, b) _mm512_andnot_si512((a), (b))
/* lane q of the result is lane (idx[q] mod 32) of a */
#define v512_permute16(idx, a) _mm512_permutexvar_epi16((idx), (a))
#define v512_popcnt16(a) _mm512_popcnt_epi16((a))
#define v512_gt_epu16(a, b) ((k32)_mm512_cmpgt_epu16_mask((a), (b)))
/* lanes of the mask from b, the others from a */
#define v512_blend16(k, a, b) _mm512_mask_blend_epi16((__mmask32)(k), (a), (b))
#define v256_mask_adds16(a, k, b) _mm256_mask_adds_epu16((a), (__mmask16)(k), (a), (b))

#else

typedef struct {
    __m256i lo, hi;
} v512;

/**
 * Emulation: loads 32 lanes from unaligned memory.
 *
 * Args:
 *   p: source.
 *
 * Returns:
 *   the vector.
 */
static inline v512 v512_loadu(const void *p) {
    return (v512){_mm256_loadu_si256((const __m256i *)p), _mm256_loadu_si256((const __m256i *)p + 1)};
}

/**
 * Emulation: stores 32 lanes to unaligned memory.
 *
 * Args:
 *   p: destination.
 *   a: vector.
 */
static inline void v512_storeu(void *p, v512 a) {
    _mm256_storeu_si256((__m256i *)p, a.lo);
    _mm256_storeu_si256((__m256i *)p + 1, a.hi);
}

/**
 * Emulation: all lanes zero.
 *
 * Returns:
 *   the vector.
 */
static inline v512 v512_zero(void) {
    return (v512){_mm256_setzero_si256(), _mm256_setzero_si256()};
}

/**
 * Emulation: all lanes equal.
 *
 * Args:
 *   x: lane value.
 *
 * Returns:
 *   the vector.
 */
static inline v512 v512_set1_16(int x) {
    return (v512){_mm256_set1_epi16((short)x), _mm256_set1_epi16((short)x)};
}

/**
 * Emulation: bitwise and.
 *
 * Args:
 *   a, b: operands.
 *
 * Returns:
 *   a & b.
 */
static inline v512 v512_and(v512 a, v512 b) {
    return (v512){_mm256_and_si256(a.lo, b.lo), _mm256_and_si256(a.hi, b.hi)};
}

/**
 * Emulation: bitwise or.
 *
 * Args:
 *   a, b: operands.
 *
 * Returns:
 *   a | b.
 */
static inline v512 v512_or(v512 a, v512 b) {
    return (v512){_mm256_or_si256(a.lo, b.lo), _mm256_or_si256(a.hi, b.hi)};
}

/**
 * Emulation: bitwise exclusive or.
 *
 * Args:
 *   a, b: operands.
 *
 * Returns:
 *   a ^ b.
 */
static inline v512 v512_xor(v512 a, v512 b) {
    return (v512){_mm256_xor_si256(a.lo, b.lo), _mm256_xor_si256(a.hi, b.hi)};
}

/**
 * Emulation: lane-wise 16-bit subtraction.
 *
 * Args:
 *   a, b: operands.
 *
 * Returns:
 *   a - b.
 */
static inline v512 v512_sub16(v512 a, v512 b) {
    return (v512){_mm256_sub_epi16(a.lo, b.lo), _mm256_sub_epi16(a.hi, b.hi)};
}

/**
 * Emulation: lane-wise unsigned 16-bit minimum.
 *
 * Args:
 *   a, b: operands.
 *
 * Returns:
 *   min(a, b).
 */
static inline v512 v512_min_epu16(v512 a, v512 b) {
    return (v512){_mm256_min_epu16(a.lo, b.lo), _mm256_min_epu16(a.hi, b.hi)};
}

/**
 * Emulation: mask of the non-zero lanes.
 *
 * Args:
 *   a: vector.
 *
 * Returns:
 *   bit q set when lane q is not zero.
 */
static inline k32 v512_test16(v512 a) {
    uint16_t x[32];
    k32 k = 0;
    v512_storeu(x, a);
    for (int q = 0; q < 32; q++) k |= (k32)(x[q] != 0) << q;
    return k;
}

/**
 * Emulation: selected lanes to the front.
 *
 * Args:
 *   k: lane mask.
 *   a: vector.
 *
 * Returns:
 *   compressed vector, rest zero.
 */
static inline v512 v512_compress16(k32 k, v512 a) {
    uint16_t x[32], y[32];
    int w = 0;
    v512_storeu(x, a);
    memset(y, 0, sizeof y);
    for (int q = 0; q < 32; q++)
        if (k >> q & 1) y[w++] = x[q];
    return v512_loadu(y);
}

/**
 * Emulation: (~a) & b.
 *
 * Args:
 *   a, b: operands.
 *
 * Returns:
 *   the bits of b that are not in a.
 */
static inline v512 v512_andnot(v512 a, v512 b) {
    return (v512){_mm256_andnot_si256(a.lo, b.lo), _mm256_andnot_si256(a.hi, b.hi)};
}

/**
 * Emulation: lane permutation by an index vector.
 *
 * Args:
 *   idx: per lane, the source lane (low five bits).
 *   a: vector.
 *
 * Returns:
 *   the vector whose lane q is lane idx[q] mod 32 of a.
 */
static inline v512 v512_permute16(v512 idx, v512 a) {
    uint16_t i[32], x[32], y[32];
    v512_storeu(i, idx);
    v512_storeu(x, a);
    for (int q = 0; q < 32; q++) y[q] = x[i[q] & 31];
    return v512_loadu(y);
}

/**
 * Emulation: number of set bits of every lane.
 *
 * Args:
 *   a: vector.
 *
 * Returns:
 *   the counts.
 */
static inline v512 v512_popcnt16(v512 a) {
    uint16_t x[32];
    v512_storeu(x, a);
    for (int q = 0; q < 32; q++) x[q] = (uint16_t)__builtin_popcount(x[q]);
    return v512_loadu(x);
}

/**
 * Emulation: unsigned lane-wise greater-than.
 *
 * Args:
 *   a, b: operands.
 *
 * Returns:
 *   bit q set when lane q of a is above lane q of b.
 */
static inline k32 v512_gt_epu16(v512 a, v512 b) {
    uint16_t x[32], y[32];
    k32 k = 0;
    v512_storeu(x, a);
    v512_storeu(y, b);
    for (int q = 0; q < 32; q++) k |= (k32)(x[q] > y[q]) << q;
    return k;
}

/**
 * Emulation: lane-wise choice.
 *
 * Args:
 *   k: lane mask.
 *   a: lanes taken where the mask is clear.
 *   b: lanes taken where the mask is set.
 *
 * Returns:
 *   the blended vector.
 */
static inline v512 v512_blend16(k32 k, v512 a, v512 b) {
    uint16_t x[32], y[32];
    v512_storeu(x, a);
    v512_storeu(y, b);
    for (int q = 0; q < 32; q++)
        if (k >> q & 1) x[q] = y[q];
    return v512_loadu(x);
}

/**
 * Emulation: masked saturating add of 16 lanes.
 *
 * Args:
 *   a: vector.
 *   k: lane mask.
 *   b: addend.
 *
 * Returns:
 *   the sums.
 */
static inline __m256i v256_mask_adds16(__m256i a, uint32_t k, __m256i b) {
    uint16_t x[16], y[16];
    _mm256_storeu_si256((__m256i *)x, a);
    _mm256_storeu_si256((__m256i *)y, b);
    for (int q = 0; q < 16; q++)
        if (k >> q & 1) x[q] = (uint16_t)(x[q] + y[q] > 65535 ? 65535 : x[q] + y[q]);
    return _mm256_loadu_si256((const __m256i *)x);
}

#endif
#endif
