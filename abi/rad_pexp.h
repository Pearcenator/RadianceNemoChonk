/* rad_pexp.h -- an f32 exp every plugin computes to the same bits, host and device.
 *
 * rad_host::exp is (float)exp((double)x): exact to the f32 rounding, but on gfx1201 the double
 * exp runs at 1/32 rate, and an op that needs one an element at prefill (a silu gate over 1536
 * columns a token) pays more for it than for its memory traffic. The device's expf is fast but
 * its last bit is its own. This exp is built from IEEE-754 f32 multiplies and adds alone (no
 * fused multiply-add: every unit that includes it for a bit-exact op is built -ffp-contract=off,
 * as libref and libr4d are) and an exact power-of-two scale, so a host, a vector unit and the card
 * agree on every bit, at the cost of a few multiply-adds.
 *
 *   n = round(x log2 e)   (the 1.5 * 2^23 rounding trick: round to nearest, ties to even)
 *   r = (x - n ln2_hi) - n ln2_lo                       Cody-Waite, ln2_hi exact in 16 bits
 *   e^r = 1 + r + r^2 P(r)                              Cephes expf's degree-5 P, |r| <= ln2 / 2
 *   e^x = e^r 2^n                                       the scale split in two past the normals
 *
 * Accuracy: within one f32 ulp of the exact exp over the normal range (tests/ref_test.cpp
 * pexp_matches_the_double_exp sweeps every 2^-12 step of [-104, 89]); +inf past 88.7228, +0 past
 * -103.98 as the double form gives, a NaN kept NaN.
 */
#ifndef RAD_PEXP_H
#define RAD_PEXP_H

#include <stdint.h>
#include <string.h>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define RAD_PEXP_FN __host__ __device__ static inline
#else
#define RAD_PEXP_FN static inline
#endif

RAD_PEXP_FN float rad_pexp_bits(uint32_t u) {
    float f;
    memcpy(&f, &u, sizeof f);
    return f;
}

/* 2^n for n in [-126, 127], exactly. */
RAD_PEXP_FN float rad_pexp_pow2(int n) { return rad_pexp_bits((uint32_t)(n + 127) << 23); }

RAD_PEXP_FN float rad_pexpf(float x) {
    if (x != x) return x + x;                                 /* NaN */
    if (x > 88.72283935546875f) return rad_pexp_bits(0x7f800000u);
    if (x < -103.97208404541015625f) return 0.0f;
    const float t = x * 1.44269502162933349609375f;            /* log2(e) in f32 */
    const float fn = (t + 12582912.0f) - 12582912.0f;          /* round to nearest even */
    float r = x - fn * 0.693145751953125f;                     /* ln2_hi: 16 significant bits */
    r = r - fn * 1.428606765330187045e-06f;                    /* ln2_lo */
    const float z = r * r;
    float p = 1.9875691500e-4f;
    p = p * r + 1.3981999507e-3f;
    p = p * r + 8.3334519073e-3f;
    p = p * r + 4.1665795894e-2f;
    p = p * r + 1.6666665459e-1f;
    p = p * r + 5.0000001201e-1f;
    p = p * z + r;
    p = p + 1.0f;
    int n = (int)fn;
    if (n > 127) { p = p * rad_pexp_pow2(127); n -= 127; }
    if (n < -126) { p = p * rad_pexp_pow2(-126); n += 126; }
    return p * rad_pexp_pow2(n);
}

/* silu(x) = x / (1 + e^-x) as libref's act_silu writes it, x * (1 / (1 + e^-x)), on rad_pexpf. */
RAD_PEXP_FN float rad_psilu(float x) { return x * (1.0f / (1.0f + rad_pexpf(-x))); }

#endif /* RAD_PEXP_H */
