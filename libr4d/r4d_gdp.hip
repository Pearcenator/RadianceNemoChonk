// r4d_gdp: NemoChonk's gated DeltaProduct (gdp_update, gdp_chunk) on gfx1201. head_k 128, head_v a
// multiple of 32 up to 128, `householder` Householder steps a token, f32 state [slot, H, V, K].
//
// The math is libref/ref_gdp.cpp's (gdp.md §4-§7); see that file for the recurrence and the
// chunked WY form. Per token: g = -exp(A_log) softplus(a + dt_bias), S *= e^g once, then for each
// step j in order u = beta_j (v_j - S k^_j), S += u k^_j^T, and o = S q^ once, with k^ and q^ L2
// normalised in f32 (eps inside the root) and q^ scaled.
//
// Precision. Both kernels keep the state and every product with it in f32 terms, so they agree
// with libref (all-f32) to summation order, not to FLA's bf16 chunk precision (gdp.md §7, §9):
//
//   gdp_update  plain f32 VALU: four lanes a state row, 32 of its columns in each lane's registers.
//   gdp_chunk   WMMA where an operand is exact in bf16 and f32 VALU elsewhere. The raw q and k rows
//               are bf16 inputs, so k_i.k_j and q_i.k_j are exact products on the matrix cores; the
//               L2 norms are folded in afterwards as f32 scalars (k^_i = r_i k_i), never rounded
//               into the operands. The f32 state, and the f32 decayed u fed to the state update, go
//               through the matrix cores as a bf16 pair x = hi + lo (hi = bf16(x), lo =
//               bf16(x - hi)): with k exact on the other side the product loses about 2^-17 of x,
//               two WMMAs where one would lose 2^-9. The triangular solve and the output's u sum
//               are f32 VALU (the solve in four partial sums a row, see the kernel).
//
// Rows of the state are independent: row e's update reads only row e and the shared keys. Both
// kernels split head_v into 32-row slices, a workgroup each, recomputing the per-token keys (the
// chunk kernel its Gram matrices) per slice. At NemoChonk's head_v 64 that doubles the key work
// and doubles the workgroups a decode or one-sequence prefill can spread over.
#include <hip/hip_runtime.h>
#include "r4d.h"
#include "r4d_common.h"
#include "r4d_gdn_args.h"
#include "r4d_gdn_wmma.h"

#define GKD   128               // head_k, compiled in
#define GVS    32               // state rows a workgroup
#define GCL    64               // gdp_chunk's block, in steps
#define GQR    32               // query rows a chunk can hold: 64 steps at householder >= 2
#define GKP   136               // pitch of the bf16 [.][128] LDS rows, in shorts (16-byte rows)
#define GATP   68               // pitch of the solve's f32 A rows, in floats
#define GWTP   72               // pitch of the bf16 [e][step] W' rows, in shorts
#define GMAXN   4               // householder steps a token, at most (ref's GDP_MAX_N)

namespace {

struct GdpArgs {
  const unsigned short *q, *k, *v, *a, *b;
  long qp, kp, vp, ap, bp, op;       // row pitches, in elements
  const float *alog, *dtb;
  float* state;
  long ss0, ss1;                     // slot and head strides of the state, in floats
  long slots;
  const int* sidx;
  long is0, is1, iw;                 // state_idx strides and width
  const int *cu, *acc, *init;
  unsigned short* o;
  int H, V, n, verify;
  float scale, eps;
};

__device__ __forceinline__ float bfv(unsigned short h) {
  return __builtin_bit_cast(float, (unsigned)h << 16);
}
// Round to nearest even, as libref's stores do (r4d_gdn_wmma.h's f2bf rounds half away; the
// outputs here are compared against libref's bytes, and the hi/lo split wants the nearer value).
__device__ __forceinline__ unsigned short bf_rne(float f) {
  unsigned u = __builtin_bit_cast(unsigned, f);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (unsigned short)((u >> 16) | 0x40u);
  u += 0x7fffu + ((u >> 16) & 1u);
  return (unsigned short)(u >> 16);
}
// The same rounding without the NaN guard, for the state's hi/lo split (a NaN state is lost
// either way; the guard was a third of that split's instructions).
__device__ __forceinline__ unsigned short bf_rne_fast(float f) {
  const unsigned u = __builtin_bit_cast(unsigned, f);
  return (unsigned short)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float softplus20(float x) {
  if (x > 20.0f) return x;
  return x > 0.0f ? x + log1pf(expf(-x)) : log1pf(expf(x));
}
__device__ __forceinline__ float sigmoidf_(float x) { return 1.0f / (1.0f + expf(-x)); }
// x / n for the householder counts 1..4 and x < 2^31, without the 64-bit division `long / int`
// compiles to (a hundred VALU instructions; every step's address needs one). 0xAAAAAAAB / 2^33
// is the exact reciprocal of 3 over 32-bit x.
__device__ __forceinline__ int divn(int x, int n) {
  return n == 3 ? (int)(__umulhi((unsigned)x, 0xAAAAAAABu) >> 1) : x >> (n >> 1);
}
__device__ __forceinline__ float wave_sum(float x) {
#pragma unroll
  for (int m = 16; m >= 1; m >>= 1) x += __shfl_xor(x, m, 32);
  return x;
}


// =============================================================================== gdp_update
//
// One workgroup a (32-row slice, head, sequence), four lanes a state row: lane `part` of row e
// holds the row's columns 4(part + 4m) .. +3, m = 0..7 (32 f32), for the sequence's whole run of
// tokens. Interleaving the float4 runs puts a row's four lanes on 64 consecutive bytes, so the
// state loads coalesce and the LDS key reads hit distinct banks. A row's dot product is the lane's
// 32-term sum and two xor shuffles. A token's n keys and its query are normalised once, a wave a
// vector (four columns a lane, one wave reduction), into LDS. One lane a row with all 128 columns
// in registers needed 256 VGPRs and spilled; this form keeps 32 and quadruples the lanes a decode
// step spreads over.
#define UROWL 4                 // lanes a state row
#define UTHR (GVS * UROWL)
__global__ __launch_bounds__(UTHR) void r4d_gdp_update_kernel(GdpArgs g) {
  __shared__ float kn[GMAXN + 1][GKD];          // the n keys, then the query (scaled)
  const int sl = blockIdx.x, h = blockIdx.y, s = blockIdx.z, tid = threadIdx.x;
  const int part = tid & (UROWL - 1), e = sl * GVS + (tid >> 2), w = tid >> 5, lane = tid & 31;
  const int b0 = g.cu[s], e0 = g.cu[s + 1];
  if (e0 <= b0) return;
  const int na = g.acc ? g.acc[s] : 1;
  const int rcol = g.verify ? na - 1 : 0;
  if (rcol < 0 || rcol >= g.iw) return;
  const long read = g.sidx[(long)s * g.is0 + (long)rcol * g.is1];
  unsigned short* orow = g.o + (long)h * g.V + e;
  if (read < 0) {
    if (part == 0)
      for (int t = b0; t < e0; ++t) orow[(long)t * g.op] = 0;
    return;
  }
  if (read >= g.slots) return;
  const bool warm = !g.init || g.init[s] != 0;
  const int n = g.n;
  float S[32];
  const float alog = g.alog[h], dtb = g.dtb[h];
  for (int t = b0; t < e0; ++t) {
    // The row's own scalars first, so their latency hides behind the normalisation.
    float vv[GMAXN], bl[GMAXN];
#pragma unroll
    for (int j = 0; j < GMAXN; ++j) {
      vv[j] = j < n ? bfv(g.v[(long)t * g.vp + (long)(h * n + j) * g.V + e]) : 0.f;
      bl[j] = j < n ? bfv(g.b[(long)t * g.bp + h * n + j]) : 0.f;
    }
    const float ax = bfv(g.a[(long)t * g.ap + h]);
    // The wave's (at most two) key or query vectors, issued before the state's first load: at a
    // decode step the state's address waits on the slot lookup, and these need only cu.
    uint2 kq[2];
#pragma unroll
    for (int zz = 0; zz < 2; ++zz) {
      const int z = w + zz * (UTHR / 32);
      kq[zz] = make_uint2(0u, 0u);
      if (z <= n) {
        const unsigned short* src = z < n ? g.k + (long)t * g.kp + (long)(h * n + z) * GKD
                                          : g.q + (long)t * g.qp + (long)h * GKD;
        kq[zz] = *(const uint2*)(src + lane * 4);
      }
    }
    if (t == b0) {
      const float* sp = g.state + read * g.ss0 + (long)h * g.ss1 + (long)e * GKD;
#pragma unroll
      for (int m = 0; m < 8; ++m) {
        const float4 x = warm ? *(const float4*)(sp + 4 * (part + 4 * m)) : make_float4(0.f, 0.f, 0.f, 0.f);
        S[4 * m] = x.x; S[4 * m + 1] = x.y; S[4 * m + 2] = x.z; S[4 * m + 3] = x.w;
      }
    }
    // ---- the token's keys and query, normalised in f32, into LDS: vector z by wave z % 4
#pragma unroll
    for (int zz = 0; zz < 2; ++zz) {
      const int z = w + zz * (UTHR / 32);
      if (z > n) break;
      const uint2 wv = kq[zz];
      const float x0 = bfv(wv.x & 0xffffu), x1 = bfv(wv.x >> 16);
      const float x2 = bfv(wv.y & 0xffffu), x3 = bfv(wv.y >> 16);
      const float ss = wave_sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
      const float r = (z < n ? 1.0f : g.scale) / sqrtf(ss + g.eps);
      *(float4*)&kn[z][lane * 4] = make_float4(x0 * r, x1 * r, x2 * r, x3 * r);
    }
    __syncthreads();
    // ---- decay once, then the steps in order
    const float alpha = expf(-expf(alog) * softplus20(ax + dtb));
#pragma unroll
    for (int d = 0; d < 32; ++d) S[d] *= alpha;
    for (int j = 0; j < n; ++j) {
      float4 kk[8];
#pragma unroll
      for (int m = 0; m < 8; ++m) kk[m] = *(const float4*)&kn[j][4 * (part + 4 * m)];
      float p0 = 0.f, p1 = 0.f;
#pragma unroll
      for (int m = 0; m < 8; m += 2) {
        p0 = __builtin_fmaf(S[4 * m], kk[m].x, p0);
        p0 = __builtin_fmaf(S[4 * m + 1], kk[m].y, p0);
        p0 = __builtin_fmaf(S[4 * m + 2], kk[m].z, p0);
        p0 = __builtin_fmaf(S[4 * m + 3], kk[m].w, p0);
        p1 = __builtin_fmaf(S[4 * m + 4], kk[m + 1].x, p1);
        p1 = __builtin_fmaf(S[4 * m + 5], kk[m + 1].y, p1);
        p1 = __builtin_fmaf(S[4 * m + 6], kk[m + 1].z, p1);
        p1 = __builtin_fmaf(S[4 * m + 7], kk[m + 1].w, p1);
      }
      float pred = p0 + p1;
      pred += __shfl_xor(pred, 1, 32);
      pred += __shfl_xor(pred, 2, 32);
      const float u = sigmoidf_(bl[j]) * (vv[j] - pred);
#pragma unroll
      for (int m = 0; m < 8; ++m) {
        S[4 * m]     = __builtin_fmaf(u, kk[m].x, S[4 * m]);
        S[4 * m + 1] = __builtin_fmaf(u, kk[m].y, S[4 * m + 1]);
        S[4 * m + 2] = __builtin_fmaf(u, kk[m].z, S[4 * m + 2]);
        S[4 * m + 3] = __builtin_fmaf(u, kk[m].w, S[4 * m + 3]);
      }
    }
    // ---- read once
    {
      float p0 = 0.f, p1 = 0.f;
#pragma unroll
      for (int m = 0; m < 8; m += 2) {
        const float4 q0 = *(const float4*)&kn[n][4 * (part + 4 * m)];
        const float4 q1 = *(const float4*)&kn[n][4 * (part + 4 * m + 4)];
        p0 = __builtin_fmaf(S[4 * m], q0.x, p0);
        p0 = __builtin_fmaf(S[4 * m + 1], q0.y, p0);
        p0 = __builtin_fmaf(S[4 * m + 2], q0.z, p0);
        p0 = __builtin_fmaf(S[4 * m + 3], q0.w, p0);
        p1 = __builtin_fmaf(S[4 * m + 4], q1.x, p1);
        p1 = __builtin_fmaf(S[4 * m + 5], q1.y, p1);
        p1 = __builtin_fmaf(S[4 * m + 6], q1.z, p1);
        p1 = __builtin_fmaf(S[4 * m + 7], q1.w, p1);
      }
      float o = p0 + p1;
      o += __shfl_xor(o, 1, 32);
      o += __shfl_xor(o, 2, 32);
      if (part == 0) orow[(long)t * g.op] = bf_rne(o);
    }
    // ---- verify: every candidate's state to its own column; prefill: the last token's to col 0
    const int wcol = g.verify ? t - b0 : 0;
    if ((g.verify || t + 1 == e0) && wcol < g.iw) {
      const long wr = g.sidx[(long)s * g.is0 + (long)wcol * g.is1];
      if (wr >= 0 && wr < g.slots) {
        float* sp = g.state + wr * g.ss0 + (long)h * g.ss1 + (long)e * GKD;
#pragma unroll
        for (int m = 0; m < 8; ++m)
          *(float4*)(sp + 4 * (part + 4 * m)) =
              make_float4(S[4 * m], S[4 * m + 1], S[4 * m + 2], S[4 * m + 3]);
      }
    }
    __syncthreads();                 // the next token's keys overwrite kn
  }
}

// =============================================================================== gdp_chunk
//
// One workgroup (8 waves) a (32-row slice, head, sequence), walking the sequence's steps (n a
// token) in blocks of 64. Within a block entering with state H0, step i with raw key k_i, norm
// factor r_i (k^_i = r_i k_i), beta_i and decay prefix G_i (log decays of the block's steps up to
// and including i; only a token's first step carries one):
//
//   R    = K H0^T                       WMMA, K raw bf16, H0 as hi + lo        [64 x 32]
//   u_i  = beta_i (v_i - e^{G_i} r_i R_i)                                       right-hand side
//   A_ij = beta_i r_i r_j (k_i.k_j) e^{G_i - G_j}, i > j                        WMMA Gram, exact
//   (I + A) U = u                       blocked forward substitution, f32
//   O_q  = e^{G_q} r_q (q.H0) + sum_{j<=q} r_q r_j (q.k_j) e^{G_q - G_j} U_j   WMMA dots, f32 sum
//   H    = e^{G_last} H0 + sum_i (e^{G_last - G_i} r_i U_i) k_i^T              WMMA, U' as hi + lo
//
// (q's r_q includes `scale`.) Every exponent is <= 0: G is non-increasing in i, and steps past
// the sequence's end carry no decay, so G there is the block's last value. The state stays in
// f32 WMMA accumulators across blocks, held transposed (C[m = key dim][n = value row]) so its
// per-block hi/lo copy into LDS and its final store are contiguous 8-element runs per lane.
//
// The block's global reads (keys, queries, the R tile's values, the decay and beta logits) are
// issued one block ahead into registers and land in LDS at the next block's start, so their
// latency hides behind a whole block of work.
//
// The solve runs in 16-row blocks (see there); one wave substituting all 64 rows alone, one
// subtraction at a time, was 45% of the kernel.

struct ChunkSmem {
  unsigned short kr[GCL][GKP];                       // raw keys, zero past the sequence's end
  union {
    unsigned short qr[GQR][GKP];                     // raw queries (a token's last step only)
    float oacc[GQR][GVS];                            // then e^{G_q} r_q q.H0, the output's start
  } q;
  union {
    struct { unsigned short hi[GVS][GKP], lo[GVS][GKP]; } h0;   // the entering state
    float a[GCL][GATP];                                         // then A, row-major
    struct { unsigned short hi[GVS][GWTP], lo[GVS][GWTP]; } wt; // then U'^T for the state
  } x;
  float u[GCL][GVS];                                 // right-hand side, then U
  float pm[GQR][GCL];                                // the output's decayed q.k weights
  // The decay prefix G (scanned in f64, as libref accumulates it) as a float pair gh + gl, so
  // G_i - G_j = (gh_i - gh_j) + (gl_i - gl_j) keeps the difference's own precision even when G
  // itself is thousands of nats (a strongly decaying head), with no f64 in the pairwise exps.
  float gh[GCL], gl[GCL];
  float eg[GCL];                                     // e^{G_i}
  float wsc[GCL];                                    // e^{G_last - G_i} r_i
  float r[GCL], beta[GCL], rq[GQR];
  float egq[GQR];                                    // e^{G_q} r_q
  int qstep[GQR];                                    // the block step of query row q, or -1
  int qtok[GQR];                                     // and its token
};

__global__ __launch_bounds__(256) void r4d_gdp_chunk_kernel(GdpArgs g) {
  __shared__ ChunkSmem sm;
  const int sl = blockIdx.x, h = blockIdx.y, s = blockIdx.z;
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, lo = lane & 15, hi = lane >> 4;
  const int b0 = g.cu[s], e0 = g.cu[s + 1];
  if (e0 <= b0 || g.iw < 1) return;
  const int n = g.n;
  const long slot = g.sidx[(long)s * g.is0];
  if (slot < 0) {
    // No state: zero output for this slice's columns of every row, nothing written.
    for (int idx = tid; idx < (e0 - b0) * GVS; idx += 256)
      g.o[(long)(b0 + idx / GVS) * g.op + (long)h * g.V + sl * GVS + idx % GVS] = 0;
    return;
  }
  if (slot >= g.slots) return;
  const bool warm = !g.init || g.init[s] != 0;
  const long sbase = slot * g.ss0 + (long)h * g.ss1;

  // State tiles: wave w owns key dims [16w, 16w+16), both 16-row value tiles. Lane holds
  // C[m = 16w + 8hi + r][n = 16et + lo], r = 0..7: rows e = sl*32 + 16et + lo, dims 16w+8hi+r.
  v8f St[2];
#pragma unroll
  for (int et = 0; et < 2; ++et) {
    const int e = sl * GVS + et * 16 + lo, d0 = w * 16 + 8 * hi;
    if (warm) {
      const float* sp = g.state + sbase + (long)e * GKD + d0;
      const float4 a = *(const float4*)sp, b = *(const float4*)(sp + 4);
      St[et][0] = a.x; St[et][1] = a.y; St[et][2] = a.z; St[et][3] = a.w;
      St[et][4] = b.x; St[et][5] = b.y; St[et][6] = b.z; St[et][7] = b.w;
    } else {
#pragma unroll
      for (int r = 0; r < 8; ++r) St[et][r] = 0.f;
    }
  }

  const int steps = (e0 - b0) * n;
  // The head's decay constants, loaded once: read in the block loop they put a global latency in
  // front of every block's barrier.
  const float neg_ea = -expf(g.alog[h]), dtb = g.dtb[h];
  // ---- the one-block-ahead global reads. Thread roles (fixed):
  //   keys     row tid >> 2, columns 32 (tid & 3) .. +31            pk[4]
  //   queries  query row tid >> 3, columns 16 (tid & 7) .. +15      pq[2]
  //   values   the R tile's: steps 16(w >> 1) + 8hi + r, row 16(w & 1) + lo   pv[8]
  //   logits   wave 0: decay logits a of steps 2 lane, +1; wave 1: beta logits b    pl[2]
  // Raw u16 values each in a 32-bit register, converted at use: packed two to a register, the
  // second (d16_hi) load must wait for the first, and each such wait exposed a full global
  // latency inside the fetch (2.5 us a block).
  uint4 pk[4], pq[2];
  unsigned pv[8], pl[2];
  const int krow = tid >> 2, kpart = tid & 3, qrow = tid >> 3, qpart = tid & 7;
  auto fetch = [&](int c0) {
    const int Lc = (int)(steps - c0 < GCL ? steps - c0 : GCL);
#pragma unroll
    for (int c = 0; c < 4; ++c) pk[c] = make_uint4(0u, 0u, 0u, 0u);
    if (krow < Lc) {
      const int st = c0 + krow, tq = divn(st, n);
      const unsigned short* kp = g.k + (long)(b0 + tq) * g.kp +
                                 (long)(h * n + (st - tq * n)) * GKD + kpart * 32;
#pragma unroll
      for (int c = 0; c < 4; ++c) pk[c] = *(const uint4*)(kp + 8 * c);
    }
    pq[0] = pq[1] = make_uint4(0u, 0u, 0u, 0u);
    {
      const int i = n - 1 - (c0 - divn(c0, n) * n) + qrow * n;
      if (i < Lc) {
        const unsigned short* qp = g.q + (long)(b0 + divn(c0 + i, n)) * g.qp + (long)h * GKD + qpart * 16;
        pq[0] = *(const uint4*)qp;
        pq[1] = *(const uint4*)(qp + 8);
      }
    }
    {
      // Eight consecutive steps: one division, then the token and step advance by counting.
      const int i0 = (w >> 1) * 16 + 8 * hi, st0 = c0 + i0;
      int tq = divn(st0, n), j = st0 - tq * n;
      const unsigned short* vb = g.v + (long)h * n * g.V + sl * GVS + (w & 1) * 16 + lo;
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        pv[r] = i0 + r < Lc ? __builtin_nontemporal_load(&vb[(long)(b0 + tq) * g.vp + j * g.V]) : 0u;
        if (++j == n) { j = 0; ++tq; }
      }
    }
    if (w < 2) {
#pragma unroll
      for (int z = 0; z < 2; ++z) {
        const int i = 2 * lane + z;
        pl[z] = 0u;
        if (i < Lc) {
          const int st = c0 + i, tq = divn(st, n);
          const int t = b0 + tq, j = st - tq * n;
          if (w == 1) pl[z] = g.b[(long)t * g.bp + h * n + j];
          else if (j == 0) pl[z] = g.a[(long)t * g.ap + h];
        }
      }
    }
  };
  fetch(0);

  for (int c0 = 0; c0 < steps; c0 += GCL) {
    const int Lc = (int)(steps - c0 < GCL ? steps - c0 : GCL);
    // ======================================================= P0: stage the block
    // (a) the entering state as a bf16 pair
#pragma unroll
    for (int et = 0; et < 2; ++et) {
      const int er = et * 16 + lo, d0 = w * 16 + 8 * hi;
      unsigned short hv[8], lv[8];
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const float x = St[et][r];
        hv[r] = bf_rne_fast(x);
        lv[r] = bf_rne_fast(x - bfv(hv[r]));
      }
      *(uint4*)&sm.x.h0.hi[er][d0] = make_uint4(hv[0] | (unsigned)hv[1] << 16, hv[2] | (unsigned)hv[3] << 16,
                                                hv[4] | (unsigned)hv[5] << 16, hv[6] | (unsigned)hv[7] << 16);
      *(uint4*)&sm.x.h0.lo[er][d0] = make_uint4(lv[0] | (unsigned)lv[1] << 16, lv[2] | (unsigned)lv[3] << 16,
                                                lv[4] | (unsigned)lv[5] << 16, lv[6] | (unsigned)lv[7] << 16);
    }
    // (b) the keys and their norm factors
    {
      float ss = 0.f;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const unsigned wv[4] = { pk[c].x, pk[c].y, pk[c].z, pk[c].w };
#pragma unroll
        for (int z = 0; z < 4; ++z) {
          const float x0 = bfv(wv[z] & 0xffffu), x1 = bfv(wv[z] >> 16);
          ss += x0 * x0 + x1 * x1;
        }
        *(uint4*)&sm.kr[krow][kpart * 32 + 8 * c] = pk[c];
      }
      ss += __shfl_xor(ss, 1, 32);
      ss += __shfl_xor(ss, 2, 32);
      if (kpart == 0) sm.r[krow] = krow < Lc ? 1.0f / sqrtf(ss + g.eps) : 0.f;
    }
    // (c) the queries
    {
      const int i = n - 1 - (c0 - divn(c0, n) * n) + qrow * n;
      const bool ok = i < Lc;
      float ss = 0.f;
#pragma unroll
      for (int c = 0; c < 2; ++c) {
        const unsigned wv[4] = { pq[c].x, pq[c].y, pq[c].z, pq[c].w };
#pragma unroll
        for (int z = 0; z < 4; ++z) {
          const float x0 = bfv(wv[z] & 0xffffu), x1 = bfv(wv[z] >> 16);
          ss += x0 * x0 + x1 * x1;
        }
        *(uint4*)&sm.q.qr[qrow][qpart * 16 + 8 * c] = pq[c];
      }
      ss += __shfl_xor(ss, 1, 32);
      ss += __shfl_xor(ss, 2, 32);
      ss += __shfl_xor(ss, 4, 32);
      if (qpart == 0) {
        sm.rq[qrow] = ok ? g.scale / sqrtf(ss + g.eps) : 0.f;
        sm.qstep[qrow] = ok ? i : -1;
        sm.qtok[qrow] = ok ? b0 + divn(c0 + i, n) : 0;
      }
    }
    // (d) wave 0: the decay prefix, two steps a lane, scanned in f64; (e) wave 1: the betas
    if (w == 0) {
      float gs[2];
#pragma unroll
      for (int z = 0; z < 2; ++z) {
        const int i = 2 * lane + z;
        const int st = c0 + i;
        gs[z] = (i < Lc && st - divn(st, n) * n == 0)
                    ? neg_ea * softplus20(bfv((unsigned short)pl[z]) + dtb) : 0.f;
      }
      const double l0 = (double)gs[0], l1 = l0 + (double)gs[1];
      double inc = l1;
#pragma unroll
      for (int m = 1; m < 32; m <<= 1) {
        const double y = __shfl_up(inc, m, 32);
        if (lane >= m) inc += y;
      }
      const double ex = inc - l1;
      const double G0 = ex + l0, G1 = ex + l1;
      const float h0f = (float)G0, h1f = (float)G1;
      sm.gh[2 * lane] = h0f;
      sm.gh[2 * lane + 1] = h1f;
      sm.gl[2 * lane] = (float)(G0 - (double)h0f);
      sm.gl[2 * lane + 1] = (float)(G1 - (double)h1f);
      sm.eg[2 * lane] = expf(h0f);
      sm.eg[2 * lane + 1] = expf(h1f);
    } else if (w == 1) {
#pragma unroll
      for (int z = 0; z < 2; ++z) {
        const int i = 2 * lane + z;
        sm.beta[i] = i < Lc ? sigmoidf_(bfv((unsigned short)pl[z])) : 0.f;
      }
    }
    unsigned vcur[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) vcur[r] = pv[r];
    lds_barrier();
    // The next block's reads, in flight through this one's work.
    if (c0 + GCL < steps) fetch(c0 + GCL);
    // Per-step factors that need G_last or r (both written above): read after barrier (2) below.
    if (w == 7) {
      const float lh = sm.gh[GCL - 1], ll = sm.gl[GCL - 1];
#pragma unroll
      for (int z = 0; z < 2; ++z) {
        const int i = 2 * lane + z;
        sm.wsc[i] = expf((lh - sm.gh[i]) + (ll - sm.gl[i])) * sm.r[i];
      }
    } else if (w == 6) {
      const int sq = sm.qstep[lane];
      sm.egq[lane] = sq >= 0 ? expf(sm.gh[sq] + sm.gl[sq]) * sm.rq[lane] : 0.f;
    }

    // ======================================================= P1: the block's matrix-core work
    // R tile (wave w: steps 16(w>>1).., rows 16(w&1)..) with the right-hand side in its epilogue.
    {
      const int mt = w >> 1, nt = w & 1;
      v8f acc = {};
#pragma unroll
      for (int ks = 0; ks < GKD / 16; ++ks) {
        const v8bf a = frag(&sm.kr[0][0], GKP, mt * 16, ks * 16, lane);
        acc = mma(a, frag(&sm.x.h0.hi[0][0], GKP, nt * 16, ks * 16, lane), acc);
        acc = mma(a, frag(&sm.x.h0.lo[0][0], GKP, nt * 16, ks * 16, lane), acc);
      }
      const int el = nt * 16 + lo;
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int i = mt * 16 + 8 * hi + r;
        sm.u[i][el] = sm.beta[i] * (bfv((unsigned short)vcur[r]) - sm.eg[i] * (sm.r[i] * acc[r]));
      }
    }
    // q.H0 tiles (waves 0-3), held in registers until the queries' LDS is free.
    v8f qh = {};
    if (w < 4) {
      const int mq = w >> 1, nt = w & 1;
#pragma unroll
      for (int ks = 0; ks < GKD / 16; ++ks) {
        const v8bf a = frag(&sm.q.qr[0][0], GKP, mq * 16, ks * 16, lane);
        qh = mma(a, frag(&sm.x.h0.hi[0][0], GKP, nt * 16, ks * 16, lane), qh);
        qh = mma(a, frag(&sm.x.h0.lo[0][0], GKP, nt * 16, ks * 16, lane), qh);
      }
    }
    // The Gram tiles: ten lower tiles of k.k (A), then eight of q.k (the output's weights).
    v8f gt[3];
#pragma unroll
    for (int z = 0; z < 3; ++z) {
      const int ti = w + 8 * z;
      gt[z] = (v8f){};
      if (ti >= 18) continue;
      int amt, ant;
      const unsigned short* asrc;
      if (ti < 10) {
        // (0,0) (1,0) (1,1) (2,0) (2,1) (2,2) (3,0) (3,1) (3,2) (3,3)
        amt = ti < 1 ? 0 : ti < 3 ? 1 : ti < 6 ? 2 : 3;
        ant = ti - (amt * (amt + 1)) / 2;
        asrc = &sm.kr[0][0];
      } else {
        amt = (ti - 10) >> 2;
        ant = (ti - 10) & 3;
        asrc = &sm.q.qr[0][0];
      }
#pragma unroll
      for (int ks = 0; ks < GKD / 16; ++ks)
        gt[z] = mma(frag(asrc, GKP, amt * 16, ks * 16, lane),
                    frag(&sm.kr[0][0], GKP, ant * 16, ks * 16, lane), gt[z]);
    }
    lds_barrier();                                            // H0 and the queries are dead

    // ======================================================= P2: A, the output weights, q.H0
#pragma unroll
    for (int z = 0; z < 3; ++z) {
      const int ti = w + 8 * z;
      if (ti >= 18) continue;
      if (ti < 10) {
        const int amt = ti < 1 ? 0 : ti < 3 ? 1 : ti < 6 ? 2 : 3;
        const int ant = ti - (amt * (amt + 1)) / 2;
        const int j = ant * 16 + lo;
        const float ghj = sm.gh[j], glj = sm.gl[j], rj = sm.r[j];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          const int i = amt * 16 + 8 * hi + r;
          if (i > j)
            sm.x.a[i][j] = sm.beta[i] * (sm.r[i] * rj * gt[z][r]) *
                           expf((sm.gh[i] - ghj) + (sm.gl[i] - glj));
        }
      } else {
        const int mq = (ti - 10) >> 2, ant = (ti - 10) & 3;
        const int j = ant * 16 + lo;
        const float ghj = sm.gh[j], glj = sm.gl[j], rj = sm.r[j];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          const int qi = mq * 16 + 8 * hi + r;
          const int sq = sm.qstep[qi];
          float pv2 = 0.f;
          if (sq >= 0 && j <= sq)
            pv2 = sm.rq[qi] * rj * gt[z][r] * expf((sm.gh[sq] - ghj) + (sm.gl[sq] - glj));
          sm.pm[qi][j] = pv2;
        }
      }
    }
    if (w < 4) {
      const int mq = w >> 1, nt = w & 1, el = nt * 16 + lo;
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const int qi = mq * 16 + 8 * hi + r;
        sm.q.oacc[qi][el] = sm.egq[qi] * qh[r];
      }
    }
    lds_barrier();
    // ---- the solve, (I + A) U = u, in 16-row blocks. Every wave substitutes the diagonal block
    // itself (the same arithmetic, so the same values) and keeps it in registers, then subtracts
    // it from its own share of the later rows: one barrier a block. A row's sum over earlier rows
    // runs in four partial sums, so the substitution's dependency chain is a quarter of libref's
    // one-at-a-time order (equal to it up to summation order, as gdp_chunk's contract allows).
#pragma unroll
    for (int bb = 0; bb < GCL / 16; ++bb) {
      float Rb[16];
#pragma unroll
      for (int r = 0; r < 16; ++r) Rb[r] = sm.u[16 * bb + r][lane];
#pragma unroll
      for (int rr = 1; rr < 16; ++rr) {
        float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
#pragma unroll
        for (int q4 = 0; q4 * 4 < rr; ++q4) {
          const float4 a = *(const float4*)&sm.x.a[16 * bb + rr][16 * bb + 4 * q4];
          if (4 * q4 + 0 < rr) p0 = __builtin_fmaf(a.x, Rb[4 * q4 + 0], p0);
          if (4 * q4 + 1 < rr) p1 = __builtin_fmaf(a.y, Rb[4 * q4 + 1], p1);
          if (4 * q4 + 2 < rr) p2 = __builtin_fmaf(a.z, Rb[4 * q4 + 2], p2);
          if (4 * q4 + 3 < rr) p3 = __builtin_fmaf(a.w, Rb[4 * q4 + 3], p3);
        }
        Rb[rr] = Rb[rr] - ((p0 + p1) + (p2 + p3));
      }
      if (bb < GCL / 16 - 1) {
        for (int i = 16 * (bb + 1) + w; i < GCL; i += 8) {
          float p0 = 0.f, p1 = 0.f, p2 = 0.f, p3 = 0.f;
#pragma unroll
          for (int q4 = 0; q4 < 4; ++q4) {
            const float4 a = *(const float4*)&sm.x.a[i][16 * bb + 4 * q4];
            p0 = __builtin_fmaf(a.x, Rb[4 * q4], p0);
            p1 = __builtin_fmaf(a.y, Rb[4 * q4 + 1], p1);
            p2 = __builtin_fmaf(a.z, Rb[4 * q4 + 2], p2);
            p3 = __builtin_fmaf(a.w, Rb[4 * q4 + 3], p3);
          }
          sm.u[i][lane] = sm.u[i][lane] - ((p0 + p1) + (p2 + p3));
        }
      }
      lds_barrier();
      // Only now, once every wave has read the block's right-hand side: its finished rows.
      if (w == 0) {
#pragma unroll
        for (int r = 0; r < 16; ++r) sm.u[16 * bb + r][lane] = Rb[r];
      }
    }
    lds_barrier();

    // ======================================================= P3: outputs, and U' for the state
    {
      // Thread (wave w, lane e): query rows 4w .. 4w+3.
      float oa[4];
#pragma unroll
      for (int c = 0; c < 4; ++c) oa[c] = sm.q.oacc[4 * w + c][lane];
#pragma unroll 4
      for (int j = 0; j < GCL; j += 4) {
        const float u0 = sm.u[j][lane], u1 = sm.u[j + 1][lane];
        const float u2 = sm.u[j + 2][lane], u3 = sm.u[j + 3][lane];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const float4 p = *(const float4*)&sm.pm[4 * w + c][j];
          oa[c] = oa[c] + p.x * u0;
          oa[c] = oa[c] + p.y * u1;
          oa[c] = oa[c] + p.z * u2;
          oa[c] = oa[c] + p.w * u3;
        }
      }
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int qi = 4 * w + c, sq = sm.qstep[qi];
        if (sq >= 0) {
          const int t = sm.qtok[qi];
          g.o[(long)t * g.op + (long)h * g.V + sl * GVS + lane] = bf_rne(oa[c]);
        }
      }
    }
    {
#pragma unroll
      for (int c = 0; c < 8; ++c) {
        const int i = w + 8 * c, e = lane;
        const float wv = sm.wsc[i] * sm.u[i][e];
        const unsigned short wh = bf_rne_fast(wv);
        sm.x.wt.hi[e][i] = wh;
        sm.x.wt.lo[e][i] = bf_rne_fast(wv - bfv(wh));
      }
    }
    lds_barrier();

    // ======================================================= P4: the state
    {
      const float el = sm.eg[GCL - 1];
#pragma unroll
      for (int et = 0; et < 2; ++et)
#pragma unroll
        for (int r = 0; r < 8; ++r) St[et][r] *= el;
#pragma unroll
      for (int ks = 0; ks < GCL / 16; ++ks) {
        const v8bf a = fragT(&sm.kr[0][0], GKP, w * 16, ks * 16, lane);   // K^T: m = key dim
#pragma unroll
        for (int et = 0; et < 2; ++et) {
          St[et] = mma(a, frag(&sm.x.wt.hi[0][0], GWTP, et * 16, ks * 16, lane), St[et]);
          St[et] = mma(a, frag(&sm.x.wt.lo[0][0], GWTP, et * 16, ks * 16, lane), St[et]);
        }
      }
    }
    lds_barrier();                                            // kr and wt are restaged next block
  }

  // The final state, to the slot it was read from.
#pragma unroll
  for (int et = 0; et < 2; ++et) {
    const int e = sl * GVS + et * 16 + lo, d0 = w * 16 + 8 * hi;
    float* sp = g.state + sbase + (long)e * GKD + d0;
    *(float4*)sp = make_float4(St[et][0], St[et][1], St[et][2], St[et][3]);
    *(float4*)(sp + 4) = make_float4(St[et][4], St[et][5], St[et][6], St[et][7]);
  }
}

// =============================================================================== the shim
//
// Operands: q k v a b A_log dt_bias state state_idx cu [num_accepted] [has_init] o; gdp_chunk has
// no num_accepted. A token operand is a [T, width] row view with its own row pitch and dense
// elements (the conv output's [q|k|v] column slices, the [a|b] projection's).
enum { GP_Q = 0, GP_K, GP_V, GP_A, GP_B, GP_ALOG, GP_DTB, GP_STATE, GP_IDX, GP_CU };

/* The row pitch of a [T, ...] operand whose trailing axes are dense and multiply to `width`,
 * or -1. */
long long gdp_rows(const RadTensor* t, long long T, long long width) {
  if (!t || !t->data || t->rank < 1 || t->shape[0] != T) return -1;
  long long inner = 1;
  for (uint32_t i = 1; i < t->rank; ++i) inner *= t->shape[i];
  if (t->rank == 1) inner = 1;
  if (inner != width) return -1;
  long long span = 1;
  for (int i = (int)t->rank - 1; i >= 1; --i) {
    if (t->shape[i] != 1 && t->stride[i] != span) return -1;
    span *= t->shape[i];
  }
  return t->rank >= 2 ? t->stride[0] : width;
}

bool aligned(const void* p, unsigned bytes) { return ((uintptr_t)p % bytes) == 0; }

int gdp_launch(const RadArgs* a, RadStream s, bool chunk) {
  const int n_opd = chunk ? 12 : 13;
  if (!a || a->n_t < n_opd) return R4D_NO(RAD_E_INVAL);
  for (int i = 0; i < 10; ++i)
    if (!r4d_opt(a, i)) return R4D_NO(RAD_E_INVAL);
  const RadTensor* o = r4d_opt(a, n_opd - 1);
  if (!o) return R4D_NO(RAD_E_INVAL);
  const RadTensor* acc = chunk ? nullptr : r4d_opt(a, 10);
  const RadTensor* init = r4d_opt(a, chunk ? 10 : 11);

  GdpArgs g{};
  const long long H = r4d_geti_or(a, "heads", 0), K = r4d_geti_or(a, "head_k", 0),
                  V = r4d_geti_or(a, "head_v", 0), n = r4d_geti_or(a, "householder", 0);
  if (K != GKD || V < GVS || V > 128 || V % GVS || n < (chunk ? 2 : 1) || n > GMAXN || H < 1 ||
      H > 65535)
    return R4D_NO(RAD_E_SHAPE);
  if (!chunk) {
    const char* mode = r4d_gets(a, "mode");
    if (!mode) return R4D_NO(RAD_E_INVAL);
    if (!std::strcmp(mode, "verify")) g.verify = 1;
    else if (std::strcmp(mode, "prefill")) return R4D_NO(RAD_E_INVAL);
  }
  g.scale = (float)r4d_getf(a, "scale", 1.0);
  g.eps = (float)r4d_getf(a, "l2_eps", 1e-6);
  if (!std::isfinite(g.scale) || !std::isfinite(g.eps) || g.eps <= 0) return R4D_NO(RAD_E_SHAPE);

  const RadTensor *q = r4d_opt(a, GP_Q), *k = r4d_opt(a, GP_K), *v = r4d_opt(a, GP_V),
                  *ga = r4d_opt(a, GP_A), *gb = r4d_opt(a, GP_B), *al = r4d_opt(a, GP_ALOG),
                  *dt = r4d_opt(a, GP_DTB), *st = r4d_opt(a, GP_STATE), *idx = r4d_opt(a, GP_IDX),
                  *cu = r4d_opt(a, GP_CU);
  R4D_DT(q, RAD_BF16); R4D_DT(k, RAD_BF16); R4D_DT(v, RAD_BF16); R4D_DT(ga, RAD_BF16);
  R4D_DT(gb, RAD_BF16); R4D_DT(o, RAD_BF16); R4D_DT(al, RAD_F32); R4D_DT(dt, RAD_F32);
  R4D_DT(st, RAD_F32);  R4D_DT(idx, RAD_I32); R4D_DT(acc, RAD_I32); R4D_DT(init, RAD_I32);
  int N = 0;
  if (const int rc = seqs_of(cu, &N); rc != RAD_OK) return rc;
  if (N > 65535) return R4D_NO(RAD_E_SHAPE);
  const long long T = q->rank >= 1 ? q->shape[0] : 0;
  /* Steps (T * householder) and their per-sequence offsets are 32-bit in the kernels. */
  if (T < 1 || T * n >= (1LL << 31)) return R4D_NO(RAD_E_SHAPE);
  const long long qp = gdp_rows(q, T, H * K), kp = gdp_rows(k, T, H * n * K),
                  vp = gdp_rows(v, T, H * n * V), ap = gdp_rows(ga, T, H),
                  bp = gdp_rows(gb, T, H * n), op = gdp_rows(o, T, H * V);
  if (qp < 0 || kp < 0 || vp < 0 || ap < 0 || bp < 0 || op < 0) return R4D_NO(RAD_E_STRIDE);
  /* q and k are read in 16-byte (chunk) or 8-byte (update) runs. */
  if (!aligned(q->data, 16) || !aligned(k->data, 16) || qp % 8 || kp % 8)
    return R4D_NO(RAD_E_STRIDE);
  if (r4d_numel(al) != H || r4d_numel(dt) != H || !r4d_contig(al) || !r4d_contig(dt))
    return R4D_NO(RAD_E_SHAPE);
  if (st->rank != 4 || st->shape[1] != H || st->shape[2] != V || st->shape[3] != K)
    return R4D_NO(RAD_E_SHAPE);
  /* A state row is 128 dense floats, read and written as float4s. */
  if (st->stride[3] != 1 || st->stride[2] != K || st->stride[0] % 4 || st->stride[1] % 4 ||
      !aligned(st->data, 16))
    return R4D_NO(RAD_E_STRIDE);
  if (idx->rank != 2 || idx->shape[0] < N || idx->shape[1] < 1) return R4D_NO(RAD_E_SHAPE);
  if ((acc && (r4d_numel(acc) < N || acc->stride[acc->rank - 1] != 1)) ||
      (init && (r4d_numel(init) < N || init->stride[init->rank - 1] != 1)))
    return R4D_NO(RAD_E_SHAPE);

  g.q = (const unsigned short*)q->data;  g.k = (const unsigned short*)k->data;
  g.v = (const unsigned short*)v->data;  g.a = (const unsigned short*)ga->data;
  g.b = (const unsigned short*)gb->data; g.o = (unsigned short*)o->data;
  g.qp = qp; g.kp = kp; g.vp = vp; g.ap = ap; g.bp = bp; g.op = op;
  g.alog = (const float*)al->data; g.dtb = (const float*)dt->data;
  g.state = (float*)st->data; g.ss0 = st->stride[0]; g.ss1 = st->stride[1]; g.slots = st->shape[0];
  g.sidx = (const int*)idx->data; g.is0 = idx->stride[0]; g.is1 = idx->stride[1];
  g.iw = idx->shape[1];
  g.cu = (const int*)cu->data;
  g.acc = acc ? (const int*)acc->data : nullptr;
  g.init = init ? (const int*)init->data : nullptr;
  g.H = (int)H; g.V = (int)V; g.n = (int)n;

  const dim3 grid((unsigned)(V / GVS), (unsigned)H, (unsigned)N);
  if (chunk)
    hipLaunchKernelGGL(r4d_gdp_chunk_kernel, grid, dim3(256), 0, (hipStream_t)s, g);
  else
    hipLaunchKernelGGL(r4d_gdp_update_kernel, grid, dim3(UTHR), 0, (hipStream_t)s, g);
  return hipGetLastError() == hipSuccess ? RAD_OK : R4D_NO(RAD_E_DEVICE);
}

}  // namespace

extern "C" int r4d_rad_gdp_update(const RadArgs* a, RadStream s) { return gdp_launch(a, s, false); }
extern "C" int r4d_rad_gdp_chunk(const RadArgs* a, RadStream s) { return gdp_launch(a, s, true); }
