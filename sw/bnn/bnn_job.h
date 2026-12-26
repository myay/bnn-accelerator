/* ============================================================================
 * bnn_job.h - one layer job of the BNN accelerator
 *
 * A job computes, for every neuron a = g*M + i of G groups and every input
 * column d of D columns:
 *
 *     out[a][d] = popcount(XNOR(W[a], X[d])) > T[a]
 *
 * W[a] and X[d] have C chunks of N bits. Memory layout (rtl/README.md):
 *   weight block  for g: TC threshold chunks, then for c: for i: W[g*M+i][c]
 *                 (TC = ceil(16*M/N); a threshold chunk holds N/16 signed
 *                 16-bit thresholds, threshold j in bits [16j+15:16j])
 *   inputs        for c: for d: X[d][c]                     (chunk-major)
 *   result        bit k = (g*D + d)*M + i, packed into 64-bit words from
 *                 bit 0; the last word is padded with zeros
 * A chunk is N/64 words of 64 bits, the lower word first.
 *
 * First-layer job (l1 = 1, the first-layer unit rtl/bnn_l1.sv): KH x KW
 * convolution (stride S, zero padding PT/PL at the top/left, pixels outside
 * the image count as 0) of a W x H image of 8-bit pixels (unsigned, or
 * signed if SGN) with CIN channels and +1/-1 weights, Z x Z max-pool
 * (stride Z), threshold per channel; WO x HO output pixels:
 *   s[c](cy,cx)   = sum over ky, kx, ch of (w ? +p : -p),
 *                   p = x(cy*S + ky - PT, cx*S + kx - PL, ch)
 *   out[c](oy,ox) = inv[c] ^ (max of s[c](oy*Z+qy, ox*Z+qx), qy, qx < Z  >  T[c])
 *   w      parameters: thresholds, channel c in bits 32*(c%2)+31.. of word
 *          c/2: bits 23:0 = T[c] (signed), bit 31 = inv[c]; then, from word
 *          ceil(COUT/2), the weights: TG = KH*GPR bytes per channel
 *          (GPR = ceil(KW*CIN/8)), all channels one after the other, byte
 *          ky*GPR+g of a channel = taps 8g..8g+7 of kernel row ky, tap
 *          t = kx*CIN + ch (byte b in bits 8*(b%8)+7.. of word b/8)
 *   x      image: byte (y*W + x)*CIN + ch (little endian, 8 per word)
 *   out    feature map: ceil(COUT/64) words per output pixel, raster order,
 *          channel c in bit c%64 of word c/64, bits >= COUT are 0
 * Limits: CIN 1..4, KH, KW 1..7, S, Z 1..4, PT, PL 0..7, COUT 1..256,
 * W, H, WO, HO 1..4095; ((Z-1)*S + KH)*W*CIN <= line buffer - 8 and
 * ceil(COUT/M)*TG <= weight depth (REG_BNN_L1_LIMITS).
 * ============================================================================ */
#ifndef BNN_JOB_H
#define BNN_JOB_H

#include <stdint.h>

typedef struct {
   const uint64_t *w;     /* weight block */
   const uint64_t *x;     /* inputs */
   uint64_t       *out;   /* result: bnn_owords(M, G, D) words */
   uint32_t        C, G, D;
   uint32_t        l1;          /* 0: layer job, 1: first-layer job (fields below) */
   uint32_t        W, H, CIN, SGN, KH, KW, S, PT, PL, Z, WO, HO, COUT;
} bnn_job_t;

/* sizes in 64-bit words */
static inline uint32_t bnn_tc(uint32_t M, uint32_t N)  { return (16 * M + N - 1) / N; }
static inline uint32_t bnn_wwords(uint32_t M, uint32_t N, uint32_t C, uint32_t G)
{
   return G * (bnn_tc(M, N) + C * M) * (N / 64);
}
static inline uint32_t bnn_xwords(uint32_t N, uint32_t C, uint32_t D) { return C * D * (N / 64); }
static inline uint32_t bnn_owords(uint32_t M, uint32_t G, uint32_t D) { return (G * M * D + 63) / 64; }
/* first-layer job: weight bytes per channel, parameter, image and output words */
static inline uint32_t bnn_l1_tg(uint32_t KH, uint32_t KW, uint32_t CIN) { return KH * ((KW * CIN + 7) / 8); }
static inline uint32_t bnn_l1_pwords(uint32_t COUT, uint32_t KH, uint32_t KW, uint32_t CIN)
{
   return (COUT + 1) / 2 + (COUT * bnn_l1_tg(KH, KW, CIN) + 7) / 8;
}
static inline uint32_t bnn_l1_xwords(uint32_t W, uint32_t H, uint32_t CIN) { return (W * H * CIN + 7) / 8; }
static inline uint32_t bnn_l1_owords(uint32_t WO, uint32_t HO, uint32_t COUT) { return WO * HO * ((COUT + 63) / 64); }
/* output size of a convolution (n inputs, kernel k, stride s, padding p on
 * both sides) followed by a z x z pool */
static inline uint32_t bnn_conv_out(uint32_t n, uint32_t k, uint32_t s, uint32_t p, uint32_t z)
{
   return (n + 2 * p < k) ? 0 : ((n + 2 * p - k) / s + 1) / z;
}

/* runs a job: hardware (driver) or software (bnn_job_sw) */
typedef void (*bnn_run_fn)(const bnn_job_t *job, void *user);

/* Software execution of a job, bit-exact to the core: 16-bit signed
 * accumulator starting at -T, output bit = accumulator > 0.
 * user: pointer to a bnn_cfg_t (M, N of the core). */
typedef struct {
   uint32_t M, N;
} bnn_cfg_t;

void bnn_job_sw(const bnn_job_t *job, void *user);

#endif
