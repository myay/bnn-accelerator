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
 * ============================================================================ */
#ifndef BNN_JOB_H
#define BNN_JOB_H

#include <stdint.h>

typedef struct {
   const uint64_t *w;     /* weight block */
   const uint64_t *x;     /* inputs */
   uint64_t       *out;   /* result: bnn_owords(M, G, D) words */
   uint32_t        C, G, D;
} bnn_job_t;

/* sizes in 64-bit words */
static inline uint32_t bnn_tc(uint32_t M, uint32_t N)  { return (16 * M + N - 1) / N; }
static inline uint32_t bnn_wwords(uint32_t M, uint32_t N, uint32_t C, uint32_t G)
{
   return G * (bnn_tc(M, N) + C * M) * (N / 64);
}
static inline uint32_t bnn_xwords(uint32_t N, uint32_t C, uint32_t D) { return C * D * (N / 64); }
static inline uint32_t bnn_owords(uint32_t M, uint32_t G, uint32_t D) { return (G * M * D + 63) / 64; }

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
