/* ============================================================================
 * bnn_sw.c - software execution of a BNN layer job (bnn_job.h)
 *
 * Reads the weight block and the inputs in the memory layout of the core and
 * writes the result in its output format, so that it can stand in for the
 * accelerator: on the host (check of the layout and of the network code) and
 * in the CPU-only firmware. Arithmetic as in the core (rtl/bnn_core.sv):
 * acc = popcount(chunk 0) - T, acc += popcount(chunk c), all in 16 bits
 * (two's complement), output bit = acc > 0.
 * ============================================================================ */
#include "bnn_job.h"

static inline uint32_t popcount64(uint64_t v)
{
#if defined(__GNUC__)
   return (uint32_t)__builtin_popcountll(v);
#else
   v = v - ((v >> 1) & 0x5555555555555555ULL);
   v = (v & 0x3333333333333333ULL) + ((v >> 2) & 0x3333333333333333ULL);
   v = (v + (v >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
   return (uint32_t)((v * 0x0101010101010101ULL) >> 56);
#endif
}

void bnn_job_sw(const bnn_job_t *job, void *user)
{
   const bnn_cfg_t *cfg = (const bnn_cfg_t *)user;
   const uint32_t M = cfg->M, wpc = cfg->N / 64, tpc = cfg->N / 16, tc = bnn_tc(cfg->M, cfg->N);
   const uint32_t C = job->C, G = job->G, D = job->D;
   const uint32_t gwords = (tc + C * M) * wpc;     /* words of one group */
   uint32_t k, nout = bnn_owords(M, G, D);

   for (k = 0; k < nout; k++) job->out[k] = 0;     /* padding bits 0 */

   for (uint32_t g = 0; g < G; g++) {
      const uint64_t *blk = job->w + g * gwords;
      for (uint32_t i = 0; i < M; i++) {
         /* threshold i of the group: chunk i / tpc, 16-bit field i % tpc */
         uint32_t j = i % tpc;
         uint64_t tw = blk[(i / tpc) * wpc + j / 4];
         uint16_t t = (uint16_t)(tw >> (16 * (j % 4)));
         for (uint32_t d = 0; d < D; d++) {
            uint16_t acc = (uint16_t)(0u - t);
            for (uint32_t c = 0; c < C; c++) {
               const uint64_t *w = blk + (tc + c * M + i) * wpc;
               const uint64_t *x = job->x + (c * D + d) * wpc;
               uint32_t pc = 0;
               for (uint32_t q = 0; q < wpc; q++) pc += popcount64(~(w[q] ^ x[q]));
               acc = (uint16_t)(acc + pc);
            }
            if ((int16_t)acc > 0) {
               k = (g * D + d) * M + i;
               job->out[k / 64] |= 1ULL << (k % 64);
            }
         }
      }
   }
}
