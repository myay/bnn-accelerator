/* ============================================================================
 * bnn_sw.c - software execution of a BNN layer job (bnn_job.h)
 *
 * Reads the weight block and the inputs in the memory layout of the core and
 * writes the result in its output format, so that it can stand in for the
 * accelerator: on the host (check of the layout and of the network code) and
 * in the CPU-only firmware. Arithmetic as in the core (rtl/bnn_core.sv):
 * acc = popcount(chunk 0) - T, acc += popcount(chunk c), all in 16 bits
 * (two's complement), output bit = acc > 0. A first-layer job (job->l1) is
 * computed as the first-layer unit does it (bnn_job.h).
 * ============================================================================ */
#include "bnn_job.h"
#include "bnn_popcount.h"

/* first-layer job, as the first-layer unit (rtl/bnn_l1.sv) */
static void bnn_l1_sw(const bnn_job_t *job)
{
   const uint32_t W = job->W, H = job->H, pool = job->pool;
   const uint32_t wo = pool ? W / 2 : W, ho = pool ? H / 2 : H, nq = pool ? 4 : 1;
   const uint8_t *img = (const uint8_t *)job->x;      /* little endian: pixel p = byte p */

   for (uint32_t oy = 0; oy < ho; oy++)
      for (uint32_t ox = 0; ox < wo; ox++) {
         uint64_t v = 0;
         for (uint32_t c = 0; c < job->CH; c++) {
            uint32_t par = (uint32_t)(job->w[c / 2] >> (32 * (c % 2)));
            int32_t  t = (int16_t)(par >> 16), best = -32768 * 2;
            for (uint32_t q = 0; q < nq; q++) {
               int32_t y = pool ? (int32_t)(2 * oy + q / 2) : (int32_t)oy;
               int32_t x = pool ? (int32_t)(2 * ox + q % 2) : (int32_t)ox;
               int32_t s = 0;
               for (int32_t k = 0; k < 9; k++) {
                  int32_t iy = y + k / 3 - 1, ix = x + k % 3 - 1;
                  if (iy < 0 || iy >= (int32_t)H || ix < 0 || ix >= (int32_t)W) continue;
                  int32_t p = img[iy * W + ix];
                  s += ((par >> k) & 1) ? p : -p;
               }
               if (s > best) best = s;
            }
            if (best > t) v |= 1ULL << c;
         }
         job->out[oy * wo + ox] = v;
      }
}

void bnn_job_sw(const bnn_job_t *job, void *user)
{
   if (job->l1) { bnn_l1_sw(job); return; }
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
               for (uint32_t q = 0; q < wpc; q++) pc += bnn_popcount64(~(w[q] ^ x[q]));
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
