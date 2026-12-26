/* ============================================================================
 * bnn_layer.c - layers of a BNN as jobs of the accelerator (bnn_layer.h)
 * ============================================================================ */
#include "bnn_layer.h"

static uint32_t umin(uint32_t a, uint32_t b) { return a < b ? a : b; }

uint32_t bnn_conv_wpj(const bnn_conv_t *c, const bnn_hw_t *hw)
{
   uint32_t C = bnn_conv_c(c, hw->N), G = c->COUT / hw->M, z2 = c->Z * c->Z;
   uint32_t d = umin(hw->R, hw->XB_DEPTH / C);
   d = umin(d, hw->OB_BITS / hw->M / G);
   return d / z2;
}

uint32_t bnn_conv_run(const bnn_conv_t *c, const bnn_hw_t *hw, const uint64_t *in, uint64_t *out,
                      bnn_run_fn run, void *user)
{
   uint32_t wpj = bnn_conv_wpj(c, hw), total = c->WO * c->HO, cgo = (c->COUT + 63) / 64, jobs = 0;
   if (wpj == 0 || c->COUT % hw->M != 0) return 0;
   for (uint32_t p0 = 0; p0 < total; p0 += wpj) {
      uint32_t n = umin(wpj, total - p0);
      bnn_job_t job = {0};
      job.w = c->w;
      job.x = in;
      job.out = out + p0 * cgo;
      job.C = bnn_conv_c(c, hw->N);
      job.G = c->COUT / hw->M;
      job.D = n * c->Z * c->Z;
      job.win = 1;
      job.W = c->W;  job.H = c->H;  job.CG = c->CG;
      job.KH = c->KH;  job.KW = c->KW;  job.S = c->S;  job.PT = c->PT;  job.PL = c->PL;
      job.Z = c->Z;  job.WO = c->WO;  job.OY0 = p0 / c->WO;  job.OX0 = p0 % c->WO;
      job.dbl = c->dbl;  job.padv = c->padv;
      job.fmap = 1;  job.K = c->Z * c->Z;
      run(&job, user);
      jobs++;
   }
   return jobs;
}

uint32_t bnn_dense_run(const bnn_dense_t *d, const bnn_hw_t *hw, const uint64_t *in, uint64_t *out,
                       bnn_run_fn run, void *user)
{
   bnn_job_t job = {0};
   job.C = (d->NIN + hw->N - 1) / hw->N;
   if (job.C > hw->XB_DEPTH || d->COUT % hw->M != 0) return 0;
   job.w = d->w;
   job.x = in;
   job.out = out;
   job.G = d->COUT / hw->M;
   job.D = 1;
   run(&job, user);
   return 1;
}
