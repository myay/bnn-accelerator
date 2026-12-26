/* ============================================================================
 * vgg7.c - the VGG7 BNN for CIFAR-10 on the BNN accelerator (vgg7.h)
 * ============================================================================ */
#include "vgg7.h"
#include "vgg7_params.h"
#include "bnn_popcount.h"

int vg_layer19(const uint64_t x[16], float scores[10])
{
   int best = 0;
   for (int d = 0; d < 10; d++) {
      float s = vg_b19[d];
      for (int i = 0; i < 16; i++) s += (float)(2 * (int)bnn_popcount64(~(vg_w19[d][i] ^ x[i])) - 64);
      scores[d] = 0.0f + s;                      /* pred[d] += layer_19_output[d] (pred = 0) */
      if (scores[d] > scores[best]) best = d;
   }
   return best;
}

/* a binary conv 3x3 layer, "same" padding, skip padding */
static uint32_t conv3(vg_ctx_t *ctx, uint32_t woff, uint32_t wh, uint32_t cgi, uint32_t cout,
                      uint32_t z, const uint64_t *in, uint64_t *out)
{
   bnn_conv_t c = {0};
   c.W = wh;  c.H = wh;  c.CG = cgi;
   c.KH = 3;  c.KW = 3;  c.S = 1;  c.PT = 1;  c.PL = 1;
   c.Z = z;  c.WO = wh / z;  c.HO = wh / z;
   c.COUT = cout;  c.dbl = 1;  c.padv = 0;
   c.w = ctx->wimg + woff;
   return bnn_conv_run(&c, &ctx->hw, in, out, ctx->run, ctx->user);
}

#define VG_LAYER(k, expr) do {                                   \
      uint32_t t0 = ctx->cyc_fn ? ctx->cyc_fn() : 0;             \
      uint32_t nj = (expr);                                      \
      if (nj == 0) return -1;                                    \
      ctx->ljobs[k] = nj;  ctx->jobs += nj;                      \
      if (ctx->cyc_fn) ctx->cyc[k] = ctx->cyc_fn() - t0;         \
   } while (0)

int vg_infer(vg_ctx_t *ctx, const uint8_t img[3072], float scores[10])
{
   bnn_job_t job = {0};
   uint32_t t0;
   ctx->jobs = 0;

   /* the image as 64-bit words (little endian: byte b = byte b) */
   t0 = ctx->cyc_fn ? ctx->cyc_fn() : 0;
   for (int j = 0; j < VG_IMG_WORDS; j++) {
      uint64_t v = 0;
      for (int b = 7; b >= 0; b--) v = (v << 8) | img[8 * j + b];
      ctx->img[j] = v;
   }
   /* L1 + L2: first-layer unit */
   job.w = ctx->wimg + VG_L1_WOFF;
   job.x = ctx->img;
   job.out = ctx->fa;
   job.l1 = 1;
   job.W = 32;  job.H = 32;  job.CIN = 3;  job.SGN = 0;
   job.KH = 3;  job.KW = 3;  job.S = 1;  job.PT = 1;  job.PL = 1;
   job.Z = 1;  job.WO = 32;  job.HO = 32;  job.COUT = 128;
   ctx->run(&job, ctx->user);
   ctx->ljobs[0] = 1;  ctx->jobs++;
   if (ctx->cyc_fn) ctx->cyc[0] = ctx->cyc_fn() - t0;

   VG_LAYER(1, conv3(ctx, VG_L3_WOFF,  32, 2, 128, 2, ctx->fa, ctx->fb));   /* 16x16x128 */
   VG_LAYER(2, conv3(ctx, VG_L6_WOFF,  16, 2, 256, 1, ctx->fb, ctx->fa));   /* 16x16x256 */
   VG_LAYER(3, conv3(ctx, VG_L8_WOFF,  16, 4, 256, 2, ctx->fa, ctx->fb));   /*  8x8x256  */
   VG_LAYER(4, conv3(ctx, VG_L11_WOFF,  8, 4, 512, 1, ctx->fb, ctx->fa));   /*  8x8x512  */
   VG_LAYER(5, conv3(ctx, VG_L13_WOFF,  8, 8, 512, 2, ctx->fa, ctx->fb));   /*  4x4x512  */
   {
      /* L17 + L18: dense 8192 -> 1024 on the flat 4x4x512 map (128 words) */
      bnn_dense_t d = { 8192, 1024, ctx->wimg + VG_L17_WOFF };
      VG_LAYER(6, bnn_dense_run(&d, &ctx->hw, ctx->fb, ctx->fa, ctx->run, ctx->user));
   }
   t0 = ctx->cyc_fn ? ctx->cyc_fn() : 0;
   int cls = vg_layer19(ctx->fa, scores);
   if (ctx->cyc_fn) ctx->cyc[7] = ctx->cyc_fn() - t0;
   return cls;
}
