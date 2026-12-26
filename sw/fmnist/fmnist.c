/* ============================================================================
 * fmnist.c - the Fashion-MNIST BNN in integer arithmetic (fmnist.h)
 *
 * Plain C99, no library calls: the same file runs on the host (with the
 * software model of the accelerator) and in the firmware.
 * ============================================================================ */
#include "fmnist.h"
#include "bnn_popcount.h"

/* ---- layer 1 + 2 + 3: conv 3x3 on the image, max-pool 2x2, threshold ----
 * The original adds the products to a float that starts at the bias; here the
 * integer sum s is compared with an integer threshold: s + bias > T is
 * s > fm_t1 (the converter checks that float rounding cannot change this). */
void fm_layer1(const uint8_t img[784], uint64_t l3[196])
{
   for (int ph = 0; ph < 14; ph++)
      for (int pw = 0; pw < 14; pw++) {
         int32_t mx[64];
         for (int c = 0; c < 64; c++) mx[c] = -2147483647 - 1;
         for (int q = 0; q < 4; q++) {                 /* pool window */
            int h = 2 * ph + (q >> 1), w = 2 * pw + (q & 1);
            int32_t s[64] = {0};
            for (int kh = 0; kh < 3; kh++) {
               int ih = h + kh - 1;
               if (ih < 0 || ih >= 28) continue;
               for (int kw = 0; kw < 3; kw++) {
                  int iw = w + kw - 1;
                  if (iw < 0 || iw >= 28) continue;
                  int32_t x = img[ih * 28 + iw];
                  const int8_t *wk = fm_w1[kh * 3 + kw];
                  for (int c = 0; c < 64; c++) s[c] += wk[c] * x;
               }
            }
            for (int c = 0; c < 64; c++) if (s[c] > mx[c]) mx[c] = s[c];
         }
         uint64_t v = 0;
         for (int c = 0; c < 64; c++)
            if (mx[c] > fm_t1[c]) v |= 1ULL << (63 - c);
         l3[ph * 14 + pw] = v;
      }
}

/* ---- layer 1 + 2 + 3, fast: the same result with fewer operations ----
 * The weights are +1/-1, so s[c] = 2 * (sum of the inputs with weight +1) -
 * (sum of all 9 inputs). For each of the 4 pixels q of a pool window, two
 * tables hold these partial results for every subset of the inputs:
 *   ta[m][q] = 2 * (sum of the inputs k in 0..4 with bit k of m) - (sum of all 9)
 *   tb[m][q] = 2 * (sum of the inputs k in 5..8 with bit k-5 of m)
 * (46 additions per pixel). A channel c with the weight-+1 subsets m5, m4
 * then gets s = ta[m5][q] + tb[m4][q]: two table reads and an addition
 * instead of 9 multiply-adds, the 4 pixels side by side in memory, the
 * maximum of the pool window in a register. The image is read from a copy
 * with a zero border (30x30): a neighbour outside adds 0, as the skipped
 * products of the original. */
void fm_layer1_fast(const uint8_t img[784], uint64_t l3[196])
{
   static uint8_t pad[30 * 30];          /* border stays 0 */
   static uint8_t i5[64], i4[64];        /* channel -> subsets with weight +1 */
   static int     init = 0;

   if (!init) {
      for (int c = 0; c < 64; c++) {
         i5[c] = i4[c] = 0;
         for (int k = 0; k < 5; k++) if (fm_w1[k][c] > 0) i5[c] |= (uint8_t)(1u << k);
         for (int k = 5; k < 9; k++) if (fm_w1[k][c] > 0) i4[c] |= (uint8_t)(1u << (k - 5));
      }
      init = 1;
   }
   for (int h = 0; h < 28; h++)
      for (int w = 0; w < 28; w++) pad[(h + 1) * 30 + w + 1] = img[h * 28 + w];

   for (int ph = 0; ph < 14; ph++)
      for (int pw = 0; pw < 14; pw++) {
         int32_t ta[32][4], tb[16][4];
         for (int q = 0; q < 4; q++) {                 /* pool window */
            /* 3x3 window of output pixel (2ph + q/2, 2pw + q%2) */
            const uint8_t *p = pad + (2 * ph + (q >> 1)) * 30 + 2 * pw + (q & 1);
            int32_t x[9], s = 0;
            for (int k = 0; k < 9; k++) {
               x[k] = p[(k / 3) * 30 + k % 3];
               s += x[k];
            }
            ta[0][q] = -s;
            for (int j = 0; j < 5; j++)
               for (int m = 0; m < (1 << j); m++) ta[m | (1 << j)][q] = ta[m][q] + 2 * x[j];
            tb[0][q] = 0;
            for (int j = 0; j < 4; j++)
               for (int m = 0; m < (1 << j); m++) tb[m | (1 << j)][q] = tb[m][q] + 2 * x[j + 5];
         }
         uint32_t hi = 0, lo = 0;                      /* channel c at bit 63 - c */
         for (int c = 0; c < 64; c++) {
            const int32_t *a = ta[i5[c]], *b = tb[i4[c]];
            int32_t v = a[0] + b[0], u;
            u = a[1] + b[1];  if (u > v) v = u;
            u = a[2] + b[2];  if (u > v) v = u;
            u = a[3] + b[3];  if (u > v) v = u;
            if (v > fm_t1[c]) {
               if (c < 32) hi |= 1u << (31 - c);
               else        lo |= 1u << (63 - c);
            }
         }
         l3[ph * 14 + pw] = ((uint64_t)hi << 32) | lo;
      }
}

/* ---- layer 1 + 2 + 3 on the first-layer unit: one job ----
 * The image goes to the input buffer (8 pixels per word, little endian), the
 * parameter block (fmnist_convert) holds channel 63 - s in slot s, so output
 * word p (bit s = slot s) is the pixel word of the original (channel c at
 * bit 63 - c). An 8-byte aligned image is copied as words (little-endian
 * CPU: the same bytes). */
void fm_layer1_acc(fm_ctx_t *ctx, const uint8_t img[784], uint64_t l3[196])
{
   bnn_job_t job = {0};
   if (((uintptr_t)img & 7) == 0) {                 /* aligned: copy words */
      const uint64_t *src = (const uint64_t *)(const void *)img;
      for (int j = 0; j < 98; j++) ctx->xbuf[j] = src[j];
   } else {
      for (int j = 0; j < 98; j++) {
         uint64_t v = 0;
         for (int b = 7; b >= 0; b--) v = (v << 8) | img[8 * j + b];
         ctx->xbuf[j] = v;
      }
   }
   job.w = ctx->wimg + FM_L1_WOFF;
   job.x = ctx->xbuf;
   job.out = ctx->obuf;
   job.l1 = 1;
   job.W = 28;  job.H = 28;  job.CIN = 1;  job.SGN = 0;
   job.KH = 3;  job.KW = 3;  job.S = 1;  job.PT = 1;  job.PL = 1;
   job.Z = 2;  job.WO = 14;  job.HO = 14;  job.COUT = 64;
   ctx->run(&job, ctx->user);
   ctx->jobs++;
   for (int p = 0; p < 196; p++) l3[p] = ctx->obuf[p];
}

/* ---- layer 4 (+ threshold of 6) on the accelerator ----
 * Pixels of one border class share the weight block; a job takes up to dmax
 * of them as input columns. The input vector of a pixel is the words of its
 * neighbours (kernel positions of the class), then zero words up to C chunks
 * (the weights are padded with zeros too, the converter adds the padding to
 * the threshold). Neuron i of group g is output channel 63 - (g*M + i), so
 * the M result bits of group g are bits g*M .. g*M+M-1 of the pixel word. */
static int border(int v) { return (v == 0) ? 0 : (v == 13) ? 2 : 1; }

static uint64_t field(const uint64_t *o, uint32_t k, uint32_t M)
{
   uint64_t v = o[k / 64] >> (k % 64);
   return (M == 64) ? v : (v & ((1ULL << M) - 1));
}

static void l4_job(fm_ctx_t *ctx, const fm_l4class_t *cl, const uint64_t l3[196],
                   const uint8_t *pix, uint32_t D, uint64_t l4[196])
{
   const uint32_t wpc = FM_N / 64, nw = cl->C * wpc;
   bnn_job_t job = {0};

   /* inputs, chunk-major: word q of chunk c of pixel d at (c*D + d)*wpc + q */
   for (uint32_t d = 0; d < D; d++) {
      int h = pix[d] / 14, w = pix[d] % 14;
      for (uint32_t k = 0; k < nw; k++) {
         uint64_t v = 0;
         if (k < cl->npos) {
            int p = cl->pos[k];
            v = l3[(h + p / 3 - 1) * 14 + (w + p % 3 - 1)];
         }
         ctx->xbuf[((k / wpc) * D + d) * wpc + k % wpc] = v;
      }
   }
   job.w = ctx->wimg + cl->woff;
   job.x = ctx->xbuf;
   job.out = ctx->obuf;
   job.C = cl->C;
   job.G = 64 / FM_M;
   job.D = D;
   ctx->run(&job, ctx->user);
   ctx->jobs++;

   for (uint32_t d = 0; d < D; d++) {
      uint64_t v = 0;
      for (uint32_t g = 0; g < 64 / FM_M; g++)
         v |= field(ctx->obuf, (g * D + d) * FM_M, FM_M) << (g * FM_M);
      l4[pix[d]] = v;
   }
}

void fm_layer4(fm_ctx_t *ctx, const uint64_t l3[196], uint64_t l4[196])
{
   for (int k = 0; k < 9; k++) {
      const fm_l4class_t *cl = &fm_l4class[k];
      uint8_t pix[196];
      uint32_t n = 0;
      for (int p = 0; p < 196; p++)
         if (border(p / 14) * 3 + border(p % 14) == k) pix[n++] = (uint8_t)p;
      for (uint32_t s = 0; s < n; s += cl->dmax)
         l4_job(ctx, cl, l3, pix + s, (n - s < cl->dmax) ? n - s : cl->dmax, l4);
   }
}

/* ---- max-pool 2x2 after the threshold: OR of the bits ---- */
void fm_pool(const uint64_t l4[196], uint64_t l6[49])
{
   for (int h = 0; h < 7; h++)
      for (int w = 0; w < 7; w++) {
         const uint64_t *p = l4 + (2 * h) * 14 + 2 * w;
         l6[h * 7 + w] = p[0] | p[1] | p[14] | p[15];
      }
}

/* ---- layer 8 (+ threshold of 9) on the accelerator ----
 * One job, one input column: the 49 words of layer 6 (flattened as the
 * original), zero words up to C chunks. The converter orders the neurons so
 * that the result words are the words of layer 9. */
void fm_layer8(fm_ctx_t *ctx, const uint64_t l6[49], uint64_t l9[32])
{
   bnn_job_t job = {0};
   for (uint32_t k = 0; k < FM_L8_C * (FM_N / 64); k++) ctx->xbuf[k] = (k < 49) ? l6[k] : 0;
   job.w = ctx->wimg + FM_L8_WOFF;
   job.x = ctx->xbuf;
   job.out = ctx->obuf;
   job.C = FM_L8_C;
   job.G = 2048 / FM_M;
   job.D = 1;
   ctx->run(&job, ctx->user);
   ctx->jobs++;
   for (int k = 0; k < 32; k++) l9[k] = ctx->obuf[k];
}

/* ---- layer 10 on the CPU: bias + sum of (2*popcount - 64), argmax ---- */
int fm_layer10(const uint64_t l9[32], int16_t out[10])
{
   int best = 0;
   for (int d = 0; d < 10; d++) {
      int32_t p = 0;
      for (int i = 0; i < 32; i++) p += (int32_t)bnn_popcount64(~(fm_w10[d][i] ^ l9[i]));
      out[d] = (int16_t)(fm_b10[d] + 2 * p - 2048);
      if (out[d] > out[best]) best = d;
   }
   return best;
}

int fm_infer(fm_ctx_t *ctx, const uint8_t img[784], int16_t out[10])
{
   static uint64_t l3[196], l4[196], l6[49], l9[32];
   fm_layer1_acc(ctx, img, l3);
   fm_layer4(ctx, l3, l4);
   fm_pool(l4, l6);
   fm_layer8(ctx, l6, l9);
   return fm_layer10(l9, out);
}
