/* ============================================================================
 * vgg7.h - the VGG7 BNN for CIFAR-10 on the BNN accelerator (plain C99)
 *
 * The network of sw/reference_vgg7 in integer arithmetic, bit-exact with the
 * original (see sw/tools/vgg7_convert.cpp):
 *   L1      first-layer unit: conv 3x3, RGB -> 128, threshold  32x32x128
 *   L3      conv 3x3 128 -> 128, max-pool 2x2, threshold        16x16x128
 *   L6      conv 3x3 128 -> 256, threshold                      16x16x256
 *   L8      conv 3x3 256 -> 256, max-pool 2x2, threshold          8x8x256
 *   L11     conv 3x3 256 -> 512, threshold                        8x8x512
 *   L13     conv 3x3 512 -> 512, max-pool 2x2, threshold          4x4x512
 *   L17     dense 8192 -> 1024, threshold                         1024
 *   L19     dense 1024 -> 10 (CPU, float bias as the original), argmax
 * The binary conv layers run with the sliding-window unit and skip padding
 * (sw/bnn/bnn_layer.h), the feature maps stay in the input SRAM.
 * ============================================================================ */
#ifndef VGG7_H
#define VGG7_H

#include <stdint.h>
#include "bnn_job.h"
#include "bnn_layer.h"

/* buffers of the feature maps (64-bit words, in the input SRAM: the second
 * read port of the accelerator only reaches it) */
#define VG_IMG_WORDS  384     /* 32 x 32 x 3 bytes */
#define VG_FA_WORDS   2048    /* 32 x 32 x 2 words (L1), 16x16x4 (L6), 8x8x8 (L11) */
#define VG_FB_WORDS   1024    /* 16x16x2 (L3), 8x8x4 (L8), 4x4x8 (L13), 1024 bits (L17) */

typedef struct {
   const uint64_t *wimg;      /* weight image (vgg7_convert) */
   uint64_t       *img;       /* VG_IMG_WORDS: the image for the first-layer unit */
   uint64_t       *fa, *fb;   /* feature maps */
   bnn_hw_t        hw;        /* limits of the accelerator */
   bnn_run_fn      run;       /* runs a job (driver or bnn_job_sw) */
   void           *user;
   uint32_t        jobs;      /* jobs of the last inference */
   uint32_t        ljobs[8];  /* jobs per layer: L1, L3, L6, L8, L11, L13, L17 */
   uint32_t        cyc[8];    /* optional: cycles per layer (cyc_fn) */
   uint32_t      (*cyc_fn)(void);
} vg_ctx_t;

/* one inference: img = 32 x 32 RGB pixels, row by row (3 bytes per pixel);
 * scores[10] as the original computes them (float); returns the class,
 * or -1 if a layer does not fit the accelerator */
int vg_infer(vg_ctx_t *ctx, const uint8_t img[3072], float scores[10]);

/* layer 19 on the CPU, as the original: bias, then 2*popcount - 64 per word
 * added in float; the class is the first maximum */
int vg_layer19(const uint64_t x[16], float scores[10]);

#endif
