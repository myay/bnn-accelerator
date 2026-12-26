/* ============================================================================
 * bnn_layer.h - layers of a BNN as jobs of the accelerator
 *
 * Feature map (the format of the accelerator): W x H pixels, CG = ceil(C/64)
 * words per pixel, pixel (y, x) at word (y*W + x)*CG, channel c in bit c%64
 * of word c/64 of the pixel.
 *
 * Binary convolution (bnn_conv_t): KH x KW kernel, stride S, padding PT/PL
 * (the bottom/right border follows from the output size), on a feature map;
 * output COUT channels (a multiple of M), optional Z x Z max-pool (stride Z)
 * after the threshold. The jobs use the sliding-window unit (inputs from
 * the feature map) and the output stage (feature map, pool K = Z*Z):
 *   patch of an output pixel: P = KH*KW*CG words, word (ky*KW + kx)*CG + cg
 *   = word cg of the input pixel at kernel position (ky, kx), zero words up
 *   to CS = ceil(P/WPC) chunks
 *   weight block: G = COUT/M groups, CS chunks per neuron (sw/bnn/bnn_job.h);
 *   neuron n = output channel n; weights 0 in the zero words
 *   padding: dbl = 1 (skip padding: a missing neighbour counts 0): the core
 *   sees C = 2*CS chunks, every chunk twice. A word inside the map counts its
 *   matches twice, a missing word 64 (0 and all ones against the weights), a
 *   zero word 128, so with S = sum over the words inside of (2*matches - 64):
 *      popcount = S + 64*P + 128*(CS*WPC - P)
 *   for every pixel, at the border or not: one threshold per neuron.
 *   dbl = 0: a missing word is all padv bits (value padding).
 * The output pixels are split into jobs of whole pool windows: the input
 * buffer (C*D <= XB_DEPTH), the accumulators (D <= R) and the output stage
 * (G*D <= OB_BITS/M) limit the pixels of a job.
 *
 * Dense layer (bnn_dense_t): NIN input bits (a feature map read as one
 * vector, CS = ceil(NIN/N) chunks: the words after the vector up to CS
 * chunks must be 0), COUT neurons; one job, D = 1, result COUT bits.
 * ============================================================================ */
#ifndef BNN_LAYER_H
#define BNN_LAYER_H

#include <stdint.h>
#include "bnn_job.h"

/* limits of the accelerator (REG_BNN_CONFIG, _LIMITS) */
typedef struct {
   uint32_t M, N, R, XB_DEPTH, OB_BITS;
} bnn_hw_t;

typedef struct {
   uint32_t W, H, CG;            /* input feature map */
   uint32_t KH, KW, S, PT, PL;   /* convolution */
   uint32_t Z;                   /* max-pool Z x Z (1: none) */
   uint32_t WO, HO;              /* output size (after the pool) */
   uint32_t COUT;                /* output channels, a multiple of M */
   uint32_t dbl, padv;           /* skip padding, or value padding */
   const uint64_t *w;            /* weight block */
} bnn_conv_t;

typedef struct {
   uint32_t NIN, COUT;
   const uint64_t *w;
} bnn_dense_t;

/* chunks per neuron in the weight block (CS) and as the core sees them (C) */
static inline uint32_t bnn_conv_cs(const bnn_conv_t *c, uint32_t N)
{
   return (c->KH * c->KW * c->CG * 64 + N - 1) / N;
}
static inline uint32_t bnn_conv_c(const bnn_conv_t *c, uint32_t N)
{
   return (c->dbl ? 2 : 1) * bnn_conv_cs(c, N);
}
/* pool windows per job (0: the layer does not fit the accelerator) */
uint32_t bnn_conv_wpj(const bnn_conv_t *c, const bnn_hw_t *hw);

/* runs the layer: input feature map in (input SRAM), output feature map out
 * (WO*HO*ceil(COUT/64) words); returns the number of jobs (0: does not fit) */
uint32_t bnn_conv_run(const bnn_conv_t *c, const bnn_hw_t *hw, const uint64_t *in, uint64_t *out,
                      bnn_run_fn run, void *user);

/* runs a dense layer: in = NIN bits (zero words up to the chunks), out =
 * COUT bits (ceil(COUT/64) words); returns 1 (0: does not fit) */
uint32_t bnn_dense_run(const bnn_dense_t *d, const bnn_hw_t *hw, const uint64_t *in, uint64_t *out,
                       bnn_run_fn run, void *user);

#endif
