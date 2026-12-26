// ============================================================================
// vgg7_convert - weights of the VGG7 BNN (CIFAR-10) for the accelerator
//
// Reads the weights of the original network (sw/reference_vgg7/netW.hpp,
// compiled in) and writes, for an accelerator with M units of N XNOR gates:
//   vgg7_weights.bin  weight image (64-bit words, little endian): the
//                     parameter block of layer 1 for the first-layer unit,
//                     the weight blocks of the binary conv layers 3, 6, 8,
//                     11, 13 and of the dense layer 17, in the memory layout
//                     of the core (sw/bnn/bnn_job.h, sw/bnn/bnn_layer.h)
//   vgg7_params.h     sizes and offsets (VG_M, VG_N, VG_L3_WOFF, ...)
//   vgg7_params.c     layer 19 (on the CPU): weights and float biases
//
// Channel order: output channel n of the accelerator (bit n%64 of word n/64)
// is channel 64*(n/64) + 63 - n%64 of the original, whose bit order is MSB
// first. So the feature maps of the accelerator are the words of the
// original, and the weight words of the original are used as they are.
//
// Integer thresholds (the original: bias + sum > thr in float):
//   layer 1:  s = sum of +-pixel, bias + s > T2  <=>  s > floor(T2 - bias)
//   conv:     S = sum over the words inside the image of (2*popcount - 64);
//             with skip padding the core counts popcount = S + 64*P +
//             128*npad for every pixel (sw/bnn/bnn_layer.h), so the core
//             threshold is floor(T - bias) + 64*P + 128*npad
//   dense 17: popcount over all 128 words: S = 2*popcount - 8192, so
//             popcount > floor((floor(T18 - b17) + 8192) / 2)
//   Exact: the thresholds are integers and all terms after the bias are
//   integers, so every float partial sum is an integer plus the rounded
//   fraction of the bias; the decision is exact when that fraction is more
//   than one float step (at the largest partial sum) above 0. Checked for
//   every neuron (thr_floor).
//   Max-pool before the threshold = OR after it (the same comparison).
//
// Usage:  vgg7_convert M N outdir      e.g. vgg7_convert 16 128 build/host/16x128
// ============================================================================
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "../reference_vgg7/netW.hpp"

static unsigned M, N, WPC, TPC, TC;
static std::vector<uint64_t> img;                 // weight image
static double worst = 1e9;                        // smallest margin / needed margin
static unsigned sensitive = 0;                    // neurons with a rounding-sensitive bias

static long floordiv(long a, long b) { return (a >= 0) ? a / b : -((-a + b - 1) / b); }
static unsigned rc(unsigned n) { return 64 * (n / 64) + 63 - n % 64; }   // channel of the original

// grid of the floats of magnitude < v (one ulp at the top)
static double ulp_below(double v)
{
   int e;
   std::frexp(v, &e);                    // v < 2^e
   return std::ldexp(1.0, e - 24);
}

// floor(thr - bias) for "bias + s > thr" in float, s an integer sum of
// integer terms added one after the other to the bias (partial sums below
// vmax), thr an integer. Every partial sum is floor(bias) + an integer +
// f, f the fraction of the bias rounded to the grid of the magnitude: f in
// (0, 1], as long as the fraction of the bias is more than one grid step
// above 0 (rounding up to 1 is harmless: "floor(bias) + s + 1 > thr" is the
// same decision as "floor(bias) + s + f > thr" for f in (0, 1)). Then
// "bias + s > thr" <=> "s > floor(thr - bias)" exactly. A bias without a
// fraction keeps all sums integers (exact).
static long thr_floor(double thr, double bias, double vmax, const char *what, unsigned m)
{
   double fr = bias - std::floor(bias), g = ulp_below(vmax + std::fabs(bias) + 1);
   if (thr != std::floor(thr)) { fprintf(stderr, "%s: threshold %g is not an integer\n", what, thr); exit(1); }
   if (fr != 0.0) {
      if (fr <= g) {
         // the fraction may round to 0 if a partial sum gets large: then the
         // original says 0 where the sum equals thr - floor(bias) exactly
         // (a rounding artifact of the float network); the host check shows
         // whether it happens on the test images
         if (sensitive++ < 8)
            fprintf(stderr, "note: %s, channel %u: bias %g within a float step (%g) of 0 (rounding-sensitive)\n",
                    what, m, bias, g);
      } else if (fr / g < worst) {
         worst = fr / g;
      }
   }
   return (long)std::floor(thr - bias);
}

// one weight block: G groups of M neurons; wvec(a) = the words of neuron a
// (CS chunks, zero padding), thr(a) = its threshold (16 bits)
template <class FW, class FT>
static uint32_t block(unsigned CS, unsigned G, FW wvec, FT thr)
{
   uint32_t off = img.size();
   for (unsigned g = 0; g < G; g++) {
      for (unsigned k = 0; k < TC; k++) {
         std::vector<uint64_t> ch(WPC, 0);
         for (unsigned j = 0; j < TPC; j++) {
            unsigned i = k * TPC + j;
            if (i >= M) continue;
            long t = thr(g * M + i);
            if (t < -32768 || t > 32767) { fprintf(stderr, "threshold %ld out of 16 bits\n", t); exit(1); }
            ch[j / 4] |= (uint64_t)(uint16_t)t << (16 * (j % 4));
         }
         img.insert(img.end(), ch.begin(), ch.end());
      }
      for (unsigned c = 0; c < CS; c++)
         for (unsigned i = 0; i < M; i++) {
            std::vector<uint64_t> v = wvec(g * M + i);
            v.resize(CS * WPC, 0);
            img.insert(img.end(), v.begin() + c * WPC, v.begin() + (c + 1) * WPC);
         }
   }
   return off;
}

// binary conv 3x3 with CG input words per pixel, COUT outputs, threshold of
// the next step; W[ky][kx][m][cg]
template <class TW, class TB, class TT>
static uint32_t conv(const char *name, unsigned CG, unsigned COUT, const TW &W, const TB &B, const TT &T)
{
   unsigned P = 9 * CG, CS = (P * 64 + N - 1) / N, npad = CS * WPC - P;
   return block(CS, COUT / M,
                [&](unsigned n) {
                   std::vector<uint64_t> v;
                   unsigned m = rc(n);
                   for (int ky = 0; ky < 3; ky++)
                      for (int kx = 0; kx < 3; kx++)
                         for (unsigned cg = 0; cg < CG; cg++) v.push_back(W[ky][kx][m][cg]);
                   return v;
                },
                [&](unsigned n) {
                   unsigned m = rc(n);
                   long ts = thr_floor((double)T[m], (double)B[m], 64.0 * P, name, m);
                   return ts + 64L * P + 128L * npad;
                });
}

int main(int argc, char **argv)
{
   if (argc != 4) { fprintf(stderr, "usage: %s M N outdir\n", argv[0]); return 1; }
   M = atoi(argv[1]);  N = atoi(argv[2]);
   std::string out = argv[3];
   if (M < 1 || M > 64 || 64 % M || (N != 64 && N != 128 && N != 256 && N != 512)) {
      fprintf(stderr, "M must divide 64, N one of 64, 128, 256, 512\n");
      return 1;
   }
   WPC = N / 64;  TPC = N / 16;  TC = (16 * M + N - 1) / N;

   // ---- layer 1 + 2: first-layer unit, 128 channels, 3x3, 3 input channels:
   //      thresholds (two per word), then 6 weight bytes per channel ----
   const unsigned GPR = (3 * 3 + 7) / 8, TG = 3 * GPR;
   uint32_t woff1 = img.size();
   std::vector<long> t1(128);
   for (unsigned n = 0; n < 128; n++)
      t1[n] = thr_floor((double)layer_2_threshold[rc(n)], (double)layer_1_bias[rc(n)], 27 * 255.0, "layer 1", rc(n));
   for (unsigned j = 0; j < 64; j++) {
      uint64_t v = 0;
      for (unsigned h = 0; h < 2; h++) v |= (uint64_t)((uint32_t)t1[2 * j + h] & 0xFFFFFFu) << (32 * h);
      img.push_back(v);
   }
   {
      std::vector<uint8_t> wb;
      for (unsigned n = 0; n < 128; n++)
         for (unsigned ky = 0; ky < 3; ky++)
            for (unsigned g = 0; g < GPR; g++) {
               uint8_t b = 0;
               for (unsigned j = 0; j < 8; j++) {
                  unsigned t = 8 * g + j, kx = t / 3, ch = t % 3;
                  if (t < 9 && layer_1_weight[ky][kx][ch][rc(n)] > 0) b |= 1u << j;
               }
               wb.push_back(b);
            }
      for (size_t j = 0; j < wb.size(); j += 8) {
         uint64_t v = 0;
         for (size_t b = 0; b < 8 && j + b < wb.size(); b++) v |= (uint64_t)wb[j + b] << (8 * b);
         img.push_back(v);
      }
   }
   (void)TG;

   // ---- binary conv layers ----
   uint32_t woff3  = conv("layer 3",  2, 128, layer_3_weight,  layer_3_bias,  layer_5_threshold);
   uint32_t woff6  = conv("layer 6",  2, 256, layer_6_weight,  layer_6_bias,  layer_7_threshold);
   uint32_t woff8  = conv("layer 8",  4, 256, layer_8_weight,  layer_8_bias,  layer_10_threshold);
   uint32_t woff11 = conv("layer 11", 4, 512, layer_11_weight, layer_11_bias, layer_12_threshold);
   uint32_t woff13 = conv("layer 13", 8, 512, layer_13_weight, layer_13_bias, layer_15_threshold);

   // ---- dense layer 17 + 18: 128 input words ----
   unsigned cs17 = (8192 + N - 1) / N, pad17 = cs17 * N - 8192;
   uint32_t woff17 = block(cs17, 1024 / M,
                           [&](unsigned n) {
                              return std::vector<uint64_t>(layer_17_weight[rc(n)], layer_17_weight[rc(n)] + 128);
                           },
                           [&](unsigned n) {
                              long ts = thr_floor((double)layer_18_threshold[rc(n)], (double)layer_17_bias[rc(n)],
                                                  8192.0, "layer 17", rc(n));
                              return floordiv(ts + 8192, 2) + (long)pad17;
                           });

   // ---- files ----
   FILE *f = fopen((out + "/vgg7_weights.bin").c_str(), "wb");
   if (!f) { perror(out.c_str()); return 1; }
   for (uint64_t w : img)
      for (int b = 0; b < 8; b++) fputc((int)((w >> (8 * b)) & 0xFF), f);
   fclose(f);

   f = fopen((out + "/vgg7_params.h").c_str(), "w");
   fprintf(f, "/* generated by vgg7_convert %u %u - do not edit */\n", M, N);
   fprintf(f, "#ifndef VGG7_PARAMS_H\n#define VGG7_PARAMS_H\n#include <stdint.h>\n");
   fprintf(f, "#define VG_M           %u      /* units of the accelerator */\n", M);
   fprintf(f, "#define VG_N           %u     /* XNOR gates per unit */\n", N);
   fprintf(f, "#define VG_WIMG_WORDS  %zu  /* weight image */\n", img.size());
   fprintf(f, "#define VG_L1_WOFF     %u      /* first-layer parameters (words) */\n", woff1);
   fprintf(f, "#define VG_L3_WOFF     %u  /* weight blocks (words) */\n", woff3);
   fprintf(f, "#define VG_L6_WOFF     %u\n", woff6);
   fprintf(f, "#define VG_L8_WOFF     %u\n", woff8);
   fprintf(f, "#define VG_L11_WOFF    %u\n", woff11);
   fprintf(f, "#define VG_L13_WOFF    %u\n", woff13);
   fprintf(f, "#define VG_L17_WOFF    %u\n", woff17);
   fprintf(f, "extern const uint64_t vg_w19[10][16];\nextern const float vg_b19[10];\n");
   fprintf(f, "#endif\n");
   fclose(f);

   f = fopen((out + "/vgg7_params.c").c_str(), "w");
   fprintf(f, "/* generated by vgg7_convert %u %u - do not edit */\n#include \"vgg7_params.h\"\n\n", M, N);
   fprintf(f, "const uint64_t vg_w19[10][16] = {\n");
   for (int d = 0; d < 10; d++) {
      fprintf(f, "   {");
      for (int i = 0; i < 16; i++) fprintf(f, "%s0x%016llxULL", i ? "," : "", (unsigned long long)layer_19_weight[d][i]);
      fprintf(f, "},\n");
   }
   fprintf(f, "};\n\nconst float vg_b19[10] = {");
   for (int d = 0; d < 10; d++) fprintf(f, "%s%.9g", d ? "," : "", (double)layer_19_bias[d]);
   fprintf(f, "};\n");
   fclose(f);

   printf("M=%u N=%u: weight image %zu words (%zu bytes); bias fractions at least %.1f float steps above 0, "
          "%u rounding-sensitive neuron(s)\n", M, N, img.size(), img.size() * 8, worst, sensitive);
   return 0;
}
