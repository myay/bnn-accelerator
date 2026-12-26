// ============================================================================
// fmnist_convert - weights of the Fashion-MNIST BNN for the accelerator
//
// Reads the weights of the original network (sw/reference/netW.hpp, compiled
// in) and writes, for an accelerator with M units of N XNOR gates:
//   fmnist_weights.bin   weight image: the weight blocks of layer 4 (one per
//                        border class) and of layer 8, in the memory layout
//                        of the core (sw/bnn/bnn_job.h), and the parameter
//                        block of layer 1 for the first-layer unit (slot s =
//                        channel 63 - s); 64-bit words, little endian
//   fmnist_params.h      sizes and offsets (FM_M, FM_N, FM_L8_WOFF, ...)
//   fmnist_params.c      the small tables of the CPU layers (layer 1 weights
//                        and thresholds, layer 10 weights and biases) and of
//                        the border classes
//
// Integer thresholds (out = popcount > T in the core, P = popcount over the
// valid bits, K = valid 64-bit words, b = bias as the original truncates it
// to short):
//   layer 4 + 6:  b + sum(2*p - 64) > T6   <=>  P > floor((T6 - b + 64*K) / 2)
//   layer 8 + 9:  the same with K = 49
//   padding:      zero words in W and X; each padding bit adds 1 to the
//                 popcount (XNOR of 0 and 0), so T grows by the padding bits
//   layer 1 + 3:  bias + s > T3 (float)  <=>  s > floor(T3 - bias), exact if
//                 T3 - bias is far enough from an integer that the rounding of
//                 the float sum cannot cross it (checked below)
//
// Usage:  fmnist_convert M N outdir      e.g. fmnist_convert 16 128 build/fmnist
// ============================================================================
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

#include "../reference/netW.hpp"

static const unsigned R = 64, XB_DEPTH = 256;   // accelerator (rtl/bnn_accel.sv)

static unsigned M, N, WPC, TPC, TC;
static std::vector<uint64_t> img;                 // weight image

static long floordiv(long a, long b) { return (a >= 0) ? a / b : -((-a + b - 1) / b); }

// one weight block: G groups of M neurons; wvec(a) = the K valid words of
// neuron a (C chunks, zero padding), thr(a) = its threshold
template <class FW, class FT>
static uint32_t block(unsigned C, unsigned G, FW wvec, FT thr)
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
      for (unsigned c = 0; c < C; c++)
         for (unsigned i = 0; i < M; i++) {
            std::vector<uint64_t> v = wvec(g * M + i);
            v.resize(C * WPC, 0);
            img.insert(img.end(), v.begin() + c * WPC, v.begin() + (c + 1) * WPC);
         }
   }
   return off;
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

   // ---- layer 1 + 3: integer thresholds, with the rounding check ----
   // the float sum starts at the bias and adds up to 9 integers of at most
   // 255 (|partial sum| < 2^12): each addition rounds by at most half an ulp
   // (2^-13), so the float result is within 9 * 2^-13 of bias + s
   int t1[64];
   double margin = 1.0;
   for (int c = 0; c < 64; c++) {
      double d = (double)layer_3_threshold[c] - (double)layer_1_bias[c];
      double f = std::floor(d);
      double dist = std::fmin(d - f, f + 1 - d);
      if (dist < margin) margin = dist;
      t1[c] = (int)f;
   }
   if (margin <= 9.0 / 8192) {
      fprintf(stderr, "layer 1: a threshold is too close to an integer (%g): rounding of the float sum matters\n", margin);
      return 1;
   }

   // ---- layer 4 + 6: one block per border class ----
   struct cls { unsigned npos, pos[9], C, dmax; uint32_t woff; } cl[9];
   for (int k = 0; k < 9; k++) {
      int rb = k / 3, cb = k % 3;   // 0: first row/column, 1: inside, 2: last
      cls &x = cl[k];
      x.npos = 0;
      for (int kh = 0; kh < 3; kh++)
         for (int kw = 0; kw < 3; kw++) {
            if ((rb == 0 && kh == 0) || (rb == 2 && kh == 2) || (cb == 0 && kw == 0) || (cb == 2 && kw == 2)) continue;
            x.pos[x.npos++] = kh * 3 + kw;
         }
      x.C = (x.npos * 64 + N - 1) / N;
      x.dmax = std::min(R, XB_DEPTH / x.C);
      unsigned pad = x.C * N - x.npos * 64;
      // neuron a = g*M + i is output channel 63 - a (see fmnist.c)
      x.woff = block(x.C, 64 / M,
                     [&](unsigned a) {
                        unsigned m = 63 - a;
                        std::vector<uint64_t> v;
                        for (unsigned p = 0; p < x.npos; p++) v.push_back(layer_4_weight[x.pos[p] / 3][x.pos[p] % 3][m][0]);
                        return v;
                     },
                     [&](unsigned a) {
                        unsigned m = 63 - a;
                        long b = (signed short)layer_4_bias[m];
                        return floordiv((long)layer_6_threshold[m] - b + 64L * x.npos, 2) + pad;
                     });
   }

   // ---- layer 8 + 9: one block; result bit k = neuron 64*(k/64) + 63 - k%64,
   //      so the result words are the words of layer 9 ----
   unsigned c8 = (49 * 64 + N - 1) / N, pad8 = c8 * N - 49 * 64;
   auto n8 = [](unsigned k) { return 64 * (k / 64) + 63 - k % 64; };
   uint32_t woff8 = block(c8, 2048 / M,
                          [&](unsigned k) {
                             return std::vector<uint64_t>(layer_8_weight[n8(k)], layer_8_weight[n8(k)] + 49);
                          },
                          [&](unsigned k) {
                             long b = (signed short)layer_8_bias[n8(k)];
                             return floordiv((long)layer_9_threshold[n8(k)] - b + 64L * 49, 2) + pad8;
                          });

   // ---- layer 1 + 3: parameter block of the first-layer unit: channel s
   //      = original channel 63 - s; 32 threshold words {0, T[23:0]}, then 3
   //      weight bytes per channel (kernel row ky: bit kx), 24 words ----
   uint32_t woff1 = img.size();
   for (unsigned j = 0; j < 32; j++) {
      uint64_t v = 0;
      for (unsigned h = 0; h < 2; h++)
         v |= (uint64_t)((uint32_t)t1[63 - (2 * j + h)] & 0xFFFFFFu) << (32 * h);
      img.push_back(v);
   }
   {
      std::vector<uint8_t> wb;
      for (unsigned s = 0; s < 64; s++)
         for (int ky = 0; ky < 3; ky++) {
            uint8_t b = 0;
            for (int kx = 0; kx < 3; kx++)
               if (layer_1_weight[ky][kx][0][63 - s] > 0) b |= 1u << kx;
            wb.push_back(b);
         }
      for (size_t j = 0; j < wb.size(); j += 8) {
         uint64_t v = 0;
         for (size_t b = 0; b < 8 && j + b < wb.size(); b++) v |= (uint64_t)wb[j + b] << (8 * b);
         img.push_back(v);
      }
   }

   // buffers of the jobs (words): layer 1 needs 98 words of image, 196 results
   unsigned xmax = std::max(c8 * WPC, 98u), omax = std::max((2048u + 63) / 64, 196u);
   for (auto &x : cl) {
      xmax = std::max(xmax, x.C * x.dmax * WPC);
      omax = std::max(omax, (64 * x.dmax + 63) / 64);
   }

   // ---- files ----
   FILE *f = fopen((out + "/fmnist_weights.bin").c_str(), "wb");
   if (!f) { perror(out.c_str()); return 1; }
   for (uint64_t w : img)
      for (int b = 0; b < 8; b++) fputc((int)((w >> (8 * b)) & 0xFF), f);
   fclose(f);

   f = fopen((out + "/fmnist_params.h").c_str(), "w");
   fprintf(f, "/* generated by fmnist_convert %u %u - do not edit */\n", M, N);
   fprintf(f, "#ifndef FMNIST_PARAMS_H\n#define FMNIST_PARAMS_H\n");
   fprintf(f, "#define FM_M           %u      /* units of the accelerator */\n", M);
   fprintf(f, "#define FM_N           %u     /* XNOR gates per unit */\n", N);
   fprintf(f, "#define FM_R           %u      /* max. input columns per job */\n", R);
   fprintf(f, "#define FM_XB_DEPTH    %u     /* input buffer, chunks */\n", XB_DEPTH);
   fprintf(f, "#define FM_WIMG_WORDS  %zu  /* weight image */\n", img.size());
   fprintf(f, "#define FM_XBUF_WORDS  %u     /* largest job input */\n", xmax);
   fprintf(f, "#define FM_OBUF_WORDS  %u      /* largest job result */\n", omax);
   fprintf(f, "#define FM_L8_WOFF     %u  /* layer 8 weight block (words) */\n", woff8);
   fprintf(f, "#define FM_L8_C        %u      /* layer 8 chunks */\n", c8);
   fprintf(f, "#define FM_L1_WOFF     %u  /* layer 1 parameter block (words) */\n", woff1);
   fprintf(f, "#endif\n");
   fclose(f);

   f = fopen((out + "/fmnist_params.c").c_str(), "w");
   fprintf(f, "/* generated by fmnist_convert %u %u - do not edit */\n#include \"fmnist.h\"\n\n", M, N);
   fprintf(f, "const fm_l4class_t fm_l4class[9] = {\n");
   for (auto &x : cl) {
      fprintf(f, "   { %u, {", x.npos);
      for (unsigned p = 0; p < 9; p++) fprintf(f, "%s%u", p ? ", " : "", p < x.npos ? x.pos[p] : 0);
      fprintf(f, "}, %u, %u, %u },\n", x.C, x.dmax, x.woff);
   }
   fprintf(f, "};\n\nconst int8_t fm_w1[9][64] = {\n");
   for (int k = 0; k < 9; k++) {
      fprintf(f, "   {");
      for (int c = 0; c < 64; c++) fprintf(f, "%s%d", c ? "," : "", layer_1_weight[k / 3][k % 3][0][c]);
      fprintf(f, "},\n");
   }
   fprintf(f, "};\n\nconst int16_t fm_t1[64] = {");
   for (int c = 0; c < 64; c++) fprintf(f, "%s%d", c ? "," : "", t1[c]);
   fprintf(f, "};\n\nconst uint64_t fm_w10[10][32] = {\n");
   for (int d = 0; d < 10; d++) {
      fprintf(f, "   {");
      for (int i = 0; i < 32; i++) fprintf(f, "%s0x%016llxULL", i ? "," : "", (unsigned long long)layer_10_weight[d][i]);
      fprintf(f, "},\n");
   }
   fprintf(f, "};\n\nconst int16_t fm_b10[10] = {");
   for (int d = 0; d < 10; d++) fprintf(f, "%s%d", d ? "," : "", (int)(signed short)layer_10_bias[d]);
   fprintf(f, "};\n");
   fclose(f);

   printf("M=%u N=%u: weight image %zu words (%zu bytes), layer 8 at word %u (C=%u), "
          "layer 1 rounding margin %.4f (needs > %.4f)\n",
          M, N, img.size(), img.size() * 8, woff8, c8, margin, 9.0 / 8192);
   return 0;
}
