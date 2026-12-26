// ============================================================================
// fmnist_host - the integer network (sw/fmnist) against the original
//
// Runs every test image through
//   1. the original network (sw/reference/net.cpp, float and short, unchanged)
//   2. the integer network of the firmware (sw/fmnist/fmnist.c), with the
//      layer jobs executed by the software model of the accelerator
//      (sw/bnn/bnn_sw.c) on the weight image of fmnist_convert
// and compares the 10 outputs of layer 10 and the class of every image, and
// the three versions of layer 1 (fm_layer1, fm_layer1_fast, and the
// first-layer job fm_layer1_acc, which fm_infer uses).
//
// Usage:  fmnist_host <data dir> <fmnist_weights.bin> [images [expect.bin]]
//   expect.bin: the results per image for the firmware check (24 bytes: the
//   10 outputs of layer 10, class, label; int16, little endian)
// Exit code: 0 if all outputs are equal.
// ============================================================================
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "../reference/MNISTLoader.h"
#include "../reference/net.hpp"
extern "C" {
#include "fmnist.h"
#include "bnn_popcount.h"
}

int main(int argc, char **argv)
{
   if (argc < 3) { fprintf(stderr, "usage: %s <data dir> <fmnist_weights.bin> [images [expect.bin]]\n", argv[0]); return 1; }
   std::string dir = argv[1];
   MNISTLoader loader(dir + "/t10k-images-idx3-ubyte", dir + "/t10k-labels-idx1-ubyte");
   int n = (argc > 3) ? atoi(argv[3]) : loader.size();
   if (n > loader.size()) n = loader.size();

   std::vector<uint64_t> wimg(FM_WIMG_WORDS);
   FILE *f = fopen(argv[2], "rb");
   if (!f || fread(wimg.data(), 8, wimg.size(), f) != wimg.size()) { fprintf(stderr, "cannot read %s\n", argv[2]); return 1; }
   fclose(f);

   std::vector<uint64_t> xbuf(FM_XBUF_WORDS), obuf(FM_OBUF_WORDS);
   bnn_cfg_t cfg = { FM_M, FM_N };
   fm_ctx_t ctx = { wimg.data(), xbuf.data(), obuf.data(), bnn_job_sw, &cfg, 0 };

   FILE *fe = (argc > 4) ? fopen(argv[4], "wb") : nullptr;
   if (argc > 4 && !fe) { fprintf(stderr, "cannot write %s\n", argv[4]); return 1; }

   // the popcount of the firmware (RV32) against the builtin
   uint64_t r = 0x9E3779B97F4A7C15ULL;
   for (int k = 0; k < 1000000; k++) {
      r ^= r << 13;  r ^= r >> 7;  r ^= r << 17;
      uint64_t v = (k < 65) ? (k == 64 ? 0 : ~0ULL >> k) : r;
      if (bnn_popcount64_swar(v) != (uint32_t)__builtin_popcountll(v)) {
         printf("FAIL: bnn_popcount64_swar(0x%016llx)\n", (unsigned long long)v);
         return 1;
      }
   }
   printf("popcount: bnn_popcount64_swar equal to the builtin (10^6 values)\n");

   int ok_ref = 0, ok_int = 0, diff = 0, diff1 = 0;
   uint32_t infer_jobs = 0;
   for (int k = 0; k < n; k++) {
      float pred[10] = {0};
      int16_t out[10];
      predict_NeuralNet(loader.images(k), pred);
      uint32_t j0 = ctx.jobs;
      int cls = fm_infer(&ctx, loader.images(k), out);   // layer 1 as a first-layer job
      infer_jobs += ctx.jobs - j0;

      uint64_t a[196], b[196], c[196];                  // the versions of layer 1
      fm_layer1(loader.images(k), a);
      fm_layer1_fast(loader.images(k), b);
      fm_layer1_acc(&ctx, loader.images(k), c);
      for (int p = 0; p < 196; p++) diff1 += (a[p] != b[p]) + (a[p] != c[p]);

      int ref = 0;
      for (int j = 1; j < 10; j++) if (pred[j] > pred[ref]) ref = j;
      bool same = (cls == ref);
      for (int j = 0; j < 10; j++) same = same && (pred[j] == (float)out[j]);
      if (!same && diff++ < 5) {
         printf("image %d differs: original", k);
         for (int j = 0; j < 10; j++) printf(" %g", pred[j]);
         printf(" (class %d), integer", ref);
         for (int j = 0; j < 10; j++) printf(" %d", out[j]);
         printf(" (class %d)\n", cls);
      }
      if (fe) {
         int16_t rec[12];
         for (int j = 0; j < 10; j++) rec[j] = out[j];
         rec[10] = (int16_t)cls;
         rec[11] = (int16_t)loader.labels(k);
         fwrite(rec, sizeof(rec), 1, fe);   // little endian (x86 host)
      }
      ok_ref += (ref == loader.labels(k));
      ok_int += (cls == loader.labels(k));
   }
   if (fe) fclose(fe);
   printf("M=%d N=%d: %d images, %u accelerator jobs per image\n", FM_M, FM_N, n, infer_jobs / (n ? n : 1));
   printf("accuracy: original %.2f %%, integer %.2f %%\n", 100.0 * ok_ref / n, 100.0 * ok_int / n);
   if (diff1) { printf("FAIL: fm_layer1_fast or fm_layer1_acc differ from fm_layer1 in %d pixel words\n", diff1); return 1; }
   printf("layer 1: fm_layer1_fast and fm_layer1_acc (first-layer job) equal to fm_layer1 on all images\n");
   if (diff) { printf("FAIL: %d image(s) with different outputs\n", diff); return 1; }
   printf("PASS: all outputs of layer 10 equal (bit-exact)\n");
   return 0;
}
