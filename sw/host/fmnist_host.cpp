// ============================================================================
// fmnist_host - the integer network (sw/fmnist) against the original
//
// Runs every test image through
//   1. the original network (sw/reference/net.cpp, float and short, unchanged)
//   2. the integer network of the firmware (sw/fmnist/fmnist.c), with the
//      layer jobs executed by the software model of the accelerator
//      (sw/bnn/bnn_sw.c) on the weight image of fmnist_convert
// and compares the 10 outputs of layer 10 and the class of every image.
//
// Usage:  fmnist_host <data dir> <fmnist_weights.bin> [images]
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
}

int main(int argc, char **argv)
{
   if (argc < 3) { fprintf(stderr, "usage: %s <data dir> <fmnist_weights.bin> [images]\n", argv[0]); return 1; }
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

   int ok_ref = 0, ok_int = 0, diff = 0;
   for (int k = 0; k < n; k++) {
      float pred[10] = {0};
      int16_t out[10];
      predict_NeuralNet(loader.images(k), pred);
      int cls = fm_infer(&ctx, loader.images(k), out);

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
      ok_ref += (ref == loader.labels(k));
      ok_int += (cls == loader.labels(k));
   }
   printf("M=%d N=%d: %d images, %u accelerator jobs per image\n", FM_M, FM_N, n, ctx.jobs / (n ? n : 1));
   printf("accuracy: original %.2f %%, integer %.2f %%\n", 100.0 * ok_ref / n, 100.0 * ok_int / n);
   if (diff) { printf("FAIL: %d image(s) with different outputs\n", diff); return 1; }
   printf("PASS: all outputs of layer 10 equal (bit-exact)\n");
   return 0;
}
