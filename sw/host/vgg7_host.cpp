// ============================================================================
// vgg7_host - the integer VGG7 (sw/vgg7) against the original
//
// Runs every CIFAR-10 test image through
//   1. the original network (sw/reference_vgg7/net.cpp, float, unchanged)
//   2. the integer network of the firmware (sw/vgg7/vgg7.c), with the layer
//      jobs executed by the software model of the accelerator (sw/bnn/
//      bnn_sw.c: sliding-window unit, core, output stage, first-layer unit)
//      on the weight image of vgg7_convert
// and compares the 10 scores (bit for bit) and the class of every image.
// The original keeps its layers in static arrays, so the images are split
// into shards that run in separate processes (fork).
//
// Usage:  vgg7_host <test_batch.bin> <vgg7_weights.bin> [images [procs [expect.bin]]]
//   expect.bin: the results per image for the firmware check (48 bytes: the
//   10 scores as float, class, label as int32, little endian)
// Exit code: 0 if all scores are equal.
// ============================================================================
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <sys/wait.h>
#include <unistd.h>

#include "../reference_vgg7/net.hpp"
extern "C" {
#include "vgg7.h"
#include "vgg7_params.h"
}

struct result { float ref[10], hw[10]; int32_t cref, chw, label, jobs; };

int main(int argc, char **argv)
{
   if (argc < 3) {
      fprintf(stderr, "usage: %s <test_batch.bin> <vgg7_weights.bin> [images [procs [expect.bin]]]\n", argv[0]);
      return 1;
   }
   std::vector<uint8_t> data;
   {
      FILE *f = fopen(argv[1], "rb");
      if (!f) { perror(argv[1]); return 1; }
      int c;
      while ((c = fgetc(f)) != EOF) data.push_back((uint8_t)c);
      fclose(f);
   }
   int total = (int)(data.size() / 3073);
   int n = (argc > 3) ? atoi(argv[3]) : total;
   int procs = (argc > 4) ? atoi(argv[4]) : 16;
   if (n > total) n = total;
   if (procs < 1) procs = 1;

   std::vector<uint64_t> wimg(VG_WIMG_WORDS);
   {
      FILE *f = fopen(argv[2], "rb");
      if (!f || fread(wimg.data(), 8, wimg.size(), f) != wimg.size()) { fprintf(stderr, "cannot read %s\n", argv[2]); return 1; }
      fclose(f);
   }

   // shared result table: each process fills its part
   std::string tmp = std::string(argv[2]) + ".results";
   std::vector<result> res(n);
   std::vector<pid_t> pids;
   for (int p = 0; p < procs; p++) {
      pid_t pid = fork();
      if (pid < 0) { perror("fork"); return 1; }
      if (pid == 0) {
         std::vector<uint64_t> img(VG_IMG_WORDS), fa(VG_FA_WORDS + 64), fb(VG_FB_WORDS + 64);
         bnn_cfg_t cfg = { VG_M, VG_N };
         vg_ctx_t ctx;
         memset(&ctx, 0, sizeof ctx);
         ctx.wimg = wimg.data();  ctx.img = img.data();  ctx.fa = fa.data();  ctx.fb = fb.data();
         ctx.hw = bnn_hw_t{ VG_M, VG_N, 64, 256, 32768 };
         ctx.run = bnn_job_sw;  ctx.user = &cfg;
         std::string fn = tmp + "." + std::to_string(p);
         FILE *fo = fopen(fn.c_str(), "wb");
         for (int k = p; k < n; k += procs) {
            const uint8_t *rec = &data[(size_t)k * 3073];
            unsigned char x[32][32][3];
            uint8_t hwc[3072];
            for (int j = 0; j < 3072; j++) {                // CHW planes -> HWC
               int ch = j / 1024, h = (j % 1024) / 32, w = j % 32;
               x[h][w][ch] = rec[1 + j];
               hwc[(h * 32 + w) * 3 + ch] = rec[1 + j];
            }
            result r;
            memset(&r, 0, sizeof r);
            for (int d = 0; d < 10; d++) r.ref[d] = 0.0f;
            predict_NeuralNet(x, r.ref);
            r.cref = 0;
            for (int d = 1; d < 10; d++) if (r.ref[d] > r.ref[r.cref]) r.cref = d;
            r.chw = vg_infer(&ctx, hwc, r.hw);
            r.label = rec[0];
            r.jobs = (int32_t)ctx.jobs;
            fwrite(&k, sizeof k, 1, fo);
            fwrite(&r, sizeof r, 1, fo);
         }
         fclose(fo);
         _exit(0);
      }
      pids.push_back(pid);
   }
   for (pid_t pid : pids) {
      int st;
      waitpid(pid, &st, 0);
      if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) { fprintf(stderr, "a shard failed\n"); return 1; }
   }
   for (int p = 0; p < procs; p++) {
      std::string fn = tmp + "." + std::to_string(p);
      FILE *fi = fopen(fn.c_str(), "rb");
      int k;
      result r;
      while (fi && fread(&k, sizeof k, 1, fi) == 1 && fread(&r, sizeof r, 1, fi) == 1) res[k] = r;
      if (fi) fclose(fi);
      remove(fn.c_str());
   }

   int diff = 0, acc_ref = 0, acc_hw = 0, cls_diff = 0;
   for (int k = 0; k < n; k++) {
      const result &r = res[k];
      bool same = memcmp(r.ref, r.hw, sizeof r.ref) == 0;
      if (!same && diff++ < 5) {
         printf("image %d: scores differ:", k);
         for (int d = 0; d < 10; d++) printf(" %g/%g", r.ref[d], r.hw[d]);
         printf("\n");
      }
      if (r.cref != r.chw) cls_diff++;
      acc_ref += (r.cref == r.label);
      acc_hw += (r.chw == r.label);
   }
   printf("M=%u N=%u: %d images, %d accelerator jobs per image\n", VG_M, VG_N, n, n ? res[0].jobs : 0);
   printf("accuracy: original %.2f %%, integer %.2f %%\n", 100.0 * acc_ref / n, 100.0 * acc_hw / n);
   if (argc > 5) {
      FILE *fe = fopen(argv[5], "wb");
      if (!fe) { fprintf(stderr, "cannot write %s\n", argv[5]); return 1; }
      for (int k = 0; k < n; k++) {
         fwrite(res[k].hw, sizeof(float), 10, fe);
         fwrite(&res[k].chw, 4, 1, fe);
         fwrite(&res[k].label, 4, 1, fe);
      }
      fclose(fe);
   }
   if (diff) { printf("FAIL: scores differ in %d images (class in %d)\n", diff, cls_diff); return 1; }
   printf("PASS: all scores of layer 19 equal (bit-exact)\n");
   return 0;
}
