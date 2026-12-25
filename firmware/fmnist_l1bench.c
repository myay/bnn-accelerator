/* ============================================================================
 * fmnist_l1bench - benchmark of layer 1 on PicoRV32 (bare metal)
 *
 * Layer 1 (conv 3x3 on the 8-bit image + max-pool + threshold) runs on the
 * CPU and takes most of an inference. This program runs both versions of
 * sw/fmnist/fmnist.c on the first image of the data image (+DATA):
 *   fm_layer1       as the original: 9 multiply-adds per channel and pixel
 *   fm_layer1_fast  subset sums: 2 table reads and an addition per channel
 * and prints cycles and instructions of each (rdcycle, rdinstret). The two
 * results must be equal (exit code 1 otherwise).
 * ========================================================================== */
#include <stdint.h>
#include "console.h"
#include "fmnist.h"
#include "fmnist_layout.h"

static inline uint32_t rdcycle(void)
{
   uint32_t c;
   __asm__ volatile (".insn i 0x73, 2, %0, x0, -1024" : "=r"(c));   /* csrrs c, cycle, x0 */
   return c;
}

static inline uint32_t rdinstret(void)
{
   uint32_t c;
   __asm__ volatile (".insn i 0x73, 2, %0, x0, -1022" : "=r"(c));   /* csrrs c, instret, x0 */
   return c;
}

static uint64_t a[196], b[196];

int main(void)
{
   const uint32_t *hdr = (const uint32_t *)FM_HDR_ADDR;
   const uint8_t *img = (const uint8_t *)FM_IMG_ADDR;
   uint32_t c0, c1, c2, i0, i1, i2, diff = 0;

   if (hdr[0] != FM_MAGIC) {
      con_puts("fmnist_l1bench: no data image (+DATA)\n");
      return 0xB0;
   }
   fm_layer1_fast(img, b);                    /* first call: builds its channel tables */

   i0 = rdinstret(); c0 = rdcycle();
   fm_layer1(img, a);
   c1 = rdcycle(); i1 = rdinstret();
   fm_layer1_fast(img, b);
   c2 = rdcycle(); i2 = rdinstret();

   for (int p = 0; p < 196; p++) diff += (a[p] != b[p]);
   con_printf("fm_layer1:      %u cycles, %u instructions\n", c1 - c0, i1 - i0);
   con_printf("fm_layer1_fast: %u cycles, %u instructions\n", c2 - c1, i2 - i1);
   con_printf("fmnist_l1bench: image %u, %u of 196 pixel words differ\n", hdr[5], diff);
   return diff ? 1 : 0;
}
