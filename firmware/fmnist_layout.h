/* ============================================================================
 * fmnist_layout.h - where the Fashion-MNIST data lie in the SoC memories
 *
 * Read by the firmware and by sw/tools/fmnist_data.py (which builds the
 * +DATA file of the testbench: the FM_* addresses below, as "@word" lines).
 *
 *   Exec SRAM (64 KiB at 0x0000_0000)
 *     code, constants, .data, .bss, heap, stacks (firmware/link.ld.in)
 *   Data SRAM (2 MiB at 0x1000_0000)
 *     0x1000_0000  result of a layer job (FM_OBUF_WORDS words): written by
 *                  the write DMA of the NPU, which cannot reach the Exec SRAM
 *     0x1004_0000  weight image (fmnist_weights.bin)      up to 1.25 MiB
 *     0x1018_0000  header: magic, M, N, images, weight image words, index
 *                  of the first image in the test set
 *     0x1018_0040  test images, 784 bytes each            up to FM_IMG_MAX
 *     0x101C_0000  expected results of the host, 24 bytes per image:
 *                  10 outputs of layer 10 (int16), class, label (int16)
 *   Input SRAM (32 KiB at 0x1020_0000)
 *     0x1020_0000  inputs of a layer job (FM_XBUF_WORDS words)
 * ============================================================================ */
#ifndef FMNIST_LAYOUT_H
#define FMNIST_LAYOUT_H

#define FM_OBUF_ADDR   0x10000000u
#define FM_WIMG_ADDR   0x10040000u
#define FM_HDR_ADDR    0x10180000u
#define FM_IMG_ADDR    0x10180040u
#define FM_EXP_ADDR    0x101C0000u
#define FM_XBUF_ADDR   0x10200000u

#define FM_MAGIC       0x494E4D46u   /* "FMNI" */
#define FM_IMG_BYTES   784u
#define FM_EXP_BYTES   24u
#define FM_IMG_MAX     ((FM_EXP_ADDR - FM_IMG_ADDR) / FM_IMG_BYTES)

#endif
