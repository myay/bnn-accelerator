#!/usr/bin/env python3
"""Data SRAM image of the Fashion-MNIST firmware (+DATA of the testbench).

Puts the weight image, a header, <n> test images from index <first> and their
expected results from the host program (fmnist_host ... expect.bin; it must
cover the images up to first + n) at the addresses of
firmware/fmnist_layout.h and writes a $readmemh file: "@<word>" address lines
(word = 8 bytes from the start of the Data SRAM), then one 64-bit word per
line (byte 0 in bits 7:0, as the CPU sees it).

Usage: fmnist_data.py <layout.h> <params.h> <weights.bin> <images idx3> <expect.bin> <first> <n> <out.hex>
"""
import re
import struct
import sys

DATA_SRAM = 0x1000_0000


def defines(path):
    d = {}
    for m in re.finditer(r"#define\s+(\w+)\s+(0x[0-9A-Fa-f]+|\d+)u?\b", open(path).read()):
        d[m.group(1)] = int(m.group(2), 0)
    return d


def main():
    if len(sys.argv) != 9:
        sys.exit(__doc__)
    lay, par = defines(sys.argv[1]), defines(sys.argv[2])
    wimg = open(sys.argv[3], "rb").read()
    imgs = open(sys.argv[4], "rb").read()
    expect = open(sys.argv[5], "rb").read()
    first, n = int(sys.argv[6]), int(sys.argv[7])
    out = sys.argv[8]

    magic, count, rows, cols = struct.unpack(">IIII", imgs[:16])
    if magic != 0x803 or rows * cols != lay["FM_IMG_BYTES"]:
        sys.exit("not an IDX image file of 28x28 images")
    imax = min((lay["FM_EXP_ADDR"] - lay["FM_IMG_ADDR"]) // lay["FM_IMG_BYTES"],
               count - first, len(expect) // lay["FM_EXP_BYTES"] - first)
    if first < 0 or n < 1 or n > imax:
        sys.exit(f"images from {first}: 1 .. {imax} (expected results of {len(expect) // lay['FM_EXP_BYTES']})")
    if len(wimg) != 8 * par["FM_WIMG_WORDS"] or lay["FM_WIMG_ADDR"] + len(wimg) > lay["FM_HDR_ADDR"]:
        sys.exit("weight image does not match fmnist_params.h or does not fit")

    hdr = struct.pack("<IIIIII", lay["FM_MAGIC"], par["FM_M"], par["FM_N"], n, par["FM_WIMG_WORDS"], first)
    ib, eb = lay["FM_IMG_BYTES"], lay["FM_EXP_BYTES"]
    blocks = [(lay["FM_WIMG_ADDR"], wimg),
              (lay["FM_HDR_ADDR"], hdr),
              (lay["FM_IMG_ADDR"], imgs[16 + first * ib:16 + (first + n) * ib]),
              (lay["FM_EXP_ADDR"], expect[first * eb:(first + n) * eb])]
    with open(out, "w") as f:
        for addr, data in blocks:
            assert addr % 8 == 0
            data += bytes(-len(data) % 8)
            f.write(f"@{(addr - DATA_SRAM) // 8:x}\n")
            for i in range(0, len(data), 8):
                f.write(int.from_bytes(data[i:i + 8], "little").to_bytes(8, "big").hex() + "\n")
    print(f"{out}: weight image {len(wimg)} B, images {first} .. {first + n - 1}")


if __name__ == "__main__":
    main()
