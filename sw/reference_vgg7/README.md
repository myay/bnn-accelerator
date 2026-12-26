# Reference: the original VGG7 BNN for CIFAR-10

The C++ program of the binarized VGG7 network for CIFAR-10
(`EVAL_BIN_ORIG_CIFAR`), as it was provided. **The files are unchanged.**
Everything in `sw/vgg7` is checked against them.

| File | Content |
|---|---|
| `net.cpp`, `net.hpp` | the network (`predict_NeuralNet`): float arithmetic and 64-bit XNOR/popcount |
| `netW.hpp` | weights, biases and thresholds of all layers |
| `main.cpp`, `include/cifar/cifar10_reader.hpp` | benchmark: accuracy and latency over the test set; the CIFAR-10 reader (MIT license, `LICENSE`, `README.rst`) |
| `Makefile`, `arrays.txt` | original build commands, list of the layer buffers |

## The network

| Layer | Operation | Output |
|---|---|---|
| 1, 2 | conv 3x3, 3 → 128 channels, weights ±1 on the 8-bit RGB image, float bias; threshold | 32×32×128 bits |
| 3, 4, 5 | binary conv 3x3, 128 → 128, float bias; max-pool 2×2; threshold | 16×16×128 bits |
| 6, 7 | binary conv 3x3, 128 → 256; threshold | 16×16×256 bits |
| 8, 9, 10 | binary conv 3x3, 256 → 256; max-pool 2×2; threshold | 8×8×256 bits |
| 11, 12 | binary conv 3x3, 256 → 512; threshold | 8×8×512 bits |
| 13, 14, 15 | binary conv 3x3, 512 → 512; max-pool 2×2; threshold | 4×4×512 bits |
| 16, 17, 18 | flatten; binary dense 8192 → 1024; threshold | 1024 bits |
| 19 | binary dense 1024 → 10 (float bias) | 10 scores; the class is the first maximum |

A binary conv adds `2 * popcount(XNOR) - 64` per 64-bit word of the
neighbours inside the image (missing neighbours at the border are skipped).
Channel `c` is bit `63 - c % 64` of word `c / 64`.
