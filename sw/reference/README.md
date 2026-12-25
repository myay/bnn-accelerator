# Reference: the original Fashion-MNIST BNN

The C++ program of the binarized neural network for Fashion-MNIST
(`EVAL_BIN_ORIG_FASHION`), as it was provided. **The files are unchanged**,
including the line endings. Everything in `sw/fmnist` is checked against them.

| File | Content |
|---|---|
| `net.cpp`, `net.hpp` | the network (`predict_NeuralNet`): float and short arithmetic |
| `netW.hpp` | weights, biases and thresholds of all layers |
| `main.cpp`, `MNISTLoader.h` | benchmark: accuracy and latency over the test set |
| `Makefile` | original build commands |

## The network

| Layer | Operation | Output |
|---|---|---|
| 1 | conv 3x3, 1 → 64 channels, float weights ±1 on the 8-bit image, float bias | 28×28×64 float |
| 2 | max-pool 2×2 | 14×14×64 |
| 3 | threshold (short) | 14×14×64 bits |
| 4 | binary conv 3x3, 64 → 64 (XNOR, popcount), bias truncated to short | 14×14×64 short |
| 5 | max-pool 2×2 | 7×7×64 |
| 6 | threshold (signed char) | 7×7×64 bits |
| 7 | flatten | 3136 bits |
| 8 | binary dense 3136 → 2048 | 2048 short |
| 9 | threshold (short) | 2048 bits |
| 10 | binary dense 2048 → 10 | 10 short; the class is the first maximum |

There is no softmax: the class is the argmax of the 10 outputs.

## Build

```bash
scripts/get_fashion_mnist.sh      # test set into data/fashion-mnist
make -C sw/host ref               # Accuracy: 85.9 %
```

`net.cpp` uses `std::numeric_limits` without including `<limits>`. Older
compilers got it through `<algorithm>`, current GCC does not, so the build adds
it on the command line (`-include limits`) and the file stays unchanged.

## SHA-256

```
fbfdb7a725a29b25afae4fdb7ae152e5ce22c5f8e19b46a44421ba6d746b939e  main.cpp
efd7e0910e797b1e6b3b331824eb304bfb5d87a0b125fe032f8f44fb09fbdf9d  Makefile
c30c8a7339f71c3869e2775b10dcb529254477f8bf05cf2b3455c62294801f25  MNISTLoader.h
47ff8144c8b5657ad9959f503f5a9eba334ab627393ae37ca9ce7230de78b4f7  net.cpp
ba254a58b4d94b7fd1702995b921d67136638b691c33635ed021a3b9d076dcbd  net.hpp
70bac9daee97055f34cf0abdef985394234f79d159a42b8fccaa5c416a4ba55b  netW.hpp
```
