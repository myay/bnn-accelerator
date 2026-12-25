# =============================================================================
# Host build of the Fashion-MNIST BNN (from the repository root):
#   make -C sw/host check          converter, integer network vs. original (all images)
#   make -C sw/host check M=8 N=256
#   make -C sw/host ref            the original program (sw/reference) alone
#   make -C sw/host params         converter output only (used by firmware/Makefile)
#   make -C sw/host expect NIMG=10 expected results of the first NIMG images
# Needs the test set: scripts/get_fashion_mnist.sh
# Output: build/host/<M>x<N>/ (fmnist_weights.bin, fmnist_params.*, programs)
# =============================================================================
M    ?= 16
N    ?= 128
NIMG ?= 10
ROOT := $(abspath ../..)
DATA ?= $(ROOT)/data/fashion-mnist
OUT  := $(ROOT)/build/host/$(M)x$(N)
REF  := $(ROOT)/sw/reference

CXX      ?= g++
CC       ?= gcc
CXXFLAGS := -O2 -std=c++14 -w
CFLAGS   := -O2 -std=c99 -Wall -Wextra -I$(ROOT)/sw/bnn -I$(ROOT)/sw/fmnist -I$(OUT)

.PHONY: all check ref params expect clean
all: $(OUT)/fmnist_host
params: $(OUT)/fmnist_params.h
expect: $(OUT)/expect_$(NIMG).bin

# converter: compiled with the weights of the original
$(OUT)/fmnist_convert: $(ROOT)/sw/tools/fmnist_convert.cpp $(REF)/netW.hpp
	@mkdir -p $(OUT)
	$(CXX) $(CXXFLAGS) $< -o $@

$(OUT)/fmnist_params.h $(OUT)/fmnist_params.c $(OUT)/fmnist_weights.bin: $(OUT)/fmnist_convert
	$< $(M) $(N) $(OUT)

C_SRC := $(ROOT)/sw/fmnist/fmnist.c $(ROOT)/sw/bnn/bnn_sw.c $(OUT)/fmnist_params.c
C_OBJ := $(addprefix $(OUT)/,$(notdir $(C_SRC:.c=.o)))
vpath %.c $(ROOT)/sw/fmnist $(ROOT)/sw/bnn $(OUT)

$(OUT)/%.o: %.c $(OUT)/fmnist_params.h $(ROOT)/sw/fmnist/fmnist.h $(ROOT)/sw/bnn/bnn_job.h
	$(CC) $(CFLAGS) -c $< -o $@

# the original net.cpp needs <limits> (std::numeric_limits), which newer
# compilers no longer include through <algorithm>: added on the command line,
# the file itself stays unchanged
$(OUT)/net.o: $(REF)/net.cpp $(REF)/netW.hpp
	@mkdir -p $(OUT)
	$(CXX) $(CXXFLAGS) -O3 -include limits -c $< -o $@

$(OUT)/fmnist_host: fmnist_host.cpp $(OUT)/net.o $(C_OBJ)
	$(CXX) $(CXXFLAGS) -I$(ROOT)/sw/bnn -I$(ROOT)/sw/fmnist -I$(OUT) $^ -o $@

# results of the first NIMG images for the firmware (checked there per image)
$(OUT)/expect_$(NIMG).bin: $(OUT)/fmnist_host
	$< $(DATA) $(OUT)/fmnist_weights.bin $(NIMG) $@ > $(OUT)/expect_$(NIMG).log || { cat $(OUT)/expect_$(NIMG).log; exit 1; }

check: $(OUT)/fmnist_host
	$< $(DATA) $(OUT)/fmnist_weights.bin

# the original program as published (reads the test set from the working directory)
ref:
	@mkdir -p $(ROOT)/build/host
	$(CXX) $(CXXFLAGS) -O3 -include limits $(REF)/main.cpp $(REF)/net.cpp -o $(ROOT)/build/host/reference
	cd $(DATA) && $(ROOT)/build/host/reference

clean:
	rm -rf $(ROOT)/build/host
