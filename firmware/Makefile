# =============================================================================
# Firmware of the Fashion-MNIST BNN (PicoRV32 + FreeRTOS, from the repository root)
#   make -C firmware                  fmnist_rtos (accelerator, interrupt),
#                                     fmnist_rtos_poll (accelerator, polling),
#                                     fmnist_rtos_cpu (CPU only), fmnist_l1bench (layer 1
#                                     on the CPU, bare metal), data image with NIMG test images
#                                     from index FIRST of the test set
#   make -C firmware M=8 N=256 NIMG=4
#   make -C firmware FIRST=20 NIMG=5  images 20..24 (parallel simulations)
# Output: build/fw/<M>x<N>/fmnist_rtos*.hex (Exec SRAM,
#         +FIRMWARE) and fmnist_data_<FIRST>_<NIMG>.hex (Data SRAM, +DATA)
# Run:    scripts/run.sh fw +FIRMWARE=build/fw/16x128/fmnist_rtos.hex \
#                           +DATA=build/fw/16x128/fmnist_data_0_10.hex
# Uses the startup code, console, FreeRTOS port and kernel of Edge-MPSoC
# (deps/Edge-MPSoC, unchanged) and the converter of sw/host.
# Toolchain: CROSS=riscv-none-elf- (xPack) or CROSS=riscv64-unknown-elf-
# =============================================================================
M     ?= 16
N     ?= 128
NIMG  ?= 10
FIRST ?= 0
NEXP  := $(shell echo $$(($(FIRST) + $(NIMG))))
CROSS ?= riscv-none-elf-
CC      := $(CROSS)gcc
OBJCOPY := $(CROSS)objcopy
SIZE    := $(CROSS)size
PYTHON  ?= python3

ROOT  := $(abspath ..)
MPSOC := $(ROOT)/deps/Edge-MPSoC/firmware
RTOS  := $(ROOT)/deps/Edge-MPSoC/deps/FreeRTOS-Kernel
HOST  := $(ROOT)/build/host/$(M)x$(N)
OUT   := $(ROOT)/build/fw/$(M)x$(N)
DATA  ?= $(ROOT)/data/fashion-mnist

# memories (soc/rtl/soc.sv): code and all CPU data in the 64 KiB Exec SRAM
# (firmware/link.ld.in); the Data SRAM holds weights and images
# (fmnist_layout.h)
EXEC_SIZE  := 0x10000
STACK_SIZE := 0x400

# PicoRV32 of the overlay: multiply and divide (ENABLE_FAST_MUL, ENABLE_DIV)
ARCH    := -march=rv32im -mabi=ilp32
INC     := -I$(ROOT)/firmware -I$(MPSOC)/common -I$(MPSOC)/common/libc -I$(MPSOC)/freertos/port \
           -I$(RTOS)/include -I$(ROOT)/sw/bnn -I$(ROOT)/sw/fmnist -I$(ROOT)/soc/regs/generated -I$(HOST)
CFLAGS  := $(ARCH) -O2 -g -ffreestanding -fno-builtin -ffunction-sections -fdata-sections \
           -Wall -Wextra -Wno-unused-parameter $(INC)
LDFLAGS  = $(ARCH) -nostdlib -nostartfiles -Wl,--gc-sections -Wl,--no-warn-rwx-segments -Wl,-T,$(OUT)/link.ld -Wl,-Map,$@.map

SRC := $(MPSOC)/common/crt0.S $(MPSOC)/common/console.c $(MPSOC)/common/libc_min.c \
       $(MPSOC)/freertos/port/port.c $(MPSOC)/freertos/port/portASM.S \
       $(RTOS)/tasks.c $(RTOS)/list.c $(RTOS)/queue.c $(RTOS)/portable/MemMang/heap_4.c \
       $(ROOT)/sw/fmnist/fmnist.c $(HOST)/fmnist_params.c $(ROOT)/sw/bnn/bnn_sw.c $(ROOT)/sw/bnn/bnn_hw.c \
       $(ROOT)/firmware/fmnist_rtos.c
HDR := $(wildcard $(ROOT)/firmware/*.h $(ROOT)/sw/bnn/*.h $(ROOT)/sw/fmnist/*.h) $(HOST)/fmnist_params.h

.PHONY: all clean
DATA_HEX := $(OUT)/fmnist_data_$(FIRST)_$(NIMG).hex
all: $(OUT)/fmnist_rtos.hex $(OUT)/fmnist_rtos_poll.hex $(OUT)/fmnist_rtos_cpu.hex $(OUT)/fmnist_l1bench.hex $(DATA_HEX)

# converter output and expected results of the host (sw/host/Makefile)
$(HOST)/fmnist_params.h $(HOST)/fmnist_params.c $(HOST)/fmnist_weights.bin: FORCE
	@$(MAKE) -s -C $(ROOT)/sw/host M=$(M) N=$(N) params
$(HOST)/expect_$(NEXP).bin: $(HOST)/fmnist_weights.bin
	@$(MAKE) -s -C $(ROOT)/sw/host M=$(M) N=$(N) NIMG=$(NEXP) expect

$(OUT)/link.ld: $(ROOT)/firmware/link.ld.in Makefile
	@mkdir -p $(OUT)
	$(CC) -E -P -x c -DEXEC_SIZE=$(EXEC_SIZE) -DSTACK_SIZE=$(STACK_SIZE) $< -o $@

$(OUT)/fmnist_rtos.elf: $(SRC) $(HDR) $(OUT)/link.ld
	$(CC) $(CFLAGS) $(LDFLAGS) $(SRC) -lgcc -o $@

$(OUT)/fmnist_rtos_poll.elf: $(SRC) $(HDR) $(OUT)/link.ld
	$(CC) $(CFLAGS) -DFM_POLL $(LDFLAGS) $(SRC) -lgcc -o $@

$(OUT)/fmnist_rtos_cpu.elf: $(SRC) $(HDR) $(OUT)/link.ld
	$(CC) $(CFLAGS) -DFM_CPU_ONLY $(LDFLAGS) $(SRC) -lgcc -o $@

BENCH_SRC := $(MPSOC)/common/crt0.S $(MPSOC)/common/console.c $(MPSOC)/common/libc_min.c \
             $(MPSOC)/common/irq_default.c $(ROOT)/sw/fmnist/fmnist.c $(HOST)/fmnist_params.c \
             $(ROOT)/firmware/fmnist_l1bench.c
$(OUT)/fmnist_l1bench.elf: $(BENCH_SRC) $(HDR) $(OUT)/link.ld
	$(CC) $(CFLAGS) $(LDFLAGS) $(BENCH_SRC) -lgcc -o $@

$(OUT)/%.hex: $(OUT)/%.elf $(MPSOC)/scripts/bin2hex64.py
	$(OBJCOPY) -O binary $< $(OUT)/$*.bin
	$(PYTHON) $(MPSOC)/scripts/bin2hex64.py $(OUT)/$*.bin $@ $(EXEC_SIZE)
	@$(SIZE) $<

$(DATA_HEX): $(ROOT)/sw/tools/fmnist_data.py $(ROOT)/firmware/fmnist_layout.h \
             $(HOST)/fmnist_weights.bin $(HOST)/expect_$(NEXP).bin
	@mkdir -p $(OUT)
	$(PYTHON) $< $(ROOT)/firmware/fmnist_layout.h $(HOST)/fmnist_params.h $(HOST)/fmnist_weights.bin \
	   $(DATA)/t10k-images-idx3-ubyte $(HOST)/expect_$(NEXP).bin $(FIRST) $(NIMG) $@

clean:
	rm -rf $(ROOT)/build/fw

FORCE:
