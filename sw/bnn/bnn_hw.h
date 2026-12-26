/* ============================================================================
 * bnn_hw.h - driver of the BNN accelerator in the NPU wrapper (firmware)
 *
 * Registers: soc/regs/npu_wrapper_regs.rdl (generated C header
 * soc/regs/generated/npu_wrapper_regs.h). A job:
 *   1. REG_BNN_MODE = kind of job; REG_BNN_CHUNKS/GROUPS/COLS = C, G, D, or
 *      REG_BNN_L1_* for a first-layer job; REG_BNN_WADDR/XADDR = weight
 *      block (parameters) and inputs (image)
 *   2. write DMA: REG_WDMA_ADDR = result, REG_WDMA_LEN = bytes, REG_WDMA_CTRL
 *   3. REG_BNN_CTRL.start
 *   4. the job is complete when the write DMA is done (REG_WDMA_STATUS.done,
 *      also the NPU interrupt if REG_IRQ_EN.done): the result is in memory
 * Weights in the Data SRAM, inputs in the Input SRAM (the second read port of
 * the NPU only reaches the Input SRAM), result in the Data SRAM.
 * ============================================================================ */
#ifndef BNN_HW_H
#define BNN_HW_H

#include <stdint.h>
#include "bnn_job.h"

typedef struct {
   uint32_t id, major, minor;   /* REG_BNN_ID */
   uint32_t M, N;               /* REG_BNN_CONFIG */
   uint32_t max_cols, xb_depth; /* REG_BNN_LIMITS */
   uint32_t l1_ver;             /* REG_BNN_CONFIG: first-layer unit (0: none, 2: general) */
   uint32_t l1_lb, l1_wdepth;   /* REG_BNN_L1_LIMITS: line buffer bytes, weight entries per lane */
} bnn_hw_info_t;

/* reads identification, configuration and limits; returns 0 if the NPU is
 * the BNN accelerator (ID 0x424E, "BN"), -1 otherwise (e.g. the stub) */
int  bnn_hw_init(bnn_hw_info_t *info);

/* programs and starts a job (returns at once) */
void bnn_hw_start(const bnn_job_t *job);

/* status after a job: 0 if no DMA error, else the two DMA status registers
 * (read side in bits 15:0, write side in bits 31:16); clears done and error */
uint32_t bnn_hw_finish(void);

/* bnn_run_fn: start, wait for REG_WDMA_STATUS.done by polling, finish;
 * user: pointer to a uint32_t that collects the errors (or NULL) */
void bnn_job_hw_poll(const bnn_job_t *job, void *user);

/* completed jobs (REG_BNN_STATUS.jobs, 16 bits) */
uint32_t bnn_hw_jobs(void);

#endif
