/* ============================================================================
 * bnn_hw.c - driver of the BNN accelerator (bnn_hw.h)
 *
 * Register offsets and fields come from the generated header (offsetof on the
 * register struct, *_bm / *_bp masks); the accesses are 32-bit volatile
 * accesses here, not through the packed struct, so that the compiler never
 * splits them into byte accesses.
 * ============================================================================ */
#include <stddef.h>
#include "bnn_hw.h"
#include "soc.h"
#include "npu_wrapper_regs.h"

#define R(reg)      REG32(NPU_BASE + offsetof(npu_wrapper_regs_t, reg))
#define F(v, r, f)  (((v) & NPU_WRAPPER_REGS__##r##__##f##_bm) >> NPU_WRAPPER_REGS__##r##__##f##_bp)

static uint32_t bnn_m = 1;   /* M of the core (bnn_hw_init) */

int bnn_hw_init(bnn_hw_info_t *info)
{
   uint32_t id = R(REG_BNN_ID), cfg = R(REG_BNN_CONFIG), lim = R(REG_BNN_LIMITS);
   info->id       = F(id, REG_BNN_ID, ID);
   info->major    = F(id, REG_BNN_ID, MAJOR);
   info->minor    = F(id, REG_BNN_ID, MINOR);
   info->M        = F(cfg, REG_BNN_CONFIG, M);
   info->N        = F(cfg, REG_BNN_CONFIG, N);
   info->max_cols = F(lim, REG_BNN_LIMITS, MAX_COLS);
   info->xb_depth = F(lim, REG_BNN_LIMITS, XB_DEPTH);
   info->l1_ver   = F(cfg, REG_BNN_CONFIG, L1_VER);
   uint32_t l1l   = R(REG_BNN_L1_LIMITS);
   info->l1_lb     = F(l1l, REG_BNN_L1_LIMITS, LB_BYTES);
   info->l1_wdepth = F(l1l, REG_BNN_L1_LIMITS, WDEPTH);
   if (info->id != 0x424E || info->M == 0) return -1;
   bnn_m = info->M;
   return 0;
}

#define V(r, f, v)  (((uint32_t)(v) << NPU_WRAPPER_REGS__##r##__##f##_bp) & NPU_WRAPPER_REGS__##r##__##f##_bm)

void bnn_hw_start(const bnn_job_t *job)
{
   R(REG_BNN_MODE) = V(REG_BNN_MODE, MODE, job->l1);
   if (job->l1) {
      R(REG_BNN_L1_SIZE) = V(REG_BNN_L1_SIZE, WIDTH, job->W) | V(REG_BNN_L1_SIZE, HEIGHT, job->H);
      R(REG_BNN_L1_OUT)  = V(REG_BNN_L1_OUT, WIDTH, job->WO) | V(REG_BNN_L1_OUT, HEIGHT, job->HO);
      R(REG_BNN_L1_CONV) = V(REG_BNN_L1_CONV, CIN, job->CIN) | V(REG_BNN_L1_CONV, SGN, job->SGN) |
                           V(REG_BNN_L1_CONV, KH, job->KH) | V(REG_BNN_L1_CONV, KW, job->KW) |
                           V(REG_BNN_L1_CONV, STRIDE, job->S) | V(REG_BNN_L1_CONV, PAD_T, job->PT) |
                           V(REG_BNN_L1_CONV, PAD_L, job->PL) | V(REG_BNN_L1_CONV, POOL, job->Z);
      R(REG_BNN_L1_CHAN) = V(REG_BNN_L1_CHAN, COUT, job->COUT);
   } else {
      R(REG_BNN_CHUNKS) = job->C;
      R(REG_BNN_GROUPS) = job->G;
      R(REG_BNN_COLS)   = job->D;
   }
   R(REG_BNN_WADDR)  = (uint32_t)(uintptr_t)job->w;
   R(REG_BNN_XADDR)  = (uint32_t)(uintptr_t)job->x;
   R(REG_WDMA_ADDR)  = (uint32_t)(uintptr_t)job->out;
   R(REG_WDMA_LEN)   = 8 * (job->l1 ? bnn_l1_owords(job->WO, job->HO, job->COUT)
                                    : bnn_owords(bnn_m, job->G, job->D));
   R(REG_WDMA_CTRL)  = 1;
   R(REG_BNN_CTRL)   = 1;
}

uint32_t bnn_hw_finish(void)
{
   const uint32_t clr = NPU_WRAPPER_REGS__REG_RDMA_STATUS__DONE_bm | NPU_WRAPPER_REGS__REG_RDMA_STATUS__ERROR_bm;
   uint32_t rd = R(REG_RDMA_STATUS), wr = R(REG_WDMA_STATUS);
   uint32_t err = ((rd & NPU_WRAPPER_REGS__REG_RDMA_STATUS__ERROR_bm) ||
                   (wr & NPU_WRAPPER_REGS__REG_WDMA_STATUS__ERROR_bm)) ? ((wr << 16) | (rd & 0xFFFF)) : 0;
   R(REG_RDMA_STATUS) = clr;   /* write 1 to clear */
   R(REG_WDMA_STATUS) = clr;
   return err;
}

void bnn_job_hw_poll(const bnn_job_t *job, void *user)
{
   bnn_hw_start(job);
   while (!(R(REG_WDMA_STATUS) & NPU_WRAPPER_REGS__REG_WDMA_STATUS__DONE_bm)) ;
   uint32_t err = bnn_hw_finish();
   if (user && err) *(uint32_t *)user = err;
}

uint32_t bnn_hw_jobs(void)
{
   return F(R(REG_BNN_STATUS), REG_BNN_STATUS, JOBS);
}
