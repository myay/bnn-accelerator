/* ============================================================================
 * fmnist_rtos - Fashion-MNIST inference as a FreeRTOS task (PicoRV32)
 *
 *   infer       for each test image in the Data SRAM (fmnist_layout.h): the
 *               integer network (sw/fmnist), layers 1, 4 and 8 as jobs on
 *               the BNN accelerator (layer 1 on its first-layer unit); the
 *               task sleeps during a job until the NPU
 *               interrupt (task notification from the interrupt handler).
 *               Checks the 10 outputs of every image against the host
 *               (expected results in the data image), counts the cycles of
 *               each layer (rdcycle), prints a summary, ends the simulation.
 *   background  lowest priority, runs only while the inference task sleeps
 *               during a job: counts its loop iterations, i.e. other work
 *               that the CPU does while the accelerator computes.
 * Printed per layer: cycles and instructions (rdcycle, rdinstret), and the
 * cycles the inference task slept in jobs (CPU free for other tasks).
 *
 * Build options (for the comparisons):
 *   FM_CPU_ONLY  everything on the CPU: layer 1 by fm_layer1_fast, the jobs
 *                of layers 4 and 8 by bnn_job_sw (bit-exact model of the core)
 *   FM_POLL      the task waits for a job by polling REG_WDMA_STATUS instead
 *                of sleeping until the interrupt (no context switch; the
 *                background task gets no time)
 * Exit code: number of images whose outputs differ from the host, or an
 * error code >= 0xA0 (0xB0: wrong data image, 0xB1: no or wrong accelerator,
 * 0xB2: job timeout, 0xB3: DMA error).
 * ========================================================================== */
#include <stdint.h>
#include "FreeRTOS.h"
#include "task.h"
#include "soc.h"
#include "console.h"
#include "fmnist.h"
#include "fmnist_layout.h"
#include "bnn_hw.h"

#define PRIO_BACKGROUND  1
#define PRIO_INFER       2
#define STACK_WORDS      384

static TaskHandle_t       xInfer;
static volatile uint32_t  ulJobErr;     /* DMA status of a failed job (interrupt handler or driver) */
static volatile uint32_t  ulBgLoops;    /* loop iterations of the background task */
static uint32_t           ulWait;       /* cycles slept in jobs */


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

static void prvFail(uint32_t code, const char *what)
{
   con_printf("fmnist_rtos: %s\n", what);
   sim_exit(code);
}

#if !defined(FM_CPU_ONLY) && !defined(FM_POLL)
/* ---- a job on the accelerator: start, sleep until the NPU interrupt ---- */
static void prvRunJob(const bnn_job_t *job, void *user)
{
   (void)user;
   bnn_hw_start(job);
   uint32_t t0 = rdcycle();
   if (ulTaskNotifyTake(pdTRUE, pdMS_TO_TICKS(50)) == 0) prvFail(0xB2, "job timeout (no NPU interrupt)");
   ulWait += rdcycle() - t0;
   if (ulJobErr) {
      con_printf("DMA status %x\n", ulJobErr);
      prvFail(0xB3, "DMA error in a job");
   }
}
#endif

/* peripheral interrupts (called by the port in the interrupt handler) */
void vApplicationIrqHandler(uint32_t ulIrqs)
{
   BaseType_t xWoken = pdFALSE;
   if (ulIrqs & (1u << 3)) {                  /* NPU: write DMA done */
      uint32_t err = bnn_hw_finish();         /* clears done: the IRQ falls */
      if (err) ulJobErr = err;
      vTaskNotifyGiveFromISR(xInfer, &xWoken);
   }
   portYIELD_FROM_ISR(xWoken);
}

/* ---- background task: other work while the inference task sleeps ---- */
static void vBackground(void *pv)
{
   (void)pv;
   for (;;) ulBgLoops++;
}

/* ---- inference task ---- */
static void vInfer(void *pv)
{
   (void)pv;
   const uint32_t *hdr = (const uint32_t *)FM_HDR_ADDR;
   uint32_t n = hdr[3], first = hdr[5], diff = 0, correct = 0;
   uint32_t sum[5] = {0}, isum[5] = {0}, t[6], in[6], total = 0;
   static uint64_t l3[196], l4[196], l6[49], l9[32];
   fm_ctx_t ctx;

   if (hdr[0] != FM_MAGIC || hdr[1] != FM_M || hdr[2] != FM_N || hdr[4] != FM_WIMG_WORDS ||
       n == 0 || n > FM_IMG_MAX)
      prvFail(0xB0, "the data image (+DATA) does not match this firmware (M, N, weights)");

   ctx.wimg = (const uint64_t *)FM_WIMG_ADDR;
   ctx.xbuf = (uint64_t *)FM_XBUF_ADDR;
   ctx.obuf = (uint64_t *)FM_OBUF_ADDR;
   ctx.jobs = 0;
#ifdef FM_CPU_ONLY
   static bnn_cfg_t cfg = { FM_M, FM_N };
   ctx.run = bnn_job_sw;
   ctx.user = &cfg;
   con_printf("fmnist_rtos: %u image(s), M=%u N=%u, all layers on the CPU (FM_CPU_ONLY)\n", n, FM_M, FM_N);
#else
   bnn_hw_info_t info;
   if (bnn_hw_init(&info) != 0) prvFail(0xB1, "no BNN accelerator (REG_BNN_ID)");
   if (info.M != FM_M || info.N != FM_N || info.max_cols < FM_R || info.xb_depth < FM_XB_DEPTH ||
       info.l1_wmax < 28)
      prvFail(0xB1, "the accelerator does not match the weight image (REG_BNN_CONFIG, REG_BNN_LIMITS)");
#ifdef FM_POLL
   ctx.run = bnn_job_hw_poll;
   ctx.user = (void *)&ulJobErr;     /* set by the driver after a DMA error */
   con_printf("fmnist_rtos: %u image(s), BNN accelerator %u.%u, M=%u N=%u, polling (FM_POLL)\n",
              n, info.major, info.minor, FM_M, FM_N);
#else
   ctx.run = prvRunJob;
   ctx.user = 0;
   NPU_IRQ_EN = 1;
   con_printf("fmnist_rtos: %u image(s), BNN accelerator %u.%u, M=%u N=%u\n", n, info.major, info.minor, FM_M, FM_N);
#endif
#endif

   for (uint32_t k = 0; k < n; k++) {
      const uint8_t *img = (const uint8_t *)(FM_IMG_ADDR + k * FM_IMG_BYTES);
      const int16_t *exp = (const int16_t *)(FM_EXP_ADDR + k * FM_EXP_BYTES);
      int16_t out[10];
      int cls, same = 1;

      in[0] = rdinstret(); t[0] = rdcycle();
#ifdef FM_CPU_ONLY
      fm_layer1_fast(img, l3);   t[1] = rdcycle(); in[1] = rdinstret();
#else
      fm_layer1_acc(&ctx, img, l3); t[1] = rdcycle(); in[1] = rdinstret();
#endif
      fm_layer4(&ctx, l3, l4);   t[2] = rdcycle(); in[2] = rdinstret();
      fm_pool(l4, l6);           t[3] = rdcycle(); in[3] = rdinstret();
      fm_layer8(&ctx, l6, l9);   t[4] = rdcycle(); in[4] = rdinstret();
      cls = fm_layer10(l9, out); t[5] = rdcycle(); in[5] = rdinstret();

      if (ulJobErr) {
         con_printf("DMA status %x\n", ulJobErr);
         prvFail(0xB3, "DMA error in a job");
      }
      for (int j = 0; j < 10; j++) same &= (out[j] == exp[j]);
      same &= (cls == exp[10]);
      diff += !same;
      correct += (cls == exp[11]);
      for (int j = 0; j < 5; j++) {
         sum[j] += t[j + 1] - t[j];
         isum[j] += in[j + 1] - in[j];
      }
      total += t[5] - t[0];
      con_printf("image %u: class %u, label %u, %s, %u cycles (L1 %u, L4 %u, pool %u, L8 %u, L10 %u)\n",
                 first + k, (uint32_t)cls, (uint32_t)exp[11], same ? "as host" : "DIFFERENT FROM HOST",
                 t[5] - t[0], t[1] - t[0], t[2] - t[1], t[3] - t[2], t[4] - t[3], t[5] - t[4]);
   }

   con_printf("per image (mean of %u): %u cycles: L1 %u, L4 %u, pool %u, L8 %u, L10 %u\n",
              n, total / n, sum[0] / n, sum[1] / n, sum[2] / n, sum[3] / n, sum[4] / n);
   con_printf("instructions per image: L1 %u, L4 %u, pool %u, L8 %u, L10 %u (all tasks and interrupts)\n",
              isum[0] / n, isum[1] / n, isum[2] / n, isum[3] / n, isum[4] / n);
   con_printf("jobs: %u per image; slept in jobs: %u cycles per image; background task: %u loops\n",
              ctx.jobs / n, ulWait / n, ulBgLoops);
   con_printf("accuracy: %u of %u correct\n", correct, n);
   con_printf("fmnist_rtos: %u of %u image(s) differ from the host\n", diff, n);
   sim_exit(diff);
}

/* ---- hooks ---- */
void vAssertCalled(int line)
{
   portDISABLE_INTERRUPTS();
   con_printf("FreeRTOS assert at line %d\n", line);
   sim_exit(0xA0);
}

void vPortFatalError(const char *pcWhat, uint32_t ulPc)
{
   con_printf("fatal: %s at pc %x\n", pcWhat, ulPc);
   sim_exit(0xA1);
}

void vApplicationStackOverflowHook(TaskHandle_t xTask, char *pcName)
{
   (void)xTask;
   con_printf("stack overflow in task %s\n", pcName);
   sim_exit(0xA2);
}

void vApplicationMallocFailedHook(void)
{
   con_puts("malloc failed (configTOTAL_HEAP_SIZE)\n");
   sim_exit(0xA3);
}

int main(void)
{
   if (xTaskCreate(vInfer, "infer", STACK_WORDS, 0, PRIO_INFER, &xInfer) != pdPASS ||
       xTaskCreate(vBackground, "bg", configMINIMAL_STACK_SIZE, 0, PRIO_BACKGROUND, 0) != pdPASS)
      prvFail(0xA4, "xTaskCreate failed");
   vTaskStartScheduler();
   return 0xA5;
}
