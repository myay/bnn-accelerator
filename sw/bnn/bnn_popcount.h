/* ============================================================================
 * bnn_popcount.h - population count of a 64-bit word
 *
 * 64-bit hosts: the compiler builtin (one instruction on x86).
 * RV32 (PicoRV32): the bit-parallel sum on the two 32-bit halves, added after
 * the nibble step, and one multiplication for the byte sum (about 20
 * instructions; the libgcc routine behind the builtin takes more).
 * ============================================================================ */
#ifndef BNN_POPCOUNT_H
#define BNN_POPCOUNT_H

#include <stdint.h>

/* bit-parallel version (used on RV32, tested on the host by fmnist_host) */
static inline uint32_t bnn_popcount64_swar(uint64_t v)
{
   uint32_t a = (uint32_t)v, b = (uint32_t)(v >> 32);
   a = a - ((a >> 1) & 0x55555555u);
   b = b - ((b >> 1) & 0x55555555u);
   a = (a & 0x33333333u) + ((a >> 2) & 0x33333333u);
   b = (b & 0x33333333u) + ((b >> 2) & 0x33333333u);
   a = ((a + (a >> 4)) & 0x0F0F0F0Fu) + ((b + (b >> 4)) & 0x0F0F0F0Fu);   /* bytes <= 16 */
   return (a * 0x01010101u) >> 24;
}

static inline uint32_t bnn_popcount64(uint64_t v)
{
#if defined(__GNUC__) && (UINTPTR_MAX > 0xFFFFFFFFu)
   return (uint32_t)__builtin_popcountll(v);
#else
   return bnn_popcount64_swar(v);
#endif
}

#endif
