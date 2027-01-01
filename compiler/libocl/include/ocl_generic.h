/*
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 */
/* Functions with pointers to the generic address space. ocl_generic.cl defines the four macros differently and gets
 * the code of the functions from the same lists */
#ifndef __OCL_GENERIC_H__
#define __OCL_GENERIC_H__

#include "ocl_types.h"
#include "ocl_atomic.h"

#ifdef __opencl_c_generic_address_space

#ifndef GENERIC_LOAD
#define GENERIC_LOAD(RESULT, NAME, TYPE) OVERLOADABLE RESULT NAME(size_t offset, const __generic TYPE *p);
#define GENERIC_STORE(VALUE, NAME, TYPE) OVERLOADABLE void NAME(VALUE data, size_t offset, __generic TYPE *p);
#define GENERIC_RESULT(TYPE, NAME, SECOND) OVERLOADABLE TYPE NAME(TYPE x, __generic SECOND *p);
#define GENERIC_RESULT2(TYPE, NAME, SECOND) OVERLOADABLE TYPE NAME(TYPE x, TYPE y, __generic SECOND *p);
OVERLOADABLE cl_mem_fence_flags get_fence(const __generic void *p);
OVERLOADABLE void wait_group_events(int num_events, __generic event_t *event_list);
#endif

#define VECTORS(TYPE)                   \
  GENERIC_LOAD(TYPE##2, vload2, TYPE)   \
  GENERIC_LOAD(TYPE##3, vload3, TYPE)   \
  GENERIC_LOAD(TYPE##4, vload4, TYPE)   \
  GENERIC_LOAD(TYPE##8, vload8, TYPE)   \
  GENERIC_LOAD(TYPE##16, vload16, TYPE) \
  GENERIC_STORE(TYPE##2, vstore2, TYPE) \
  GENERIC_STORE(TYPE##3, vstore3, TYPE) \
  GENERIC_STORE(TYPE##4, vstore4, TYPE) \
  GENERIC_STORE(TYPE##8, vstore8, TYPE) \
  GENERIC_STORE(TYPE##16, vstore16, TYPE)
VECTORS(char)
VECTORS(uchar)
VECTORS(short)
VECTORS(ushort)
VECTORS(int)
VECTORS(uint)
VECTORS(long)
VECTORS(ulong)
VECTORS(float)
VECTORS(double)
VECTORS(half)
#undef VECTORS

#define HALF_LOAD(N) GENERIC_LOAD(float##N, vload_half##N, half) GENERIC_LOAD(float##N, vloada_half##N, half)
#define HALF_STORE(TYPE, N, ROUND) \
  GENERIC_STORE(TYPE##N, vstore_half##N##ROUND, half) GENERIC_STORE(TYPE##N, vstorea_half##N##ROUND, half)
#define HALF_ROUND(TYPE, N) \
  HALF_STORE(TYPE, N, )     \
  HALF_STORE(TYPE, N, _rte) \
  HALF_STORE(TYPE, N, _rtz) \
  HALF_STORE(TYPE, N, _rtp) \
  HALF_STORE(TYPE, N, _rtn)
#define HALF(N) HALF_LOAD(N) HALF_ROUND(float, N) HALF_ROUND(double, N)
HALF()
HALF(2)
HALF(3)
HALF(4)
HALF(8)
HALF(16)
#undef HALF
#undef HALF_ROUND
#undef HALF_STORE
#undef HALF_LOAD

#define MATH(TYPE, N)                       \
  GENERIC_RESULT(TYPE##N, fract, TYPE##N)   \
  GENERIC_RESULT(TYPE##N, modf, TYPE##N)    \
  GENERIC_RESULT(TYPE##N, sincos, TYPE##N)  \
  GENERIC_RESULT(TYPE##N, frexp, int##N)    \
  GENERIC_RESULT(TYPE##N, lgamma_r, int##N) \
  GENERIC_RESULT2(TYPE##N, remquo, int##N)
#define MATH_ALL(TYPE) MATH(TYPE, ) MATH(TYPE, 2) MATH(TYPE, 3) MATH(TYPE, 4) MATH(TYPE, 8) MATH(TYPE, 16)
MATH_ALL(float)
MATH_ALL(double)
MATH_ALL(half)
#undef MATH_ALL
#undef MATH

#undef GENERIC_LOAD
#undef GENERIC_STORE
#undef GENERIC_RESULT
#undef GENERIC_RESULT2

#endif
#endif /* __OCL_GENERIC_H__ */
