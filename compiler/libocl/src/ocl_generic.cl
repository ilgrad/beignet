/*
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 */
/* Each function looks for the kind of memory once. The compiler removes the search when it knows the answer */
#include "ocl_sync.h"
#include "ocl_vload.h"
#include "ocl_math.h"
#include "ocl_math_double.h"
#include "ocl_generic_space.h"

#define GENERIC_LOAD(RESULT, NAME, TYPE) \
  OVERLOADABLE RESULT NAME(size_t offset, const __generic TYPE *p) { \
    switch (__gen_ocl_space(p)) { \
      case SPACE_LOCAL: return NAME(offset, (const __local TYPE *)p); \
      case SPACE_PRIVATE: return NAME(offset, (const __private TYPE *)p); \
      default: return NAME(offset, (const __global TYPE *)p); \
    } \
  }
#define GENERIC_STORE(VALUE, NAME, TYPE) \
  OVERLOADABLE void NAME(VALUE data, size_t offset, __generic TYPE *p) { \
    switch (__gen_ocl_space(p)) { \
      case SPACE_LOCAL: NAME(data, offset, (__local TYPE *)p); break; \
      case SPACE_PRIVATE: NAME(data, offset, (__private TYPE *)p); break; \
      default: NAME(data, offset, (__global TYPE *)p); \
    } \
  }
#define GENERIC_RESULT(TYPE, NAME, SECOND) \
  OVERLOADABLE TYPE NAME(TYPE x, __generic SECOND *p) { \
    __private SECOND second; \
    TYPE result = NAME(x, &second); \
    *p = second; \
    return result; \
  }
#define GENERIC_RESULT2(TYPE, NAME, SECOND) \
  OVERLOADABLE TYPE NAME(TYPE x, TYPE y, __generic SECOND *p) { \
    __private SECOND second; \
    TYPE result = NAME(x, y, &second); \
    *p = second; \
    return result; \
  }
#include "ocl_generic.h"

OVERLOADABLE cl_mem_fence_flags get_fence(const __generic void *p) {
  return __gen_ocl_space(p) == SPACE_LOCAL ? CLK_LOCAL_MEM_FENCE : CLK_GLOBAL_MEM_FENCE;
}

OVERLOADABLE void wait_group_events(int num_events, __generic event_t *event_list) {
  barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
}

/* Clang calls these for to_global(), to_local() and to_private() */
__global void *__to_global(__generic void *p) {
  return __gen_ocl_space(p) == SPACE_GLOBAL ? (__global void *)p : 0;
}
__local void *__to_local(__generic void *p) { return __gen_ocl_space(p) == SPACE_LOCAL ? (__local void *)p : 0; }
__private void *__to_private(__generic void *p) {
  return __gen_ocl_space(p) == SPACE_PRIVATE ? (__private void *)p : 0;
}
