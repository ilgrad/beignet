/*
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 */
/* The atomic types and memory fences of OpenCL C 2.0 and newer */
#ifndef __OCL_ATOMIC_H__
#define __OCL_ATOMIC_H__

#include "ocl_types.h"

#if __OPENCL_C_VERSION__ >= 200

#define ATOMIC_VAR_INIT(x) (x)
#define ATOMIC_FLAG_INIT 0

typedef enum memory_order {
  memory_order_relaxed = __ATOMIC_RELAXED,
  memory_order_acquire = __ATOMIC_ACQUIRE,
  memory_order_release = __ATOMIC_RELEASE,
  memory_order_acq_rel = __ATOMIC_ACQ_REL,
  memory_order_seq_cst = __ATOMIC_SEQ_CST
} memory_order;

typedef enum memory_scope {
  memory_scope_work_item = __OPENCL_MEMORY_SCOPE_WORK_ITEM,
  memory_scope_sub_group = __OPENCL_MEMORY_SCOPE_SUB_GROUP,
  memory_scope_work_group = __OPENCL_MEMORY_SCOPE_WORK_GROUP,
  memory_scope_device = __OPENCL_MEMORY_SCOPE_DEVICE,
#ifdef __opencl_c_atomic_scope_all_devices
  memory_scope_all_svm_devices = __OPENCL_MEMORY_SCOPE_ALL_SVM_DEVICES,
  memory_scope_all_devices = memory_scope_all_svm_devices,
#endif
} memory_scope;

OVERLOADABLE void atomic_work_item_fence(cl_mem_fence_flags flags, memory_order order, memory_scope scope);
OVERLOADABLE void work_group_barrier(cl_mem_fence_flags flags);
OVERLOADABLE void work_group_barrier(cl_mem_fence_flags flags, memory_scope scope);
OVERLOADABLE void sub_group_barrier(cl_mem_fence_flags flags, memory_scope scope);

/* Each one with the usual order and scope, with an order, with both */
#define DEC_UPDATE(NAME, SPACE, TYPE, VALUE) \
  OVERLOADABLE VALUE atomic_##NAME(volatile SPACE TYPE *object, VALUE operand); \
  OVERLOADABLE VALUE atomic_##NAME##_explicit(volatile SPACE TYPE *object, VALUE operand, memory_order order); \
  OVERLOADABLE VALUE atomic_##NAME##_explicit(volatile SPACE TYPE *object, VALUE operand, memory_order order, \
                                              memory_scope scope);
#define DEC_COMPARE(NAME, SPACE, TYPE, VALUE, EXPECTED) \
  OVERLOADABLE bool atomic_##NAME(volatile SPACE TYPE *object, EXPECTED VALUE *expected, VALUE desired); \
  OVERLOADABLE bool atomic_##NAME##_explicit(volatile SPACE TYPE *object, EXPECTED VALUE *expected, VALUE desired, \
                                             memory_order success, memory_order failure); \
  OVERLOADABLE bool atomic_##NAME##_explicit(volatile SPACE TYPE *object, EXPECTED VALUE *expected, VALUE desired, \
                                             memory_order success, memory_order failure, memory_scope scope);
#define DEC_ALL(SPACE, TYPE, VALUE) \
  OVERLOADABLE void atomic_init(volatile SPACE TYPE *object, VALUE value); \
  OVERLOADABLE VALUE atomic_load(volatile SPACE TYPE *object); \
  OVERLOADABLE VALUE atomic_load_explicit(volatile SPACE TYPE *object, memory_order order); \
  OVERLOADABLE VALUE atomic_load_explicit(volatile SPACE TYPE *object, memory_order order, memory_scope scope); \
  OVERLOADABLE void atomic_store(volatile SPACE TYPE *object, VALUE desired); \
  OVERLOADABLE void atomic_store_explicit(volatile SPACE TYPE *object, VALUE desired, memory_order order); \
  OVERLOADABLE void atomic_store_explicit(volatile SPACE TYPE *object, VALUE desired, memory_order order, \
                                          memory_scope scope); \
  DEC_UPDATE(exchange, SPACE, TYPE, VALUE)
#define DEC_COMPARES(SPACE, EXPECTED) \
  DEC_COMPARE(compare_exchange_strong, SPACE, atomic_int, int, EXPECTED) \
  DEC_COMPARE(compare_exchange_strong, SPACE, atomic_uint, uint, EXPECTED) \
  DEC_COMPARE(compare_exchange_strong, SPACE, atomic_float, float, EXPECTED) \
  DEC_COMPARE(compare_exchange_weak, SPACE, atomic_int, int, EXPECTED) \
  DEC_COMPARE(compare_exchange_weak, SPACE, atomic_uint, uint, EXPECTED) \
  DEC_COMPARE(compare_exchange_weak, SPACE, atomic_float, float, EXPECTED)
#define DEC_INTEGER(SPACE, TYPE, VALUE) \
  DEC_ALL(SPACE, TYPE, VALUE) \
  DEC_UPDATE(fetch_add, SPACE, TYPE, VALUE) \
  DEC_UPDATE(fetch_sub, SPACE, TYPE, VALUE) \
  DEC_UPDATE(fetch_or, SPACE, TYPE, VALUE) \
  DEC_UPDATE(fetch_xor, SPACE, TYPE, VALUE) \
  DEC_UPDATE(fetch_and, SPACE, TYPE, VALUE) \
  DEC_UPDATE(fetch_min, SPACE, TYPE, VALUE) \
  DEC_UPDATE(fetch_max, SPACE, TYPE, VALUE)
#define DEC(SPACE) \
  DEC_INTEGER(SPACE, atomic_int, int) \
  DEC_INTEGER(SPACE, atomic_uint, uint) \
  DEC_ALL(SPACE, atomic_float, float) \
  OVERLOADABLE bool atomic_flag_test_and_set(volatile SPACE atomic_flag *object); \
  OVERLOADABLE bool atomic_flag_test_and_set_explicit(volatile SPACE atomic_flag *object, memory_order order); \
  OVERLOADABLE bool atomic_flag_test_and_set_explicit(volatile SPACE atomic_flag *object, memory_order order, \
                                                      memory_scope scope); \
  OVERLOADABLE void atomic_flag_clear(volatile SPACE atomic_flag *object); \
  OVERLOADABLE void atomic_flag_clear_explicit(volatile SPACE atomic_flag *object, memory_order order); \
  OVERLOADABLE void atomic_flag_clear_explicit(volatile SPACE atomic_flag *object, memory_order order, \
                                               memory_scope scope);
DEC(__global)
DEC_COMPARES(__global, __global)
DEC_COMPARES(__global, __local)
DEC_COMPARES(__global, __private)
DEC(__local)
DEC_COMPARES(__local, __global)
DEC_COMPARES(__local, __local)
DEC_COMPARES(__local, __private)
#ifdef __opencl_c_generic_address_space
DEC(__generic)
DEC_COMPARES(__generic, __generic)
#endif
#undef DEC
#undef DEC_INTEGER
#undef DEC_ALL
#undef DEC_COMPARES
#undef DEC_COMPARE
#undef DEC_UPDATE

#endif
#endif /* __OCL_ATOMIC_H__ */
