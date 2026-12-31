/*
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 */
#include "ocl_atomic.h"
#include "ocl_as.h"
#include "ocl_atom.h"
#include "ocl_sync.h"
#include "ocl_generic_space.h"

/* The atomic operations of the hardware have no order. A fence waits until the reads and writes before it are done */
void __gen_ocl_fence(uint flags);

static void release(memory_order order, memory_scope scope) {
  if (scope != memory_scope_work_item && order != memory_order_relaxed && order != memory_order_acquire)
    __gen_ocl_fence(0);
}

static void acquire(memory_order order, memory_scope scope) {
  if (scope != memory_scope_work_item && order != memory_order_relaxed && order != memory_order_release)
    __gen_ocl_fence(0);
}

OVERLOADABLE void atomic_work_item_fence(cl_mem_fence_flags flags, memory_order order, memory_scope scope) {
  if (order != memory_order_relaxed) __gen_ocl_fence(flags);
}
OVERLOADABLE void work_group_barrier(cl_mem_fence_flags flags) { barrier(flags); }
OVERLOADABLE void work_group_barrier(cl_mem_fence_flags flags, memory_scope scope) { barrier(flags); }
OVERLOADABLE void sub_group_barrier(cl_mem_fence_flags flags, memory_scope scope) { __gen_ocl_fence(flags); }

#define USUAL memory_order_seq_cst, memory_scope_device

/* The short forms */
#define UPDATE_SHORT(NAME, SPACE, TYPE, VALUE) \
  OVERLOADABLE VALUE atomic_##NAME##_explicit(volatile SPACE TYPE *object, VALUE operand, memory_order order) { \
    return atomic_##NAME##_explicit(object, operand, order, memory_scope_device); \
  } \
  OVERLOADABLE VALUE atomic_##NAME(volatile SPACE TYPE *object, VALUE operand) { \
    return atomic_##NAME##_explicit(object, operand, USUAL); \
  }
#define COMPARE_SHORT(NAME, SPACE, TYPE, VALUE, EXPECTED) \
  OVERLOADABLE bool atomic_##NAME##_explicit(volatile SPACE TYPE *object, EXPECTED VALUE *expected, VALUE desired, \
                                             memory_order success, memory_order failure) { \
    return atomic_##NAME##_explicit(object, expected, desired, success, failure, memory_scope_device); \
  } \
  OVERLOADABLE bool atomic_##NAME(volatile SPACE TYPE *object, EXPECTED VALUE *expected, VALUE desired) { \
    return atomic_##NAME##_explicit(object, expected, desired, memory_order_seq_cst, USUAL); \
  }

/* Global and local memory */
#define UPDATE(NAME, CALL, SPACE, TYPE, VALUE) \
  OVERLOADABLE VALUE atomic_##NAME##_explicit(volatile SPACE TYPE *object, VALUE operand, memory_order order, \
                                              memory_scope scope) { \
    release(order, scope); \
    VALUE old = CALL((volatile SPACE VALUE *)object, operand); \
    acquire(order, scope); \
    return old; \
  } \
  UPDATE_SHORT(NAME, SPACE, TYPE, VALUE)

#define COMPARE(NAME, SPACE, TYPE, VALUE, EXPECTED) \
  OVERLOADABLE bool atomic_##NAME##_explicit(volatile SPACE TYPE *object, EXPECTED VALUE *expected, VALUE desired, \
                                             memory_order success, memory_order failure, memory_scope scope) { \
    uint wanted = as_uint(*expected); \
    release(success, scope); \
    uint old = atomic_cmpxchg((volatile SPACE uint *)object, wanted, as_uint(desired)); \
    if (old == wanted) { \
      acquire(success, scope); \
      return true; \
    } \
    acquire(failure, scope); \
    *expected = as_##VALUE(old); \
    return false; \
  } \
  COMPARE_SHORT(NAME, SPACE, TYPE, VALUE, EXPECTED)

/* The same with pointers that can mean every memory. Only one work-item sees its private memory */
#define UPDATE_GENERIC(NAME, RESULT, TYPE, VALUE) \
  OVERLOADABLE VALUE atomic_##NAME##_explicit(volatile __generic TYPE *object, VALUE operand, memory_order order, \
                                              memory_scope scope) { \
    switch (__gen_ocl_space(object)) { \
      case SPACE_LOCAL: return atomic_##NAME##_explicit((volatile __local TYPE *)object, operand, order, scope); \
      case SPACE_PRIVATE: { \
        volatile __private VALUE *place = (volatile __private VALUE *)object; \
        VALUE old = *place; \
        *place = RESULT; \
        return old; \
      } \
      default: return atomic_##NAME##_explicit((volatile __global TYPE *)object, operand, order, scope); \
    } \
  } \
  UPDATE_SHORT(NAME, __generic, TYPE, VALUE)

#define COMPARE_GENERIC(NAME, TYPE, VALUE) \
  OVERLOADABLE bool atomic_##NAME##_explicit(volatile __generic TYPE *object, __generic VALUE *expected, \
                                             VALUE desired, memory_order success, memory_order failure, \
                                             memory_scope scope) { \
    __private VALUE wanted = *expected; \
    bool same; \
    switch (__gen_ocl_space(object)) { \
      case SPACE_LOCAL: \
        same = atomic_##NAME##_explicit((volatile __local TYPE *)object, &wanted, desired, success, failure, scope); \
        break; \
      case SPACE_PRIVATE: { \
        volatile __private VALUE *place = (volatile __private VALUE *)object; \
        VALUE old = *place; \
        same = as_uint(old) == as_uint(wanted); \
        if (same) *place = desired; \
        wanted = old; \
        break; \
      } \
      default: \
        same = atomic_##NAME##_explicit((volatile __global TYPE *)object, &wanted, desired, success, failure, scope); \
    } \
    if (!same) *expected = wanted; \
    return same; \
  } \
  COMPARE_SHORT(NAME, __generic, TYPE, VALUE, __generic)

#define ALL(SPACE, TYPE, VALUE) \
  OVERLOADABLE void atomic_init(volatile SPACE TYPE *object, VALUE value) { *(volatile SPACE VALUE *)object = value; } \
  OVERLOADABLE VALUE atomic_load_explicit(volatile SPACE TYPE *object, memory_order order, memory_scope scope) { \
    release(order, scope); \
    VALUE value = *(volatile SPACE VALUE *)object; \
    acquire(order, scope); \
    return value; \
  } \
  OVERLOADABLE VALUE atomic_load_explicit(volatile SPACE TYPE *object, memory_order order) { \
    return atomic_load_explicit(object, order, memory_scope_device); \
  } \
  OVERLOADABLE VALUE atomic_load(volatile SPACE TYPE *object) { return atomic_load_explicit(object, USUAL); } \
  OVERLOADABLE void atomic_store_explicit(volatile SPACE TYPE *object, VALUE desired, memory_order order, \
                                          memory_scope scope) { \
    release(order, scope); \
    *(volatile SPACE VALUE *)object = desired; \
    acquire(order, scope); \
  } \
  OVERLOADABLE void atomic_store_explicit(volatile SPACE TYPE *object, VALUE desired, memory_order order) { \
    atomic_store_explicit(object, desired, order, memory_scope_device); \
  } \
  OVERLOADABLE void atomic_store(volatile SPACE TYPE *object, VALUE desired) { \
    atomic_store_explicit(object, desired, USUAL); \
  }

#define FLAG(SPACE) \
  OVERLOADABLE bool atomic_flag_test_and_set_explicit(volatile SPACE atomic_flag *object, memory_order order, \
                                                      memory_scope scope) { \
    return atomic_exchange_explicit((volatile SPACE atomic_int *)object, 1, order, scope) != 0; \
  } \
  OVERLOADABLE bool atomic_flag_test_and_set_explicit(volatile SPACE atomic_flag *object, memory_order order) { \
    return atomic_flag_test_and_set_explicit(object, order, memory_scope_device); \
  } \
  OVERLOADABLE bool atomic_flag_test_and_set(volatile SPACE atomic_flag *object) { \
    return atomic_flag_test_and_set_explicit(object, USUAL); \
  } \
  OVERLOADABLE void atomic_flag_clear_explicit(volatile SPACE atomic_flag *object, memory_order order, \
                                               memory_scope scope) { \
    atomic_store_explicit((volatile SPACE atomic_int *)object, 0, order, scope); \
  } \
  OVERLOADABLE void atomic_flag_clear_explicit(volatile SPACE atomic_flag *object, memory_order order) { \
    atomic_flag_clear_explicit(object, order, memory_scope_device); \
  } \
  OVERLOADABLE void atomic_flag_clear(volatile SPACE atomic_flag *object) { atomic_flag_clear_explicit(object, USUAL); }

#define EXCHANGE(SPACE, TYPE, VALUE) \
  ALL(SPACE, TYPE, VALUE) \
  UPDATE(exchange, atomic_xchg, SPACE, TYPE, VALUE) \
  COMPARE(compare_exchange_strong, SPACE, TYPE, VALUE, __global) \
  COMPARE(compare_exchange_strong, SPACE, TYPE, VALUE, __local) \
  COMPARE(compare_exchange_strong, SPACE, TYPE, VALUE, __private) \
  COMPARE(compare_exchange_weak, SPACE, TYPE, VALUE, __global) \
  COMPARE(compare_exchange_weak, SPACE, TYPE, VALUE, __local) \
  COMPARE(compare_exchange_weak, SPACE, TYPE, VALUE, __private)
#define INTEGER(SPACE, TYPE, VALUE) \
  EXCHANGE(SPACE, TYPE, VALUE) \
  UPDATE(fetch_add, atomic_add, SPACE, TYPE, VALUE) \
  UPDATE(fetch_sub, atomic_sub, SPACE, TYPE, VALUE) \
  UPDATE(fetch_or, atomic_or, SPACE, TYPE, VALUE) \
  UPDATE(fetch_xor, atomic_xor, SPACE, TYPE, VALUE) \
  UPDATE(fetch_and, atomic_and, SPACE, TYPE, VALUE) \
  UPDATE(fetch_min, atomic_min, SPACE, TYPE, VALUE) \
  UPDATE(fetch_max, atomic_max, SPACE, TYPE, VALUE)
#define DEF(SPACE) \
  INTEGER(SPACE, atomic_int, int) \
  INTEGER(SPACE, atomic_uint, uint) \
  EXCHANGE(SPACE, atomic_float, float) \
  FLAG(SPACE)
DEF(__global)
DEF(__local)

#define EXCHANGE_GENERIC(TYPE, VALUE) \
  ALL(__generic, TYPE, VALUE) \
  UPDATE_GENERIC(exchange, operand, TYPE, VALUE) \
  COMPARE_GENERIC(compare_exchange_strong, TYPE, VALUE) \
  COMPARE_GENERIC(compare_exchange_weak, TYPE, VALUE)
#define INTEGER_GENERIC(TYPE, VALUE) \
  EXCHANGE_GENERIC(TYPE, VALUE) \
  UPDATE_GENERIC(fetch_add, old + operand, TYPE, VALUE) \
  UPDATE_GENERIC(fetch_sub, old - operand, TYPE, VALUE) \
  UPDATE_GENERIC(fetch_or, old | operand, TYPE, VALUE) \
  UPDATE_GENERIC(fetch_xor, old ^ operand, TYPE, VALUE) \
  UPDATE_GENERIC(fetch_and, old & operand, TYPE, VALUE) \
  UPDATE_GENERIC(fetch_min, old < operand ? old : operand, TYPE, VALUE) \
  UPDATE_GENERIC(fetch_max, old > operand ? old : operand, TYPE, VALUE)
INTEGER_GENERIC(atomic_int, int)
INTEGER_GENERIC(atomic_uint, uint)
EXCHANGE_GENERIC(atomic_float, float)
FLAG(__generic)
