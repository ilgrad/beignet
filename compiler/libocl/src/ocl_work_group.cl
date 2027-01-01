/*
 * Copyright © 2012 - 2014 Intel Corporation
 *
 * This library is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * This library is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with this library. If not, see <http://www.gnu.org/licenses/>.
 *
 */
#include "ocl_work_group.h"
#include "ocl_as.h"
#include "ocl_float.h"
#include "ocl_integer.h"
#include "ocl_math.h"
#include "ocl_math_double.h"
#include "ocl_simd.h"
#include "ocl_sync.h"
#include "ocl_workitem.h"

/* Twice 64 long numbers, one for every thread that can run a part of the group. The functions take one half after the
 * other: when a thread writes to a half again, it has passed the barrier of the function between, and before this
 * barrier all threads have read what they need. So one barrier is enough */
CONST local char *__gen_ocl_work_group_memory(void);
/* A variable of the kernel that starts with 0 */
private uint *__gen_ocl_work_group_half(void);

inline __attribute__((always_inline)) local void *next_memory(void) {
  private uint *offset = __gen_ocl_work_group_half();
  *offset ^= 64 * sizeof(long);
  return __gen_ocl_work_group_memory() + *offset;
}

#define BROADCAST(TYPE) \
  INLINE_OVERLOADABLE TYPE broadcast(TYPE x, bool is_source) { \
    local TYPE *place = next_memory(); \
    if (is_source) *place = x; \
    barrier(CLK_LOCAL_MEM_FENCE); \
    return *place; \
  } \
  OVERLOADABLE TYPE work_group_broadcast(TYPE x, size_t i) { return broadcast(x, get_local_id(0) == i); } \
  OVERLOADABLE TYPE work_group_broadcast(TYPE x, size_t i, size_t j) { \
    return broadcast(x, get_local_id(0) == i && get_local_id(1) == j); \
  } \
  OVERLOADABLE TYPE work_group_broadcast(TYPE x, size_t i, size_t j, size_t k) { \
    return broadcast(x, get_local_id(0) == i && get_local_id(1) == j && get_local_id(2) == k); \
  }
BROADCAST(int)
BROADCAST(uint)
BROADCAST(long)
BROADCAST(ulong)
BROADCAST(float)
BROADCAST(double)
BROADCAST(half)
#undef BROADCAST

/* combine_ puts the results of the first count threads together. Every lane reads another one */
#define GROUP_OP(TYPE, NAME, OP, FIRST) \
  INLINE_OVERLOADABLE TYPE combine_##NAME(TYPE x, uint count) { \
    local TYPE *parts = next_memory(); \
    const uint lane = get_sub_group_local_id(), lanes = get_sub_group_size(); \
    if (lane == 0) parts[get_sub_group_id()] = x; \
    barrier(CLK_LOCAL_MEM_FENCE); \
    const TYPE part = parts[lane]; \
    x = sub_group_reduce_##NAME(lane < count ? part : (TYPE)(FIRST)); \
    for (uint i = lanes; i < count; i += lanes) \
      x = OP(x, sub_group_reduce_##NAME(i + lane < count ? parts[i + lane] : (TYPE)(FIRST))); \
    return x; \
  } \
  OVERLOADABLE TYPE work_group_reduce_##NAME(TYPE x) { \
    return combine_##NAME(sub_group_reduce_##NAME(x), get_num_sub_groups()); \
  } \
  OVERLOADABLE TYPE work_group_scan_inclusive_##NAME(TYPE x) { \
    const TYPE before = combine_##NAME(sub_group_reduce_##NAME(x), get_sub_group_id()); \
    return OP(before, sub_group_scan_inclusive_##NAME(x)); \
  } \
  OVERLOADABLE TYPE work_group_scan_exclusive_##NAME(TYPE x) { \
    const TYPE before = combine_##NAME(sub_group_reduce_##NAME(x), get_sub_group_id()); \
    return OP(before, sub_group_scan_exclusive_##NAME(x)); \
  }
#define SUM(a, b) ((a) + (b))
GROUP_OP(int, add, SUM, 0)
GROUP_OP(int, min, min, INT_MAX)
GROUP_OP(int, max, max, INT_MIN)
GROUP_OP(uint, add, SUM, 0)
GROUP_OP(uint, min, min, UINT_MAX)
GROUP_OP(uint, max, max, 0)
GROUP_OP(long, add, SUM, 0)
GROUP_OP(long, min, min, LONG_MAX)
GROUP_OP(long, max, max, LONG_MIN)
GROUP_OP(ulong, add, SUM, 0)
GROUP_OP(ulong, min, min, ULONG_MAX)
GROUP_OP(ulong, max, max, 0)
GROUP_OP(float, add, SUM, 0)
GROUP_OP(float, min, fmin, INFINITY)
GROUP_OP(float, max, fmax, -INFINITY)
GROUP_OP(double, add, SUM, 0)
GROUP_OP(double, min, fmin, as_double(0x7ff0000000000000UL))
GROUP_OP(double, max, fmax, as_double(0xfff0000000000000UL))
#undef SUM
#undef GROUP_OP

#define DEF(NAME) \
  OVERLOADABLE half NAME(half x) { return (half)NAME((float)x); }
#define OP_HALF(OP) DEF(work_group_reduce_##OP) DEF(work_group_scan_inclusive_##OP) DEF(work_group_scan_exclusive_##OP)
OP_HALF(add)
OP_HALF(min)
OP_HALF(max)
#undef OP_HALF
#undef DEF

int work_group_all(int predicate) { return combine_min(sub_group_all(predicate), get_num_sub_groups()); }
int work_group_any(int predicate) { return combine_max(sub_group_any(predicate), get_num_sub_groups()); }
