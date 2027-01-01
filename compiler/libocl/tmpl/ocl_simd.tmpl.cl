/*
 * Copyright @ 2015 Intel Corporation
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

#include "ocl_simd.h"
#include "ocl_as.h"
#include "ocl_integer.h"
#include "ocl_math_double.h"
#include "ocl_workitem.h"

CONST uint __gen_ocl_get_num_sub_groups(void);
CONST uint __gen_ocl_get_sub_group_id(void);
CONST uint __gen_ocl_get_sub_group_local_id(void);

OVERLOADABLE uint get_num_sub_groups(void) { return __gen_ocl_get_num_sub_groups(); }
OVERLOADABLE uint get_sub_group_id(void) { return __gen_ocl_get_sub_group_id(); }
OVERLOADABLE uint get_sub_group_local_id(void) { return __gen_ocl_get_sub_group_local_id(); }

static uint enqueued_items(void) {
  return get_enqueued_local_size(0) * get_enqueued_local_size(1) * get_enqueued_local_size(2);
}

OVERLOADABLE uint get_enqueued_num_sub_groups(void) {
  return (enqueued_items() + get_simd_size() - 1) / get_simd_size();
}

OVERLOADABLE uint get_max_sub_group_size(void) {
  uint items = enqueued_items();
  uint simd = get_simd_size();
  return items > simd ? simd : items;
}

/* Only the last one may have less items */
OVERLOADABLE uint get_sub_group_size(void) {
  const uint size = get_simd_size(); /* a power of two */
  const uint last = ((get_local_size(0) * get_local_size(1) * get_local_size(2) - 1) & (size - 1)) + 1;
  return get_sub_group_id() + 1 != get_num_sub_groups() ? size : last;
}

int __gen_ocl_simd_any(int);
int __gen_ocl_simd_all(int);
OVERLOADABLE int sub_group_any(int predicate) { return __gen_ocl_simd_any(predicate); }
OVERLOADABLE int sub_group_all(int predicate) { return __gen_ocl_simd_all(predicate); }

/* The value of another work-item. The index is an address of a register, so it must stay in the range */
#define SHUFFLE_32(TYPE) \
  OVERLOADABLE TYPE sub_group_shuffle(TYPE x, uint index) { \
    return intel_sub_group_shuffle(x, index & (get_simd_size() - 1)); \
  }
SHUFFLE_32(int)
SHUFFLE_32(uint)
SHUFFLE_32(float)
#undef SHUFFLE_32

#define SHUFFLE_SMALL(TYPE) \
  OVERLOADABLE TYPE sub_group_shuffle(TYPE x, uint index) { return (TYPE)sub_group_shuffle((uint)x, index); }
SHUFFLE_SMALL(char)
SHUFFLE_SMALL(uchar)
SHUFFLE_SMALL(short)
SHUFFLE_SMALL(ushort)
#undef SHUFFLE_SMALL

#define SHUFFLE_64(TYPE) \
  OVERLOADABLE TYPE sub_group_shuffle(TYPE x, uint index) { \
    uint2 halves = as_uint2(x); \
    return as_##TYPE((uint2)(sub_group_shuffle(halves.x, index), sub_group_shuffle(halves.y, index))); \
  }
SHUFFLE_64(long)
SHUFFLE_64(ulong)
SHUFFLE_64(double)
#undef SHUFFLE_64
OVERLOADABLE half sub_group_shuffle(half x, uint index) { return as_half(sub_group_shuffle(as_ushort(x), index)); }

#define SHUFFLES(TYPE) \
  OVERLOADABLE TYPE sub_group_shuffle_xor(TYPE x, uint mask) { \
    return sub_group_shuffle(x, get_sub_group_local_id() ^ mask); \
  } \
  OVERLOADABLE TYPE sub_group_shuffle_up(TYPE x, uint delta) { \
    return sub_group_shuffle(x, get_sub_group_local_id() - delta); \
  } \
  OVERLOADABLE TYPE sub_group_shuffle_down(TYPE x, uint delta) { \
    return sub_group_shuffle(x, get_sub_group_local_id() + delta); \
  } \
  OVERLOADABLE TYPE sub_group_rotate(TYPE x, int delta) { \
    uint size = get_max_sub_group_size(); \
    return sub_group_shuffle(x, (get_sub_group_local_id() + (uint)delta % size) % size); \
  } \
  OVERLOADABLE TYPE sub_group_clustered_rotate(TYPE x, int delta, uint clustersize) { \
    uint id = get_sub_group_local_id(), mask = clustersize - 1; \
    return sub_group_shuffle(x, (id & ~mask) | ((id + delta) & mask)); \
  }
SHUFFLES(char)
SHUFFLES(uchar)
SHUFFLES(short)
SHUFFLES(ushort)
SHUFFLES(int)
SHUFFLES(uint)
SHUFFLES(long)
SHUFFLES(ulong)
SHUFFLES(float)
SHUFFLES(double)
SHUFFLES(half)
#undef SHUFFLES

/* The value of one work-item for all of them */
#define BROADCAST_32(TYPE) \
  OVERLOADABLE TYPE sub_group_broadcast(TYPE x, uint local_id) { return intel_sub_group_shuffle(x, local_id); }
BROADCAST_32(int)
BROADCAST_32(uint)
BROADCAST_32(float)
BROADCAST_32(short)
BROADCAST_32(ushort)
#undef BROADCAST_32
OVERLOADABLE char sub_group_broadcast(char x, uint local_id) { return (char)sub_group_broadcast((int)x, local_id); }
OVERLOADABLE uchar sub_group_broadcast(uchar x, uint local_id) { return (uchar)sub_group_broadcast((uint)x, local_id); }
#define BROADCAST_64(TYPE) \
  OVERLOADABLE TYPE sub_group_broadcast(TYPE x, uint local_id) { \
    uint2 halves = as_uint2(x); \
    return as_##TYPE((uint2)(sub_group_broadcast(halves.x, local_id), sub_group_broadcast(halves.y, local_id))); \
  }
BROADCAST_64(long)
BROADCAST_64(ulong)
BROADCAST_64(double)
#undef BROADCAST_64
OVERLOADABLE half sub_group_broadcast(half x, uint local_id) {
  return as_half(sub_group_broadcast(as_ushort(x), local_id));
}

#define BROADCAST_VECTORS(TYPE) \
  OVERLOADABLE TYPE##2 sub_group_broadcast(TYPE##2 x, uint local_id) { \
    return (TYPE##2)(sub_group_broadcast(x.x, local_id), sub_group_broadcast(x.y, local_id)); \
  } \
  OVERLOADABLE TYPE##3 sub_group_broadcast(TYPE##3 x, uint local_id) { \
    return (TYPE##3)(sub_group_broadcast(x.xy, local_id), sub_group_broadcast(x.z, local_id)); \
  } \
  OVERLOADABLE TYPE##4 sub_group_broadcast(TYPE##4 x, uint local_id) { \
    return (TYPE##4)(sub_group_broadcast(x.lo, local_id), sub_group_broadcast(x.hi, local_id)); \
  } \
  OVERLOADABLE TYPE##8 sub_group_broadcast(TYPE##8 x, uint local_id) { \
    return (TYPE##8)(sub_group_broadcast(x.lo, local_id), sub_group_broadcast(x.hi, local_id)); \
  } \
  OVERLOADABLE TYPE##16 sub_group_broadcast(TYPE##16 x, uint local_id) { \
    return (TYPE##16)(sub_group_broadcast(x.lo, local_id), sub_group_broadcast(x.hi, local_id)); \
  }
BROADCAST_VECTORS(char)
BROADCAST_VECTORS(uchar)
BROADCAST_VECTORS(short)
BROADCAST_VECTORS(ushort)
BROADCAST_VECTORS(int)
BROADCAST_VECTORS(uint)
BROADCAST_VECTORS(long)
BROADCAST_VECTORS(ulong)
BROADCAST_VECTORS(float)
BROADCAST_VECTORS(double)
BROADCAST_VECTORS(half)
#undef BROADCAST_VECTORS

/* The hardware can add and compare across the work-items with 16 and 32 bits */
#define NATIVE_OP(RANGE, OP, TYPE, SIGN) \
  OVERLOADABLE TYPE __gen_ocl_sub_group_##RANGE##_##OP(bool sign, TYPE x); \
  OVERLOADABLE TYPE sub_group_##RANGE##_##OP(TYPE x) { return __gen_ocl_sub_group_##RANGE##_##OP(SIGN, x); }
#define NATIVE_RANGES(OP, TYPE, SIGN) \
  NATIVE_OP(reduce, OP, TYPE, SIGN) \
  NATIVE_OP(scan_inclusive, OP, TYPE, SIGN) \
  NATIVE_OP(scan_exclusive, OP, TYPE, SIGN)
#define NATIVE(TYPE, SIGN) \
  NATIVE_RANGES(add, TYPE, SIGN) \
  NATIVE_RANGES(min, TYPE, SIGN) \
  NATIVE_RANGES(max, TYPE, SIGN)
NATIVE(short, true)
NATIVE(ushort, false)
NATIVE(int, true)
NATIVE(uint, false)
NATIVE(float, true)
#undef NATIVE
#undef NATIVE_RANGES
#undef NATIVE_OP

/* Small numbers go through 32 bits. The first item of an exclusive scan gets the smallest or largest int then */
#define SMALL(TYPE, WIDE, LOWEST, HIGHEST) \
  OVERLOADABLE TYPE sub_group_reduce_add(TYPE x) { return (TYPE)sub_group_reduce_add((WIDE)x); } \
  OVERLOADABLE TYPE sub_group_scan_inclusive_add(TYPE x) { return (TYPE)sub_group_scan_inclusive_add((WIDE)x); } \
  OVERLOADABLE TYPE sub_group_scan_exclusive_add(TYPE x) { return (TYPE)sub_group_scan_exclusive_add((WIDE)x); } \
  OVERLOADABLE TYPE sub_group_reduce_min(TYPE x) { return (TYPE)sub_group_reduce_min((WIDE)x); } \
  OVERLOADABLE TYPE sub_group_scan_inclusive_min(TYPE x) { return (TYPE)sub_group_scan_inclusive_min((WIDE)x); } \
  OVERLOADABLE TYPE sub_group_scan_exclusive_min(TYPE x) { \
    return (TYPE)min(sub_group_scan_exclusive_min((WIDE)x), (WIDE)HIGHEST); \
  } \
  OVERLOADABLE TYPE sub_group_reduce_max(TYPE x) { return (TYPE)sub_group_reduce_max((WIDE)x); } \
  OVERLOADABLE TYPE sub_group_scan_inclusive_max(TYPE x) { return (TYPE)sub_group_scan_inclusive_max((WIDE)x); } \
  OVERLOADABLE TYPE sub_group_scan_exclusive_max(TYPE x) { \
    return (TYPE)max(sub_group_scan_exclusive_max((WIDE)x), (WIDE)LOWEST); \
  }
SMALL(char, int, CHAR_MIN, CHAR_MAX)
SMALL(uchar, uint, 0, UCHAR_MAX)
#undef SMALL

#define OP_HALF(RANGE, OP) \
  OVERLOADABLE half sub_group_##RANGE##_##OP(half x) { return (half)sub_group_##RANGE##_##OP((float)x); }
#define OPS_HALF(OP) OP_HALF(reduce, OP) OP_HALF(scan_inclusive, OP) OP_HALF(scan_exclusive, OP)
OPS_HALF(add)
OPS_HALF(min)
OPS_HALF(max)
#undef OPS_HALF
#undef OP_HALF

/* A sum of 64 bits is the sum of the sums of three parts, which have 16, 16 and 32 bits */
#define SUM_64(TYPE, RANGE) \
  OVERLOADABLE TYPE sub_group_##RANGE##_add(TYPE x) { \
    uint2 halves = as_uint2(x); \
    ulong low = sub_group_##RANGE##_add(halves.x & 0xffff), middle = sub_group_##RANGE##_add(halves.x >> 16); \
    return low + (middle << 16) + ((ulong)sub_group_##RANGE##_add(halves.y) << 32); \
  }
SUM_64(long, reduce)
SUM_64(long, scan_inclusive)
SUM_64(long, scan_exclusive)
SUM_64(ulong, reduce)
SUM_64(ulong, scan_inclusive)
SUM_64(ulong, scan_exclusive)
#undef SUM_64

/* The upper halves decide, and the lower halves only between equal upper ones */
#define REDUCE_64(TYPE, HALF, NAME, LAST) \
  OVERLOADABLE TYPE sub_group_reduce_##NAME(TYPE x) { \
    uint2 halves = as_uint2(x); \
    HALF high = sub_group_reduce_##NAME((HALF)halves.y); \
    uint low = sub_group_reduce_##NAME((HALF)halves.y == high ? halves.x : LAST); \
    return as_##TYPE((uint2)(low, (uint)high)); \
  }
REDUCE_64(long, int, min, UINT_MAX)
REDUCE_64(long, int, max, 0u)
REDUCE_64(ulong, uint, min, UINT_MAX)
REDUCE_64(ulong, uint, max, 0u)
#undef REDUCE_64

/* Each step doubles the number of items that a result contains */
#define SCAN_64(TYPE, NAME, OP, FIRST) \
  OVERLOADABLE TYPE sub_group_scan_inclusive_##NAME(TYPE x) { \
    uint id = get_sub_group_local_id(); \
    for (uint distance = 1; distance < 16; distance *= 2) { \
      TYPE before = sub_group_shuffle(x, id - distance); \
      x = id >= distance ? OP(before, x) : x; \
    } \
    return x; \
  } \
  OVERLOADABLE TYPE sub_group_scan_exclusive_##NAME(TYPE x) { \
    TYPE before = sub_group_shuffle_up(sub_group_scan_inclusive_##NAME(x), 1); \
    return get_sub_group_local_id() ? before : FIRST; \
  }
#define SUM(a, b) ((a) + (b))
SCAN_64(long, min, min, LONG_MAX)
SCAN_64(long, max, max, LONG_MIN)
SCAN_64(ulong, min, min, ULONG_MAX)
SCAN_64(ulong, max, max, 0)
SCAN_64(double, add, SUM, 0)
#undef SUM
#undef SCAN_64
OVERLOADABLE double sub_group_reduce_add(double x) {
  return sub_group_broadcast(sub_group_scan_inclusive_add(x), get_sub_group_size() - 1);
}

/* Integers in the same order as the numbers, and back. NaN counts as FIRST, the result for no items */
static long __gen_order(long bits) { return bits ^ (bits >> 63 & LONG_MAX); }
#define ORDER_64(RANGE, NAME, FIRST) \
  OVERLOADABLE double sub_group_##RANGE##_##NAME(double x) { \
    long bits = as_long(x), first = __gen_order(FIRST); \
    bits = (bits & LONG_MAX) > 0x7ff0000000000000L ? first : __gen_order(bits); \
    return as_double(__gen_order(NAME(sub_group_##RANGE##_##NAME(bits), first))); \
  }
#define ORDERS_64(NAME, FIRST) \
  ORDER_64(reduce, NAME, FIRST) \
  ORDER_64(scan_inclusive, NAME, FIRST) \
  ORDER_64(scan_exclusive, NAME, FIRST)
ORDERS_64(min, 0x7ff0000000000000L)
ORDERS_64(max, (long)0xfff0000000000000UL)
#undef ORDERS_64
#undef ORDER_64

#define INTEL_RANGES(OP, TYPE) \
  OVERLOADABLE TYPE intel_sub_group_reduce_##OP(TYPE x) { return sub_group_reduce_##OP(x); } \
  OVERLOADABLE TYPE intel_sub_group_scan_inclusive_##OP(TYPE x) { return sub_group_scan_inclusive_##OP(x); } \
  OVERLOADABLE TYPE intel_sub_group_scan_exclusive_##OP(TYPE x) { return sub_group_scan_exclusive_##OP(x); }
#define INTEL(TYPE) \
  OVERLOADABLE TYPE intel_sub_group_broadcast(TYPE x, uint local_id) { return sub_group_broadcast(x, local_id); } \
  INTEL_RANGES(add, TYPE) \
  INTEL_RANGES(min, TYPE) \
  INTEL_RANGES(max, TYPE)
INTEL(short)
INTEL(ushort)
#undef INTEL
#undef INTEL_RANGES

/* The compiler translates these calls. They read memory, so they must not have the attribute "const" */
#define BLOCK_MEM(TYPE, SUFFIX, N) \
  PURE TYPE##N __gen_ocl_sub_group_block_read_##SUFFIX##_mem##N(const global TYPE *p); \
  OVERLOADABLE void __gen_ocl_sub_group_block_write_mem(global TYPE *p, TYPE##N data); \
  OVERLOADABLE TYPE##N intel_sub_group_block_read_##SUFFIX##N(const global TYPE *p) { \
    return __gen_ocl_sub_group_block_read_##SUFFIX##_mem##N(p); \
  } \
  OVERLOADABLE void intel_sub_group_block_write_##SUFFIX##N(global TYPE *p, TYPE##N data) { \
    __gen_ocl_sub_group_block_write_mem(p, data); \
  }

/* A block without a width and a height has one row and a column for each work-item */
#define BLOCK_IMAGE_WRITE(ACCESS, TYPE, SUFFIX, N) \
  OVERLOADABLE void __gen_ocl_sub_group_block_write_image(ACCESS image2d_t image, int x, int y, int width, int height, \
                                                          TYPE##N data); \
  OVERLOADABLE void intel_sub_group_media_block_write_##SUFFIX##N(int2 offset, int width, int height, TYPE##N data, \
                                                                  ACCESS image2d_t image) { \
    __gen_ocl_sub_group_block_write_image(image, offset.x, offset.y, width, height, data); \
  }
#define BLOCK_IMAGE(TYPE, SUFFIX, N) \
  PURE TYPE##N __gen_ocl_sub_group_block_read_##SUFFIX##_image##N(image2d_t image, int x, int y, int width, int height); \
  OVERLOADABLE TYPE##N intel_sub_group_media_block_read_##SUFFIX##N(int2 offset, int width, int height, \
                                                                    image2d_t image) { \
    return __gen_ocl_sub_group_block_read_##SUFFIX##_image##N(image, offset.x, offset.y, width, height); \
  } \
  BLOCK_IMAGE_WRITE(read_only, TYPE, SUFFIX, N) \
  BLOCK_IMAGE_WRITE(write_only, TYPE, SUFFIX, N)

#define BLOCK_IMAGE_ROW(TYPE, SUFFIX, N) \
  OVERLOADABLE TYPE##N intel_sub_group_block_read_##SUFFIX##N(image2d_t image, int2 coord) { \
    return __gen_ocl_sub_group_block_read_##SUFFIX##_image##N(image, coord.x, coord.y, 0, 0); \
  } \
  OVERLOADABLE void intel_sub_group_block_write_##SUFFIX##N(read_only image2d_t image, int2 coord, TYPE##N data) { \
    __gen_ocl_sub_group_block_write_image(image, coord.x, coord.y, 0, 0, data); \
  } \
  OVERLOADABLE void intel_sub_group_block_write_##SUFFIX##N(write_only image2d_t image, int2 coord, TYPE##N data) { \
    __gen_ocl_sub_group_block_write_image(image, coord.x, coord.y, 0, 0, data); \
  }

/* The first names had no type */
#define BLOCK_UINT(N) \
  OVERLOADABLE uint##N intel_sub_group_block_read##N(const global uint *p) { \
    return intel_sub_group_block_read_ui##N(p); \
  } \
  OVERLOADABLE void intel_sub_group_block_write##N(global uint *p, uint##N data) { \
    intel_sub_group_block_write_ui##N(p, data); \
  } \
  OVERLOADABLE uint##N intel_sub_group_block_read##N(image2d_t image, int2 coord) { \
    return intel_sub_group_block_read_ui##N(image, coord); \
  } \
  OVERLOADABLE void intel_sub_group_block_write##N(read_only image2d_t image, int2 coord, uint##N data) { \
    intel_sub_group_block_write_ui##N(image, coord, data); \
  } \
  OVERLOADABLE void intel_sub_group_block_write##N(write_only image2d_t image, int2 coord, uint##N data) { \
    intel_sub_group_block_write_ui##N(image, coord, data); \
  }

#define BLOCK_SIZES(BLOCK, ...) \
  BLOCK(__VA_ARGS__, ) \
  BLOCK(__VA_ARGS__, 2) \
  BLOCK(__VA_ARGS__, 4) \
  BLOCK(__VA_ARGS__, 8)

BLOCK_SIZES(BLOCK_MEM, uint, ui)
BLOCK_SIZES(BLOCK_MEM, ushort, us)
BLOCK_SIZES(BLOCK_IMAGE, uint, ui)
BLOCK_SIZES(BLOCK_IMAGE, ushort, us)
BLOCK_IMAGE(ushort, us, 16)
BLOCK_SIZES(BLOCK_IMAGE, uchar, uc)
BLOCK_IMAGE(uchar, uc, 16)
BLOCK_SIZES(BLOCK_IMAGE_ROW, uint, ui)
BLOCK_SIZES(BLOCK_IMAGE_ROW, ushort, us)
BLOCK_UINT()
BLOCK_UINT(2)
BLOCK_UINT(4)
BLOCK_UINT(8)
#undef BLOCK_MEM
#undef BLOCK_IMAGE_WRITE
#undef BLOCK_IMAGE
#undef BLOCK_IMAGE_ROW
#undef BLOCK_UINT
#undef BLOCK_SIZES

#define SHUFFLE_DOWN(TYPE) \
OVERLOADABLE TYPE intel_sub_group_shuffle_down(TYPE x, TYPE y, uint c) { \
  TYPE res0, res1; \
  res0 = intel_sub_group_shuffle(x, (get_sub_group_local_id() + c)%get_max_sub_group_size()); \
  res1 = intel_sub_group_shuffle(y, (get_sub_group_local_id() + c)%get_max_sub_group_size()); \
  bool inRange = c + get_sub_group_local_id() < get_max_sub_group_size(); \
  return inRange ? res0 : res1; \
}
SHUFFLE_DOWN(float)
SHUFFLE_DOWN(int)
SHUFFLE_DOWN(uint)
SHUFFLE_DOWN(short)
SHUFFLE_DOWN(ushort)
#undef SHUFFLE_DOWN

#define SHUFFLE_UP(TYPE) \
OVERLOADABLE TYPE intel_sub_group_shuffle_up(TYPE x, TYPE y, uint c) { \
  TYPE res0, res1; \
  res0 = intel_sub_group_shuffle(x, (get_max_sub_group_size() + get_sub_group_local_id() - c)%get_max_sub_group_size()); \
  res1 = intel_sub_group_shuffle(y, (get_max_sub_group_size() + get_sub_group_local_id() - c)%get_max_sub_group_size()); \
  bool inRange = ((int)c - (int)get_sub_group_local_id() > 0) && (((int)c - (int)get_sub_group_local_id() < (int) get_max_sub_group_size())); \
  return inRange ? res0 : res1; \
}
SHUFFLE_UP(float)
SHUFFLE_UP(int)
SHUFFLE_UP(uint)
SHUFFLE_UP(short)
SHUFFLE_UP(ushort)
#undef SHUFFLE_UP
#define SHUFFLE_XOR(TYPE) \
OVERLOADABLE TYPE intel_sub_group_shuffle_xor(TYPE x, uint c) { \
  return intel_sub_group_shuffle(x, (get_sub_group_local_id() ^ c) % get_max_sub_group_size()); \
}
SHUFFLE_XOR(float)
SHUFFLE_XOR(int)
SHUFFLE_XOR(uint)
SHUFFLE_XOR(short)
SHUFFLE_XOR(ushort)
#undef SHUFFLE_XOR
