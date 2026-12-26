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
  if (get_sub_group_id() + 1 != get_num_sub_groups()) return get_simd_size();
  return (get_local_size(0) * get_local_size(1) * get_local_size(2) - 1) % get_simd_size() + 1;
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
#undef SHUFFLES

/* The value of one work-item for all of them */
#define BROADCAST_32(TYPE) \
  OVERLOADABLE TYPE __gen_ocl_sub_group_broadcast(TYPE a, uint local_id); \
  OVERLOADABLE TYPE sub_group_broadcast(TYPE x, uint local_id) { return __gen_ocl_sub_group_broadcast(x, local_id); }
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

/* 64 bits: each step doubles the number of items that a result contains */
#define SCAN_64(TYPE, NAME, OP, FIRST) \
  OVERLOADABLE TYPE sub_group_scan_inclusive_##NAME(TYPE x) { \
    uint id = get_sub_group_local_id(); \
    for (uint distance = 1; distance < 16; distance *= 2) { \
      TYPE before = sub_group_shuffle(x, id - distance); \
      x = id >= distance ? OP(before, x) : x; \
    } \
    return x; \
  } \
  OVERLOADABLE TYPE sub_group_reduce_##NAME(TYPE x) { \
    return sub_group_broadcast(sub_group_scan_inclusive_##NAME(x), get_sub_group_size() - 1); \
  } \
  OVERLOADABLE TYPE sub_group_scan_exclusive_##NAME(TYPE x) { \
    TYPE before = sub_group_shuffle_up(sub_group_scan_inclusive_##NAME(x), 1); \
    return get_sub_group_local_id() ? before : FIRST; \
  }
#define SUM(a, b) ((a) + (b))
SCAN_64(long, add, SUM, 0)
SCAN_64(long, min, min, LONG_MAX)
SCAN_64(long, max, max, LONG_MIN)
SCAN_64(ulong, add, SUM, 0)
SCAN_64(ulong, min, min, ULONG_MAX)
SCAN_64(ulong, max, max, 0)
SCAN_64(double, add, SUM, 0)
SCAN_64(double, min, fmin, as_double(0x7ff0000000000000UL))
SCAN_64(double, max, fmax, as_double(0xfff0000000000000UL))
#undef SUM
#undef SCAN_64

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

CONST uint __gen_ocl_sub_group_block_read_ui_mem(const global uint* p);
CONST uint2 __gen_ocl_sub_group_block_read_ui_mem2(const global uint* p);
CONST uint4 __gen_ocl_sub_group_block_read_ui_mem4(const global uint* p);
CONST uint8 __gen_ocl_sub_group_block_read_ui_mem8(const global uint* p);
OVERLOADABLE uint intel_sub_group_block_read(const global uint* p)
{
  return __gen_ocl_sub_group_block_read_ui_mem(p);
}
OVERLOADABLE uint2 intel_sub_group_block_read2(const global uint* p)
{
  return __gen_ocl_sub_group_block_read_ui_mem2(p);
}
OVERLOADABLE uint4 intel_sub_group_block_read4(const global uint* p)
{
  return __gen_ocl_sub_group_block_read_ui_mem4(p);
}
OVERLOADABLE uint8 intel_sub_group_block_read8(const global uint* p)
{
  return __gen_ocl_sub_group_block_read_ui_mem8(p);
}
OVERLOADABLE uint intel_sub_group_block_read_ui(const global uint* p)
{
  return __gen_ocl_sub_group_block_read_ui_mem(p);
}
OVERLOADABLE uint2 intel_sub_group_block_read_ui2(const global uint* p)
{
  return __gen_ocl_sub_group_block_read_ui_mem2(p);
}
OVERLOADABLE uint4 intel_sub_group_block_read_ui4(const global uint* p)
{
  return __gen_ocl_sub_group_block_read_ui_mem4(p);
}
OVERLOADABLE uint8 intel_sub_group_block_read_ui8(const global uint* p)
{
  return __gen_ocl_sub_group_block_read_ui_mem8(p);
}

void __gen_ocl_sub_group_block_write_ui_mem(global uint* p, uint data);
void __gen_ocl_sub_group_block_write_ui_mem2(global uint* p, uint2 data);
void __gen_ocl_sub_group_block_write_ui_mem4(global uint* p, uint4 data);
void __gen_ocl_sub_group_block_write_ui_mem8(global uint* p, uint8 data);
OVERLOADABLE void intel_sub_group_block_write(global uint* p, uint data)
{
  __gen_ocl_sub_group_block_write_ui_mem(p, data);
}
OVERLOADABLE void intel_sub_group_block_write2(global uint* p, uint2 data)
{
  __gen_ocl_sub_group_block_write_ui_mem2(p, data);
}
OVERLOADABLE void intel_sub_group_block_write4(global uint* p,uint4 data)
{
  __gen_ocl_sub_group_block_write_ui_mem4(p, data);
}
OVERLOADABLE void intel_sub_group_block_write8(global uint* p,uint8 data)
{
  __gen_ocl_sub_group_block_write_ui_mem8(p, data);
}
OVERLOADABLE void intel_sub_group_block_write_ui(global uint* p, uint data)
{
  __gen_ocl_sub_group_block_write_ui_mem(p, data);
}
OVERLOADABLE void intel_sub_group_block_write_ui2(global uint* p, uint2 data)
{
  __gen_ocl_sub_group_block_write_ui_mem2(p, data);
}
OVERLOADABLE void intel_sub_group_block_write_ui4(global uint* p,uint4 data)
{
  __gen_ocl_sub_group_block_write_ui_mem4(p, data);
}
OVERLOADABLE void intel_sub_group_block_write_ui8(global uint* p,uint8 data)
{
  __gen_ocl_sub_group_block_write_ui_mem8(p, data);
}

CONST uint __gen_ocl_sub_group_block_read_ui_image(image2d_t p, int x, int y, int w, int h);
CONST uint2 __gen_ocl_sub_group_block_read_ui_image2(image2d_t p, int x, int y, int w, int h);
CONST uint4 __gen_ocl_sub_group_block_read_ui_image4(image2d_t p, int x, int y, int w, int h);
CONST uint8 __gen_ocl_sub_group_block_read_ui_image8(image2d_t p, int x, int y, int w, int h);
OVERLOADABLE uint intel_sub_group_block_read(image2d_t p, int2 cord)
{
  return __gen_ocl_sub_group_block_read_ui_image(p, cord.x, cord.y, 0, 0);
}
OVERLOADABLE uint2 intel_sub_group_block_read2(image2d_t p, int2 cord)
{
  return __gen_ocl_sub_group_block_read_ui_image2(p, cord.x, cord.y, 0, 0);
}
OVERLOADABLE uint4 intel_sub_group_block_read4(image2d_t p, int2 cord)
{
  return __gen_ocl_sub_group_block_read_ui_image4(p, cord.x, cord.y, 0, 0);
}
OVERLOADABLE uint8 intel_sub_group_block_read8(image2d_t p, int2 cord)
{
  return __gen_ocl_sub_group_block_read_ui_image8(p, cord.x, cord.y, 0, 0);
}
OVERLOADABLE uint intel_sub_group_block_read_ui(image2d_t p, int2 cord)
{
  return __gen_ocl_sub_group_block_read_ui_image(p, cord.x, cord.y, 0, 0);
}
OVERLOADABLE uint2 intel_sub_group_block_read_ui2(image2d_t p, int2 cord)
{
  return __gen_ocl_sub_group_block_read_ui_image2(p, cord.x, cord.y, 0, 0);
}
OVERLOADABLE uint4 intel_sub_group_block_read_ui4(image2d_t p, int2 cord)
{
  return __gen_ocl_sub_group_block_read_ui_image4(p, cord.x, cord.y, 0, 0);
}
OVERLOADABLE uint8 intel_sub_group_block_read_ui8(image2d_t p, int2 cord)
{
  return __gen_ocl_sub_group_block_read_ui_image8(p, cord.x, cord.y, 0, 0);
}

OVERLOADABLE uint intel_sub_group_media_block_read_ui(int2 src_byte_offset, int width, int height, read_only image2d_t image)
{
  return __gen_ocl_sub_group_block_read_ui_image(image, src_byte_offset.x, src_byte_offset.y, width, height);
}

OVERLOADABLE uint2 intel_sub_group_media_block_read_ui2(int2 src_byte_offset, int width, int height, read_only image2d_t image)
{
  return __gen_ocl_sub_group_block_read_ui_image2(image, src_byte_offset.x, src_byte_offset.y, width, height);
}

OVERLOADABLE uint4 intel_sub_group_media_block_read_ui4(int2 src_byte_offset, int width, int height, read_only image2d_t image)
{
  return __gen_ocl_sub_group_block_read_ui_image4(image, src_byte_offset.x, src_byte_offset.y, width, height);
}

OVERLOADABLE uint8 intel_sub_group_media_block_read_ui8(int2 src_byte_offset, int width, int height, read_only image2d_t image)
{
  return __gen_ocl_sub_group_block_read_ui_image8(image, src_byte_offset.x, src_byte_offset.y, width, height);
}

void __gen_ocl_sub_group_block_write_ui_image(image2d_t p, int x, int y, int w, int h, uint data);
void __gen_ocl_sub_group_block_write_ui_image2(image2d_t p, int x, int y, int w, int h, uint2 data);
void __gen_ocl_sub_group_block_write_ui_image4(image2d_t p, int x, int y, int w, int h, uint4 data);
void __gen_ocl_sub_group_block_write_ui_image8(image2d_t p, int x, int y, int w, int h, uint8 data);
OVERLOADABLE void intel_sub_group_block_write(image2d_t p, int2 cord, uint data)
{
  __gen_ocl_sub_group_block_write_ui_image(p, cord.x, cord.y, 0, 0, data);
}
OVERLOADABLE void intel_sub_group_block_write2(image2d_t p, int2 cord, uint2 data)
{
  __gen_ocl_sub_group_block_write_ui_image2(p, cord.x, cord.y, 0, 0, data);
}
OVERLOADABLE void intel_sub_group_block_write4(image2d_t p, int2 cord, uint4 data)
{
  __gen_ocl_sub_group_block_write_ui_image4(p, cord.x, cord.y, 0, 0, data);
}
OVERLOADABLE void intel_sub_group_block_write8(image2d_t p, int2 cord, uint8 data)
{
  __gen_ocl_sub_group_block_write_ui_image8(p, cord.x, cord.y, 0, 0, data);
}
OVERLOADABLE void intel_sub_group_block_write_ui(image2d_t p, int2 cord, uint data)
{
  __gen_ocl_sub_group_block_write_ui_image(p, cord.x, cord.y, 0, 0, data);
}
OVERLOADABLE void intel_sub_group_block_write_ui2(image2d_t p, int2 cord, uint2 data)
{
  __gen_ocl_sub_group_block_write_ui_image2(p, cord.x, cord.y, 0, 0, data);
}
OVERLOADABLE void intel_sub_group_block_write_ui4(image2d_t p, int2 cord, uint4 data)
{
  __gen_ocl_sub_group_block_write_ui_image4(p, cord.x, cord.y, 0, 0, data);
}
OVERLOADABLE void intel_sub_group_block_write_ui8(image2d_t p, int2 cord, uint8 data)
{
  __gen_ocl_sub_group_block_write_ui_image8(p, cord.x, cord.y, 0, 0, data);
}

OVERLOADABLE void intel_sub_group_media_block_write_ui(int2 src_byte_offset, int width, int height, uint texels, image2d_t image)
{
  __gen_ocl_sub_group_block_write_ui_image(image, src_byte_offset.x, src_byte_offset.y, width, height, texels);
}

OVERLOADABLE void intel_sub_group_media_block_write_ui2(int2 src_byte_offset, int width, int height, uint2 texels, image2d_t image)
{
  __gen_ocl_sub_group_block_write_ui_image2(image, src_byte_offset.x, src_byte_offset.y, width, height, texels);
}

OVERLOADABLE void intel_sub_group_media_block_write_ui4(int2 src_byte_offset, int width, int height, uint4 texels, image2d_t image)
{
  __gen_ocl_sub_group_block_write_ui_image4(image, src_byte_offset.x, src_byte_offset.y, width, height, texels);
}

OVERLOADABLE void intel_sub_group_media_block_write_ui8(int2 src_byte_offset, int width, int height, uint8 texels, image2d_t image)
{
  __gen_ocl_sub_group_block_write_ui_image8(image, src_byte_offset.x, src_byte_offset.y, width, height, texels);
}

CONST ushort __gen_ocl_sub_group_block_read_us_mem(const global ushort* p);
CONST ushort2 __gen_ocl_sub_group_block_read_us_mem2(const global ushort* p);
CONST ushort4 __gen_ocl_sub_group_block_read_us_mem4(const global ushort* p);
CONST ushort8 __gen_ocl_sub_group_block_read_us_mem8(const global ushort* p);
OVERLOADABLE ushort intel_sub_group_block_read_us(const global ushort* p)
{
  return __gen_ocl_sub_group_block_read_us_mem(p);
}
OVERLOADABLE ushort2 intel_sub_group_block_read_us2(const global ushort* p)
{
  return __gen_ocl_sub_group_block_read_us_mem2(p);
}
OVERLOADABLE ushort4 intel_sub_group_block_read_us4(const global ushort* p)
{
  return __gen_ocl_sub_group_block_read_us_mem4(p);
}
OVERLOADABLE ushort8 intel_sub_group_block_read_us8(const global ushort* p)
{
  return __gen_ocl_sub_group_block_read_us_mem8(p);
}

void __gen_ocl_sub_group_block_write_us_mem(global ushort* p, ushort data);
void __gen_ocl_sub_group_block_write_us_mem2(global ushort* p, ushort2 data);
void __gen_ocl_sub_group_block_write_us_mem4(global ushort* p, ushort4 data);
void __gen_ocl_sub_group_block_write_us_mem8(global ushort* p, ushort8 data);
OVERLOADABLE void intel_sub_group_block_write_us(global ushort* p, ushort data)
{
  __gen_ocl_sub_group_block_write_us_mem(p, data);
}
OVERLOADABLE void intel_sub_group_block_write_us2(global ushort* p, ushort2 data)
{
  __gen_ocl_sub_group_block_write_us_mem2(p, data);
}
OVERLOADABLE void intel_sub_group_block_write_us4(global ushort* p,ushort4 data)
{
  __gen_ocl_sub_group_block_write_us_mem4(p, data);
}
OVERLOADABLE void intel_sub_group_block_write_us8(global ushort* p,ushort8 data)
{
  __gen_ocl_sub_group_block_write_us_mem8(p, data);
}

CONST ushort __gen_ocl_sub_group_block_read_us_image(image2d_t p, int x, int y, int w, int h);
CONST ushort2 __gen_ocl_sub_group_block_read_us_image2(image2d_t p, int x, int y, int w, int h);
CONST ushort4 __gen_ocl_sub_group_block_read_us_image4(image2d_t p, int x, int y, int w, int h);
CONST ushort8 __gen_ocl_sub_group_block_read_us_image8(image2d_t p, int x, int y, int w, int h);
CONST ushort16 __gen_ocl_sub_group_block_read_us_image16(image2d_t p, int x, int y, int w, int h);
OVERLOADABLE ushort intel_sub_group_block_read_us(image2d_t p, int2 cord)
{
  return __gen_ocl_sub_group_block_read_us_image(p, cord.x, cord.y, 0, 0);
}
OVERLOADABLE ushort2 intel_sub_group_block_read_us2(image2d_t p, int2 cord)
{
  return __gen_ocl_sub_group_block_read_us_image2(p, cord.x, cord.y, 0, 0);
}
OVERLOADABLE ushort4 intel_sub_group_block_read_us4(image2d_t p, int2 cord)
{
  return __gen_ocl_sub_group_block_read_us_image4(p, cord.x, cord.y, 0, 0);
}
OVERLOADABLE ushort8 intel_sub_group_block_read_us8(image2d_t p, int2 cord)
{
  return __gen_ocl_sub_group_block_read_us_image8(p, cord.x, cord.y, 0, 0);
}

OVERLOADABLE ushort intel_sub_group_media_block_read_us(int2 src_byte_offset, int width, int height, read_only image2d_t image)
{
  return __gen_ocl_sub_group_block_read_us_image(image, src_byte_offset.x, src_byte_offset.y, width, height);
}

OVERLOADABLE ushort2 intel_sub_group_media_block_read_us2(int2 src_byte_offset, int width, int height, read_only image2d_t image)
{
  return __gen_ocl_sub_group_block_read_us_image2(image, src_byte_offset.x, src_byte_offset.y, width, height);
}

OVERLOADABLE ushort4 intel_sub_group_media_block_read_us4(int2 src_byte_offset, int width, int height, read_only image2d_t image)
{
  return __gen_ocl_sub_group_block_read_us_image4(image, src_byte_offset.x, src_byte_offset.y, width, height);
}

OVERLOADABLE ushort8 intel_sub_group_media_block_read_us8(int2 src_byte_offset, int width, int height, read_only image2d_t image)
{
  return __gen_ocl_sub_group_block_read_us_image8(image, src_byte_offset.x, src_byte_offset.y, width, height);
}

OVERLOADABLE ushort16 intel_sub_group_media_block_read_us16(int2 src_byte_offset, int width, int height, read_only image2d_t image)
{
  return __gen_ocl_sub_group_block_read_us_image16(image, src_byte_offset.x, src_byte_offset.y, width, height);
}

void __gen_ocl_sub_group_block_write_us_image(image2d_t p, int x, int y, int w, int h, ushort data);
void __gen_ocl_sub_group_block_write_us_image2(image2d_t p, int x, int y, int w, int h, ushort2 data);
void __gen_ocl_sub_group_block_write_us_image4(image2d_t p, int x, int y, int w, int h, ushort4 data);
void __gen_ocl_sub_group_block_write_us_image8(image2d_t p, int x, int y, int w, int h, ushort8 data);
void __gen_ocl_sub_group_block_write_us_image16(image2d_t p, int x, int y, int w, int h, ushort16 data);
OVERLOADABLE void intel_sub_group_block_write_us(image2d_t p, int2 cord, ushort data)
{
  __gen_ocl_sub_group_block_write_us_image(p, cord.x, cord.y, 0, 0, data);
}
OVERLOADABLE void intel_sub_group_block_write_us2(image2d_t p, int2 cord, ushort2 data)
{
  __gen_ocl_sub_group_block_write_us_image2(p, cord.x, cord.y, 0, 0, data);
}
OVERLOADABLE void intel_sub_group_block_write_us4(image2d_t p, int2 cord, ushort4 data)
{
  __gen_ocl_sub_group_block_write_us_image4(p, cord.x, cord.y, 0, 0, data);
}
OVERLOADABLE void intel_sub_group_block_write_us8(image2d_t p, int2 cord, ushort8 data)
{
  __gen_ocl_sub_group_block_write_us_image8(p, cord.x, cord.y, 0, 0, data);
}

OVERLOADABLE void intel_sub_group_media_block_write_us(int2 src_byte_offset, int width, int height, ushort texels, image2d_t image)
{
  __gen_ocl_sub_group_block_write_us_image(image, src_byte_offset.x, src_byte_offset.y, width, height, texels);
}

OVERLOADABLE void intel_sub_group_media_block_write_us2(int2 src_byte_offset, int width, int height, ushort2 texels, image2d_t image)
{
  __gen_ocl_sub_group_block_write_us_image2(image, src_byte_offset.x, src_byte_offset.y, width, height, texels);
}

OVERLOADABLE void intel_sub_group_media_block_write_us4(int2 src_byte_offset, int width, int height, ushort4 texels, image2d_t image)
{
  __gen_ocl_sub_group_block_write_us_image4(image, src_byte_offset.x, src_byte_offset.y, width, height, texels);
}

OVERLOADABLE void intel_sub_group_media_block_write_us8(int2 src_byte_offset, int width, int height, ushort8 texels, image2d_t image)
{
  __gen_ocl_sub_group_block_write_us_image8(image, src_byte_offset.x, src_byte_offset.y, width, height, texels);
}

OVERLOADABLE void intel_sub_group_media_block_write_us16(int2 src_byte_offset, int width, int height, ushort16 texels, image2d_t image)
{
  __gen_ocl_sub_group_block_write_us_image16(image, src_byte_offset.x, src_byte_offset.y, width, height, texels);
}

CONST uchar __gen_ocl_sub_group_block_read_uc_image(image2d_t p, int x, int y, int w, int h);
CONST uchar2 __gen_ocl_sub_group_block_read_uc_image2(image2d_t p, int x, int y, int w, int h);
CONST uchar4 __gen_ocl_sub_group_block_read_uc_image4(image2d_t p, int x, int y, int w, int h);
CONST uchar8 __gen_ocl_sub_group_block_read_uc_image8(image2d_t p, int x, int y, int w, int h);
CONST uchar16 __gen_ocl_sub_group_block_read_uc_image16(image2d_t p, int x, int y, int w, int h);
OVERLOADABLE uchar intel_sub_group_media_block_read_uc(int2 src_byte_offset, int width, int height, read_only image2d_t image)
{
  return __gen_ocl_sub_group_block_read_uc_image(image, src_byte_offset.x, src_byte_offset.y, width, height);
}

OVERLOADABLE uchar2 intel_sub_group_media_block_read_uc2(int2 src_byte_offset, int width, int height, read_only image2d_t image)
{
  return __gen_ocl_sub_group_block_read_uc_image2(image, src_byte_offset.x, src_byte_offset.y, width, height);
}

OVERLOADABLE uchar4 intel_sub_group_media_block_read_uc4(int2 src_byte_offset, int width, int height, read_only image2d_t image)
{
  return __gen_ocl_sub_group_block_read_uc_image4(image, src_byte_offset.x, src_byte_offset.y, width, height);
}

OVERLOADABLE uchar8 intel_sub_group_media_block_read_uc8(int2 src_byte_offset, int width, int height, read_only image2d_t image)
{
  return __gen_ocl_sub_group_block_read_uc_image8(image, src_byte_offset.x, src_byte_offset.y, width, height);
}

OVERLOADABLE uchar16 intel_sub_group_media_block_read_uc16(int2 src_byte_offset, int width, int height, read_only image2d_t image)
{
  return __gen_ocl_sub_group_block_read_uc_image16(image, src_byte_offset.x, src_byte_offset.y, width, height);
}

void __gen_ocl_sub_group_block_write_uc_image(image2d_t p, int x, int y, int w, int h, uchar data);
void __gen_ocl_sub_group_block_write_uc_image2(image2d_t p, int x, int y, int w, int h, uchar2 data);
void __gen_ocl_sub_group_block_write_uc_image4(image2d_t p, int x, int y, int w, int h, uchar4 data);
void __gen_ocl_sub_group_block_write_uc_image8(image2d_t p, int x, int y, int w, int h, uchar8 data);
void __gen_ocl_sub_group_block_write_uc_image16(image2d_t p, int x, int y, int w, int h, uchar16 data);
OVERLOADABLE void intel_sub_group_media_block_write_uc(int2 src_byte_offset, int width, int height, uchar texels, image2d_t image)
{
  __gen_ocl_sub_group_block_write_uc_image(image, src_byte_offset.x, src_byte_offset.y, width, height, texels);
}

OVERLOADABLE void intel_sub_group_media_block_write_uc2(int2 src_byte_offset, int width, int height, uchar2 texels, image2d_t image)
{
  __gen_ocl_sub_group_block_write_uc_image2(image, src_byte_offset.x, src_byte_offset.y, width, height, texels);
}

OVERLOADABLE void intel_sub_group_media_block_write_uc4(int2 src_byte_offset, int width, int height, uchar4 texels, image2d_t image)
{
  __gen_ocl_sub_group_block_write_uc_image4(image, src_byte_offset.x, src_byte_offset.y, width, height, texels);
}

OVERLOADABLE void intel_sub_group_media_block_write_uc8(int2 src_byte_offset, int width, int height, uchar8 texels, image2d_t image)
{
  __gen_ocl_sub_group_block_write_uc_image8(image, src_byte_offset.x, src_byte_offset.y, width, height, texels);
}

OVERLOADABLE void intel_sub_group_media_block_write_uc16(int2 src_byte_offset, int width, int height, uchar16 texels, image2d_t image)
{
  __gen_ocl_sub_group_block_write_uc_image16(image, src_byte_offset.x, src_byte_offset.y, width, height, texels);
}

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
