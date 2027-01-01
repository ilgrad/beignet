/*
 * Copyright © 2015 Intel Corporation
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
#ifndef __OCL_SIMD_H__
#define __OCL_SIMD_H__

#include "ocl_types.h"

/////////////////////////////////////////////////////////////////////////////
// SIMD level function
/////////////////////////////////////////////////////////////////////////////
uint get_simd_size(void); // of the compiled kernel

OVERLOADABLE uint get_sub_group_size(void);
OVERLOADABLE uint get_max_sub_group_size(void);
OVERLOADABLE uint get_num_sub_groups(void);
OVERLOADABLE uint get_enqueued_num_sub_groups(void);
OVERLOADABLE uint get_sub_group_id(void);
OVERLOADABLE uint get_sub_group_local_id(void);

OVERLOADABLE int sub_group_any(int predicate);
OVERLOADABLE int sub_group_all(int predicate);
OVERLOADABLE void sub_group_barrier(cl_mem_fence_flags flags);

#define DEC_OP(TYPE, NAME)                                   \
  OVERLOADABLE TYPE sub_group_reduce_##NAME(TYPE x);         \
  OVERLOADABLE TYPE sub_group_scan_inclusive_##NAME(TYPE x); \
  OVERLOADABLE TYPE sub_group_scan_exclusive_##NAME(TYPE x);
#define DEC_VECTOR(TYPE, N) OVERLOADABLE TYPE##N sub_group_broadcast(TYPE##N x, uint local_id);
#define DEC(TYPE)                                               \
  DEC_OP(TYPE, add)                                             \
  DEC_OP(TYPE, min)                                             \
  DEC_OP(TYPE, max)                                             \
  OVERLOADABLE TYPE sub_group_broadcast(TYPE x, uint local_id); \
  DEC_VECTOR(TYPE, 2)                                           \
  DEC_VECTOR(TYPE, 3)                                           \
  DEC_VECTOR(TYPE, 4)                                           \
  DEC_VECTOR(TYPE, 8)                                           \
  DEC_VECTOR(TYPE, 16)                                          \
  OVERLOADABLE TYPE sub_group_shuffle(TYPE x, uint index);      \
  OVERLOADABLE TYPE sub_group_shuffle_xor(TYPE x, uint mask);   \
  OVERLOADABLE TYPE sub_group_shuffle_up(TYPE x, uint delta);   \
  OVERLOADABLE TYPE sub_group_shuffle_down(TYPE x, uint delta); \
  OVERLOADABLE TYPE sub_group_rotate(TYPE x, int delta);        \
  OVERLOADABLE TYPE sub_group_clustered_rotate(TYPE x, int delta, uint clustersize);
DEC(char)
DEC(uchar)
DEC(short)
DEC(ushort)
DEC(int)
DEC(uint)
DEC(long)
DEC(ulong)
DEC(float)
DEC(double)
DEC(half)
#undef DEC
#undef DEC_VECTOR
#undef DEC_OP

#define DEC_OP(TYPE, NAME)                                         \
  OVERLOADABLE TYPE intel_sub_group_reduce_##NAME(TYPE x);         \
  OVERLOADABLE TYPE intel_sub_group_scan_inclusive_##NAME(TYPE x); \
  OVERLOADABLE TYPE intel_sub_group_scan_exclusive_##NAME(TYPE x);
#define DEC(TYPE)                                                     \
  OVERLOADABLE TYPE intel_sub_group_broadcast(TYPE x, uint local_id); \
  DEC_OP(TYPE, add)                                                   \
  DEC_OP(TYPE, min)                                                   \
  DEC_OP(TYPE, max)
DEC(short)
DEC(ushort)
#undef DEC
#undef DEC_OP

OVERLOADABLE float intel_sub_group_shuffle(float x, uint c);
OVERLOADABLE int intel_sub_group_shuffle(int x, uint c);
OVERLOADABLE uint intel_sub_group_shuffle(uint x, uint c);
OVERLOADABLE short intel_sub_group_shuffle(short x, uint c);
OVERLOADABLE ushort intel_sub_group_shuffle(ushort x, uint c);

OVERLOADABLE float intel_sub_group_shuffle_down(float x, float y, uint c);
OVERLOADABLE int intel_sub_group_shuffle_down(int x, int y, uint c);
OVERLOADABLE uint intel_sub_group_shuffle_down(uint x, uint y, uint c);
OVERLOADABLE short intel_sub_group_shuffle_down(short x, short y, uint c);
OVERLOADABLE ushort intel_sub_group_shuffle_down(ushort x, ushort y, uint c);

OVERLOADABLE float intel_sub_group_shuffle_up(float x, float y, uint c);
OVERLOADABLE int intel_sub_group_shuffle_up(int x, int y, uint c);
OVERLOADABLE uint intel_sub_group_shuffle_up(uint x, uint y, uint c);
OVERLOADABLE short intel_sub_group_shuffle_up(short x, short y, uint c);
OVERLOADABLE ushort intel_sub_group_shuffle_up(ushort x, ushort y, uint c);

OVERLOADABLE float intel_sub_group_shuffle_xor(float x, uint c);
OVERLOADABLE int intel_sub_group_shuffle_xor(int x, uint c);
OVERLOADABLE uint intel_sub_group_shuffle_xor(uint x, uint c);
OVERLOADABLE short intel_sub_group_shuffle_xor(short x, uint c);
OVERLOADABLE ushort intel_sub_group_shuffle_xor(ushort x, uint c);

/* Blocks of a buffer or an image. Programs pass images to write with and without "write_only" */
#define BLOCK_MEM(TYPE, SUFFIX, N)                                                  \
  OVERLOADABLE TYPE##N intel_sub_group_block_read##SUFFIX##N(const global TYPE *p); \
  OVERLOADABLE void intel_sub_group_block_write##SUFFIX##N(global TYPE *p, TYPE##N data);
#define BLOCK_IMAGE_ROW(TYPE, SUFFIX, N)                                                                              \
  OVERLOADABLE TYPE##N intel_sub_group_block_read##SUFFIX##N(image2d_t image, int2 byte_coord);                       \
  OVERLOADABLE void intel_sub_group_block_write##SUFFIX##N(read_only image2d_t image, int2 byte_coord, TYPE##N data); \
  OVERLOADABLE void intel_sub_group_block_write##SUFFIX##N(write_only image2d_t image, int2 byte_coord, TYPE##N data);
#define BLOCK_IMAGE(TYPE, SUFFIX, N)                                                                            \
  OVERLOADABLE TYPE##N intel_sub_group_media_block_read##SUFFIX##N(int2 src_byte_offset, int width, int height, \
                                                                   read_only image2d_t image);                  \
  OVERLOADABLE void intel_sub_group_media_block_write##SUFFIX##N(int2 src_byte_offset, int width, int height,   \
                                                                 TYPE##N texels, read_only image2d_t image);    \
  OVERLOADABLE void intel_sub_group_media_block_write##SUFFIX##N(int2 src_byte_offset, int width, int height,   \
                                                                 TYPE##N texels, write_only image2d_t image);
#define BLOCK_SIZES(BLOCK, ...) \
  BLOCK(__VA_ARGS__, )          \
  BLOCK(__VA_ARGS__, 2)         \
  BLOCK(__VA_ARGS__, 4)         \
  BLOCK(__VA_ARGS__, 8)

BLOCK_SIZES(BLOCK_MEM, uint, )
BLOCK_SIZES(BLOCK_MEM, uint, _ui)
BLOCK_SIZES(BLOCK_MEM, ushort, _us)
BLOCK_SIZES(BLOCK_IMAGE_ROW, uint, )
BLOCK_SIZES(BLOCK_IMAGE_ROW, uint, _ui)
BLOCK_SIZES(BLOCK_IMAGE_ROW, ushort, _us)
BLOCK_SIZES(BLOCK_IMAGE, uint, _ui)
BLOCK_SIZES(BLOCK_IMAGE, ushort, _us)
BLOCK_IMAGE(ushort, _us, 16)
BLOCK_SIZES(BLOCK_IMAGE, uchar, _uc)
BLOCK_IMAGE(uchar, _uc, 16)
#undef BLOCK_MEM
#undef BLOCK_IMAGE_ROW
#undef BLOCK_IMAGE
#undef BLOCK_SIZES
