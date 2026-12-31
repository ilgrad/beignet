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
#ifndef __OCL_IMAGE_H__
#define __OCL_IMAGE_H__

#include "ocl_types.h"

#define int1 int
#define float1 float

/* Results of get_image_channel_order and get_image_channel_data_type, the same numbers as CL_... in cl.h */
#define CLK_R 0x10B0
#define CLK_A 0x10B1
#define CLK_RG 0x10B2
#define CLK_RA 0x10B3
#define CLK_RGB 0x10B4
#define CLK_RGBA 0x10B5
#define CLK_BGRA 0x10B6
#define CLK_ARGB 0x10B7
#define CLK_INTENSITY 0x10B8
#define CLK_LUMINANCE 0x10B9
#define CLK_Rx 0x10BA
#define CLK_RGx 0x10BB
#define CLK_RGBx 0x10BC
#define CLK_DEPTH 0x10BD
#define CLK_sRGB 0x10BF
#define CLK_sRGBx 0x10C0
#define CLK_sRGBA 0x10C1
#define CLK_sBGRA 0x10C2
#define CLK_ABGR 0x10C3
#define CLK_SNORM_INT8 0x10D0
#define CLK_SNORM_INT16 0x10D1
#define CLK_UNORM_INT8 0x10D2
#define CLK_UNORM_INT16 0x10D3
#define CLK_UNORM_SHORT_565 0x10D4
#define CLK_UNORM_SHORT_555 0x10D5
#define CLK_UNORM_INT_101010 0x10D6
#define CLK_SIGNED_INT8 0x10D7
#define CLK_SIGNED_INT16 0x10D8
#define CLK_SIGNED_INT32 0x10D9
#define CLK_UNSIGNED_INT8 0x10DA
#define CLK_UNSIGNED_INT16 0x10DB
#define CLK_UNSIGNED_INT32 0x10DC
#define CLK_HALF_FLOAT 0x10DD
#define CLK_FLOAT 0x10DE
#define CLK_UNORM_INT_101010_2 0x10E0

#pragma OPENCL EXTENSION cl_khr_3d_image_writes : enable

#define DECL_IMAGE_READ_SAMPLE_RETTYPE(IMG_TYPE, DATA_YPE, SUFFIX, N)                                 \
  OVERLOADABLE DATA_YPE read_image##SUFFIX(IMG_TYPE cl_image, const sampler_t sampler, int##N coord); \
  OVERLOADABLE DATA_YPE read_image##SUFFIX(IMG_TYPE cl_image, const sampler_t sampler, float##N coord);

#define DECL_IMAGE_READ_NO_SAMPLE_RETTYPE(IMG_TYPE, DATA_YPE, SUFFIX, N) \
  OVERLOADABLE DATA_YPE read_image##SUFFIX(IMG_TYPE cl_image, int##N coord);

#define DECL_IMAGE_WRITE_RETTYPE(IMG_TYPE, DATA_YPE, SUFFIX, N) \
  OVERLOADABLE void write_image##SUFFIX(IMG_TYPE cl_image, int##N coord, DATA_YPE color);

#define DECL_IMAGE_TYPE_READ_NO_SAMPLE(IMG_TYPE, N)         \
  DECL_IMAGE_READ_NO_SAMPLE_RETTYPE(IMG_TYPE, int4, i, N)   \
  DECL_IMAGE_READ_NO_SAMPLE_RETTYPE(IMG_TYPE, uint4, ui, N) \
  DECL_IMAGE_READ_NO_SAMPLE_RETTYPE(IMG_TYPE, float4, f, N)

#define DECL_IMAGE_TYPE_READ_SAMPLE(IMG_TYPE, N)         \
  DECL_IMAGE_READ_SAMPLE_RETTYPE(IMG_TYPE, int4, i, N)   \
  DECL_IMAGE_READ_SAMPLE_RETTYPE(IMG_TYPE, uint4, ui, N) \
  DECL_IMAGE_READ_SAMPLE_RETTYPE(IMG_TYPE, float4, f, N)

#define DECL_IMAGE_TYPE_WRITE(IMG_TYPE, N)         \
  DECL_IMAGE_WRITE_RETTYPE(IMG_TYPE, int4, i, N)   \
  DECL_IMAGE_WRITE_RETTYPE(IMG_TYPE, uint4, ui, N) \
  DECL_IMAGE_WRITE_RETTYPE(IMG_TYPE, float4, f, N)

#define DECL_IMAGE(IMG_TYPE, N)                         \
  DECL_IMAGE_TYPE_READ_NO_SAMPLE(read_only IMG_TYPE, N) \
  DECL_IMAGE_TYPE_READ_SAMPLE(read_only IMG_TYPE, N)    \
  DECL_IMAGE_TYPE_WRITE(write_only IMG_TYPE, N)

DECL_IMAGE(image1d_t, 1)
DECL_IMAGE(image2d_t, 2)
DECL_IMAGE(image1d_array_t, 2)
DECL_IMAGE(image3d_t, 3)
DECL_IMAGE(image3d_t, 4)
DECL_IMAGE(image2d_array_t, 3)
DECL_IMAGE(image2d_array_t, 4)

#define DECL_DEPTH_IMAGE(IMG_TYPE, N)                                \
  DECL_IMAGE_READ_NO_SAMPLE_RETTYPE(read_only IMG_TYPE, float, f, N) \
  DECL_IMAGE_READ_SAMPLE_RETTYPE(read_only IMG_TYPE, float, f, N)    \
  DECL_IMAGE_WRITE_RETTYPE(write_only IMG_TYPE, float, f, N)

DECL_DEPTH_IMAGE(image2d_depth_t, 2)
DECL_DEPTH_IMAGE(image2d_array_depth_t, 4)

#undef DECL_DEPTH_IMAGE

#undef DECL_IMAGE

#define DECL_IMAGE(IMG_TYPE, N)                         \
  DECL_IMAGE_TYPE_READ_NO_SAMPLE(read_only IMG_TYPE, N) \
  DECL_IMAGE_TYPE_WRITE(write_only IMG_TYPE, N)

DECL_IMAGE(image1d_buffer_t, 1)

#undef int1
#undef float1
#undef DECL_IMAGE_TYPE_READ_NO_SAMPLE
#undef DECL_IMAGE_TYPE_WRITE
#undef DECL_IMAGE

#define DECL_DEPTH_IMAGE_INFO(IMG_TYPE)                         \
  OVERLOADABLE int get_image_channel_data_type(IMG_TYPE image); \
  OVERLOADABLE int get_image_channel_order(IMG_TYPE image);     \
  OVERLOADABLE int get_image_width(IMG_TYPE image);             \
  OVERLOADABLE int get_image_height(IMG_TYPE image);            \
  OVERLOADABLE int2 get_image_dim(IMG_TYPE image);

DECL_DEPTH_IMAGE_INFO(read_only image2d_depth_t)
DECL_DEPTH_IMAGE_INFO(write_only image2d_depth_t)
DECL_DEPTH_IMAGE_INFO(read_only image2d_array_depth_t)
DECL_DEPTH_IMAGE_INFO(write_only image2d_array_depth_t)
OVERLOADABLE size_t get_image_array_size(read_only image2d_array_depth_t image);
OVERLOADABLE size_t get_image_array_size(write_only image2d_array_depth_t image);

#undef DECL_DEPTH_IMAGE_INFO

OVERLOADABLE int get_image_channel_data_type(read_only image1d_t image);
OVERLOADABLE int get_image_channel_order(read_only image1d_t image);
OVERLOADABLE int get_image_width(read_only image1d_t image);

OVERLOADABLE int get_image_channel_data_type(read_only image1d_buffer_t image);
OVERLOADABLE int get_image_channel_order(read_only image1d_buffer_t image);
OVERLOADABLE int get_image_width(read_only image1d_buffer_t image);

OVERLOADABLE int get_image_channel_data_type(read_only image2d_t image);
OVERLOADABLE int get_image_channel_order(read_only image2d_t image);
OVERLOADABLE int get_image_width(read_only image2d_t image);
OVERLOADABLE int get_image_height(read_only image2d_t image);
OVERLOADABLE int2 get_image_dim(read_only image2d_t image);

OVERLOADABLE int get_image_channel_data_type(read_only image1d_array_t image);
OVERLOADABLE int get_image_channel_order(read_only image1d_array_t image);
OVERLOADABLE int get_image_width(read_only image1d_array_t image);
OVERLOADABLE size_t get_image_array_size(read_only image1d_array_t image);

OVERLOADABLE int get_image_channel_data_type(read_only image3d_t image);
OVERLOADABLE int get_image_channel_order(read_only image3d_t image);
OVERLOADABLE int get_image_width(read_only image3d_t image);
OVERLOADABLE int get_image_height(read_only image3d_t image);
OVERLOADABLE int get_image_depth(read_only image3d_t image);
OVERLOADABLE int4 get_image_dim(read_only image3d_t image);

OVERLOADABLE int get_image_channel_data_type(read_only image2d_array_t image);
OVERLOADABLE int get_image_channel_order(read_only image2d_array_t image);
OVERLOADABLE int get_image_width(read_only image2d_array_t image);
OVERLOADABLE int get_image_height(read_only image2d_array_t image);
OVERLOADABLE int2 get_image_dim(read_only image2d_array_t image);
OVERLOADABLE size_t get_image_array_size(read_only image2d_array_t image);

OVERLOADABLE int get_image_channel_data_type(write_only image1d_t image);
OVERLOADABLE int get_image_channel_order(write_only image1d_t image);
OVERLOADABLE int get_image_width(write_only image1d_t image);

OVERLOADABLE int get_image_channel_data_type(write_only image1d_buffer_t image);
OVERLOADABLE int get_image_channel_order(write_only image1d_buffer_t image);
OVERLOADABLE int get_image_width(write_only image1d_buffer_t image);

OVERLOADABLE int get_image_channel_data_type(write_only image2d_t image);
OVERLOADABLE int get_image_channel_order(write_only image2d_t image);
OVERLOADABLE int get_image_width(write_only image2d_t image);
OVERLOADABLE int get_image_height(write_only image2d_t image);
OVERLOADABLE int2 get_image_dim(write_only image2d_t image);

OVERLOADABLE int get_image_channel_data_type(write_only image1d_array_t image);
OVERLOADABLE int get_image_channel_order(write_only image1d_array_t image);
OVERLOADABLE int get_image_width(write_only image1d_array_t image);
OVERLOADABLE size_t get_image_array_size(write_only image1d_array_t image);

OVERLOADABLE int get_image_channel_data_type(write_only image3d_t image);
OVERLOADABLE int get_image_channel_order(write_only image3d_t image);
OVERLOADABLE int get_image_width(write_only image3d_t image);
OVERLOADABLE int get_image_height(write_only image3d_t image);
OVERLOADABLE int get_image_depth(write_only image3d_t image);
OVERLOADABLE int4 get_image_dim(write_only image3d_t image);

OVERLOADABLE int get_image_channel_data_type(write_only image2d_array_t image);
OVERLOADABLE int get_image_channel_order(write_only image2d_array_t image);
OVERLOADABLE int get_image_width(write_only image2d_array_t image);
OVERLOADABLE int get_image_height(write_only image2d_array_t image);
OVERLOADABLE int2 get_image_dim(write_only image2d_array_t image);
OVERLOADABLE size_t get_image_array_size(write_only image2d_array_t image);

#endif
