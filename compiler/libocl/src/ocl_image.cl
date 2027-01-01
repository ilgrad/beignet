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
#include "ocl_image.h"
#include "ocl_math.h"
#include "ocl_integer.h"
#include "ocl_common.h"
#include "ocl_convert.h"
#include "ocl_relational.h"

#define int1 int
#define float1 float

///////////////////////////////////////////////////////////////////////////////
// Beignet builtin functions.
///////////////////////////////////////////////////////////////////////////////

#ifdef __opencl_c_read_write_images
#define FOR_READ_WRITE(...) __VA_ARGS__
#else
#define FOR_READ_WRITE(...)
#endif

#define DECL_GEN_OCL_READ_IMAGE(image_type, n) \
  OVERLOADABLE int4 __gen_ocl_read_imagei(image_type image, sampler_t sampler, float##n coord, uint offset); \
  OVERLOADABLE int4 __gen_ocl_read_imagei(image_type image, sampler_t sampler, int##n coord, uint offset); \
  OVERLOADABLE uint4 __gen_ocl_read_imageui(image_type image, sampler_t sampler, float##n coord, uint offset); \
  OVERLOADABLE uint4 __gen_ocl_read_imageui(image_type image, sampler_t sampler, int##n coord, uint offset); \
  OVERLOADABLE float4 __gen_ocl_read_imagef(image_type image, sampler_t sampler, float##n coord, uint offset); \
  OVERLOADABLE float4 __gen_ocl_read_imagef(image_type image, sampler_t sampler, int##n coord, uint offset);
#define DECL_GEN_OCL_WRITE_IMAGE(image_type, n) \
  OVERLOADABLE void __gen_ocl_write_imagei(image_type image, int##n coord, int4 color); \
  OVERLOADABLE void __gen_ocl_write_imageui(image_type image, int##n coord, uint4 color); \
  OVERLOADABLE void __gen_ocl_write_imagef(image_type image, int##n coord, float4 color);
#define DECL_GEN_OCL_RW_IMAGE(image_type, n) \
  DECL_GEN_OCL_READ_IMAGE(read_only image_type, n) \
  DECL_GEN_OCL_WRITE_IMAGE(write_only image_type, n) \
  FOR_READ_WRITE(OVERLOADABLE uint __gen_ocl_read_image_word(read_write image_type image, int##n coord, uint surface);) \
  FOR_READ_WRITE(DECL_GEN_OCL_WRITE_IMAGE(read_write image_type, n))

#define DECL_GEN_OCL_QUERY_IMAGE(image_type) \
  OVERLOADABLE int __gen_ocl_get_image_width(image_type image) CONST; \
  OVERLOADABLE int __gen_ocl_get_image_height(image_type image) CONST; \
  OVERLOADABLE int __gen_ocl_get_image_channel_data_type(image_type image) CONST; \
  OVERLOADABLE int __gen_ocl_get_image_channel_order(image_type image) CONST; \
  OVERLOADABLE int __gen_ocl_get_image_depth(image_type image) CONST;
#define DECL_GEN_OCL_QUERY_IMAGES(access_qual) \
  DECL_GEN_OCL_QUERY_IMAGE(access_qual image1d_t) \
  DECL_GEN_OCL_QUERY_IMAGE(access_qual image1d_buffer_t) \
  DECL_GEN_OCL_QUERY_IMAGE(access_qual image1d_array_t) \
  DECL_GEN_OCL_QUERY_IMAGE(access_qual image2d_t) \
  DECL_GEN_OCL_QUERY_IMAGE(access_qual image2d_array_t) \
  DECL_GEN_OCL_QUERY_IMAGE(access_qual image3d_t) \
  DECL_GEN_OCL_QUERY_IMAGE(access_qual image2d_depth_t) \
  DECL_GEN_OCL_QUERY_IMAGE(access_qual image2d_array_depth_t)

DECL_GEN_OCL_RW_IMAGE(image1d_t, 1)
DECL_GEN_OCL_RW_IMAGE(image1d_buffer_t, 2)
DECL_GEN_OCL_RW_IMAGE(image1d_array_t, 2)
DECL_GEN_OCL_RW_IMAGE(image1d_array_t, 4)
DECL_GEN_OCL_RW_IMAGE(image2d_t, 2)
DECL_GEN_OCL_RW_IMAGE(image2d_array_t, 3)
DECL_GEN_OCL_RW_IMAGE(image3d_t, 3)
DECL_GEN_OCL_RW_IMAGE(image2d_array_t, 4)
DECL_GEN_OCL_RW_IMAGE(image3d_t, 4)
DECL_GEN_OCL_RW_IMAGE(image2d_depth_t, 2)
DECL_GEN_OCL_RW_IMAGE(image2d_array_depth_t, 4)

DECL_GEN_OCL_QUERY_IMAGES(read_only)
DECL_GEN_OCL_QUERY_IMAGES(write_only)
FOR_READ_WRITE(DECL_GEN_OCL_QUERY_IMAGES(read_write))

///////////////////////////////////////////////////////////////////////////////
// helper functions to validate array index.
///////////////////////////////////////////////////////////////////////////////
INLINE_OVERLOADABLE float __gen_nearest_layer(float layer) { return rint(layer); }
INLINE_OVERLOADABLE int __gen_nearest_layer(int layer) { return layer; }

#define GEN_VALIDATE_LAYER(type, n, image_type, layer)                                       \
INLINE_OVERLOADABLE type##n __gen_validate_array_index(type##n coord, image_type image)      \
{                                                                                            \
  type array_size = __gen_ocl_get_image_depth(image);                                        \
  coord.layer = clamp(__gen_nearest_layer(coord.layer), (type)0, array_size - (type)1);      \
  return coord;                                                                              \
}

#define GEN_VALIDATE_LAYERS(access_qual)                                                     \
GEN_VALIDATE_LAYER(float, 2, access_qual image1d_array_t, s1)                                \
GEN_VALIDATE_LAYER(int, 2, access_qual image1d_array_t, s1)                                  \
GEN_VALIDATE_LAYER(float, 3, access_qual image2d_array_t, s2)                                \
GEN_VALIDATE_LAYER(int, 3, access_qual image2d_array_t, s2)                                  \
GEN_VALIDATE_LAYER(float, 4, access_qual image2d_array_t, s2)                                \
GEN_VALIDATE_LAYER(int, 4, access_qual image2d_array_t, s2)                                  \
GEN_VALIDATE_LAYER(float, 4, access_qual image2d_array_depth_t, s2)                          \
GEN_VALIDATE_LAYER(int, 4, access_qual image2d_array_depth_t, s2)

GEN_VALIDATE_LAYERS(read_only)
GEN_VALIDATE_LAYERS(write_only)
FOR_READ_WRITE(GEN_VALIDATE_LAYERS(read_write))

// For non array image type, we need to do nothing.
#define GEN_VALIDATE_ARRAY_INDEX(coord_type, image_type) \
INLINE_OVERLOADABLE coord_type __gen_validate_array_index(coord_type coord, image_type image) \
{ \
  return coord; \
}

#define GEN_VALIDATE_ARRAY_INDICES(access_qual) \
  GEN_VALIDATE_ARRAY_INDEX(float, access_qual image1d_t) \
  GEN_VALIDATE_ARRAY_INDEX(int, access_qual image1d_t) \
  GEN_VALIDATE_ARRAY_INDEX(float, access_qual image1d_buffer_t) \
  GEN_VALIDATE_ARRAY_INDEX(int, access_qual image1d_buffer_t) \
  GEN_VALIDATE_ARRAY_INDEX(float2, access_qual image2d_t) \
  GEN_VALIDATE_ARRAY_INDEX(int2, access_qual image2d_t) \
  GEN_VALIDATE_ARRAY_INDEX(float2, access_qual image2d_depth_t) \
  GEN_VALIDATE_ARRAY_INDEX(int2, access_qual image2d_depth_t) \
  GEN_VALIDATE_ARRAY_INDEX(float3, access_qual image3d_t) \
  GEN_VALIDATE_ARRAY_INDEX(int3, access_qual image3d_t) \
  GEN_VALIDATE_ARRAY_INDEX(float4, access_qual image3d_t) \
  GEN_VALIDATE_ARRAY_INDEX(int4, access_qual image3d_t)
GEN_VALIDATE_ARRAY_INDICES(read_only)
GEN_VALIDATE_ARRAY_INDICES(write_only)
FOR_READ_WRITE(GEN_VALIDATE_ARRAY_INDICES(read_write))

///////////////////////////////////////////////////////////////////////////////
// Helper functions to work around some coordiate boundary issues.
// The major issue on Gen7/Gen7.5 are the sample message could not sampling
// integer type surfaces correctly with CLK_ADDRESS_CLAMP and CLK_FILTER_NEAREST.
// The work around is to use a LD message instead of normal sample message.
///////////////////////////////////////////////////////////////////////////////

// The compiler replaces it for a sampler that is a constant
int __gen_ocl_sampler_to_int(sampler_t);

bool __gen_sampler_need_fix(const sampler_t sampler)
{
  return (__gen_ocl_sampler_to_int(sampler) & (__CLK_ADDRESS_MASK | __CLK_FILTER_MASK)) == (CLK_ADDRESS_CLAMP | CLK_FILTER_NEAREST);
}

bool __gen_sampler_need_rounding_fix(const sampler_t sampler)
{
  return (__gen_ocl_sampler_to_int(sampler) & CLK_NORMALIZED_COORDS_TRUE) == 0;
}

bool __gen_sampler_need_linear_fix(const sampler_t sampler)
{
  return (__gen_ocl_sampler_to_int(sampler) & (__CLK_ADDRESS_MASK | __CLK_FILTER_MASK | CLK_NORMALIZED_COORDS_TRUE)) ==
         (CLK_ADDRESS_CLAMP | CLK_FILTER_LINEAR);
}

// The sampler rounds a coordinate in pixels below 0 up to 1/256 of a pixel, not
// to the nearest one, so that the weight of the border color is too small.
#define GEN_ROUND_NEG_COORD(type)                                             \
INLINE_OVERLOADABLE type __gen_round_neg_coord(type coord)                    \
{                                                                             \
  return select(coord, rint(coord * 0x1p8f) * 0x1p-8f, coord < 0);            \
}
GEN_ROUND_NEG_COORD(float)
GEN_ROUND_NEG_COORD(float2)
GEN_ROUND_NEG_COORD(float3)
GEN_ROUND_NEG_COORD(float4)
#undef GEN_ROUND_NEG_COORD

// The sampler rounds to 1/256 of a pixel, so that a coordinate just below 0
// would not get the border color.
INLINE_OVERLOADABLE float __gen_fixup_float_coord(float tmpCoord)
{
  if (tmpCoord < 0 && tmpCoord > -0x1p-8f)
    tmpCoord += -0x1p-8f;
  return tmpCoord;
}

INLINE_OVERLOADABLE float2 __gen_fixup_float_coord(float2 tmpCoord)
{
  if (tmpCoord.s0 < 0 && tmpCoord.s0 > -0x1p-8f)
    tmpCoord.s0 += -0x1p-8f;
  if (tmpCoord.s1 < 0 && tmpCoord.s1 > -0x1p-8f)
    tmpCoord.s1 += -0x1p-8f;
  return tmpCoord;
}

INLINE_OVERLOADABLE float3 __gen_fixup_float_coord(float3 tmpCoord)
{
  if (tmpCoord.s0 < 0 && tmpCoord.s0 > -0x1p-8f)
    tmpCoord.s0 += -0x1p-8f;
  if (tmpCoord.s1 < 0 && tmpCoord.s1 > -0x1p-8f)
    tmpCoord.s1 += -0x1p-8f;
  if (tmpCoord.s2 < 0 && tmpCoord.s2 > -0x1p-8f)
    tmpCoord.s2 += -0x1p-8f;
  return tmpCoord;
}

INLINE_OVERLOADABLE float4 __gen_fixup_float_coord(float4 tmpCoord)
{
  if (tmpCoord.s0 < 0 && tmpCoord.s0 > -0x1p-8f)
    tmpCoord.s0 += -0x1p-8f;
  if (tmpCoord.s1 < 0 && tmpCoord.s1 > -0x1p-8f)
    tmpCoord.s1 += -0x1p-8f;
  if (tmpCoord.s2 < 0 && tmpCoord.s2 > -0x1p-8f)
    tmpCoord.s2 += -0x1p-8f;
  return tmpCoord;
}

// Functions to denormalize coordiates, it's needed when we need to use LD
// message (sampler offset is non-zero) and the coordiates are normalized
// coordiates.
INLINE_OVERLOADABLE float __gen_denormalize_coord(const image1d_t image, float srcCoord)
{
  return srcCoord * __gen_ocl_get_image_width(image);
}

INLINE_OVERLOADABLE float2 __gen_denormalize_coord(const image1d_array_t image, float2 srcCoord)
{
  srcCoord.s0 = srcCoord.s0 * __gen_ocl_get_image_width(image);
  return srcCoord;
}

INLINE_OVERLOADABLE float __gen_denormalize_coord(const image1d_buffer_t image, float srcCoord)
{
  return srcCoord * __gen_ocl_get_image_width(image);
}

INLINE_OVERLOADABLE float2 __gen_denormalize_coord(const image2d_t image, float2 srcCoord)
{
  srcCoord.s0 = srcCoord.s0 * __gen_ocl_get_image_width(image);
  srcCoord.s1 = srcCoord.s1 * __gen_ocl_get_image_height(image);
  return srcCoord;
}

INLINE_OVERLOADABLE float3 __gen_denormalize_coord(const image2d_array_t image, float3 srcCoord)
{
  srcCoord.s0 = srcCoord.s0 * __gen_ocl_get_image_width(image);
  srcCoord.s1 = srcCoord.s1 * __gen_ocl_get_image_height(image);
  return srcCoord;
}

INLINE_OVERLOADABLE float3 __gen_denormalize_coord(const image3d_t image, float3 srcCoord)
{
  srcCoord.s0 = srcCoord.s0 * __gen_ocl_get_image_width(image);
  srcCoord.s1 = srcCoord.s1 * __gen_ocl_get_image_height(image);
  srcCoord.s2 = srcCoord.s2 * __gen_ocl_get_image_depth(image);
  return srcCoord;
}

INLINE_OVERLOADABLE float4 __gen_denormalize_coord(const image2d_array_t image, float4 srcCoord)
{
  srcCoord.s0 = srcCoord.s0 * __gen_ocl_get_image_width(image);
  srcCoord.s1 = srcCoord.s1 * __gen_ocl_get_image_height(image);
  return srcCoord;
}

INLINE_OVERLOADABLE float4 __gen_denormalize_coord(const image3d_t image, float4 srcCoord)
{
  srcCoord.s0 = srcCoord.s0 * __gen_ocl_get_image_width(image);
  srcCoord.s1 = srcCoord.s1 * __gen_ocl_get_image_height(image);
  srcCoord.s2 = srcCoord.s2 * __gen_ocl_get_image_depth(image);
  return srcCoord;
}

INLINE_OVERLOADABLE float2 __gen_denormalize_coord(const image2d_depth_t image, float2 srcCoord)
{
  return srcCoord * convert_float2((int2)(__gen_ocl_get_image_width(image), __gen_ocl_get_image_height(image)));
}

INLINE_OVERLOADABLE float4 __gen_denormalize_coord(const image2d_array_depth_t image, float4 srcCoord)
{
  srcCoord.s0 = srcCoord.s0 * __gen_ocl_get_image_width(image);
  srcCoord.s1 = srcCoord.s1 * __gen_ocl_get_image_height(image);
  return srcCoord;
}

// After denormalize, we have to fixup the negative boundary.
INLINE_OVERLOADABLE float __gen_fixup_neg_boundary(float coord)
{
  return coord < 0 ? -1 : coord;
}

INLINE_OVERLOADABLE float2 __gen_fixup_neg_boundary(float2 coord)
{
  coord.s0 = coord.s0 < 0 ? -1 : coord.s0;
  coord.s1 = coord.s1 < 0 ? -1 : coord.s1;
  return coord;
}

INLINE_OVERLOADABLE float4 __gen_fixup_neg_boundary(float4 coord)
{
  coord.s0 = coord.s0 < 0 ? -1 : coord.s0;
  coord.s1 = coord.s1 < 0 ? -1 : coord.s1;
  coord.s2 = coord.s2 < 0 ? -1 : coord.s2;
  return coord;
}

INLINE_OVERLOADABLE float3 __gen_fixup_neg_boundary(float3 coord)
{
  coord.s0 = coord.s0 < 0 ? -1 : coord.s0;
  coord.s1 = coord.s1 < 0 ? -1 : coord.s1;
  coord.s2 = coord.s2 < 0 ? -1 : coord.s2;
  return coord;
}

///////////////////////////////////////////////////////////////////////////////
// Pixels of read_write images.
// The sampler has a cache with old pixels, and the message that empties it hangs
// an Ivy Bridge. So they come through the data port as the writes do. It gives
// the bits of a pixel, in numbers of 32 bits.
///////////////////////////////////////////////////////////////////////////////

#ifdef __opencl_c_read_write_images

INLINE_OVERLOADABLE int __gen_channel_bits(int type)
{
  return type == CLK_SNORM_INT8 || type == CLK_UNORM_INT8 || type == CLK_SIGNED_INT8 || type == CLK_UNSIGNED_INT8 ? 8
         : type == CLK_SIGNED_INT32 || type == CLK_UNSIGNED_INT32 || type == CLK_FLOAT                          ? 32
                                                                                                                  : 16;
}

INLINE_OVERLOADABLE int __gen_channel_count(int order)
{
  return order == CLK_R || order == CLK_DEPTH ? 1 : order == CLK_RG ? 2 : 4;
}

// Rows with more than 16384 numbers go on in the second surface
#define DECL_READ_WORDS(image_type, n, x)                                       \
INLINE_OVERLOADABLE uint4 __gen_read_words(read_write image_type image, int##n coord) \
{                                                                               \
  const int words = __gen_channel_bits(__gen_ocl_get_image_channel_data_type(image)) * \
                    __gen_channel_count(__gen_ocl_get_image_channel_order(image)) / 32; \
  uint4 data = 0;                                                               \
  if (words <= 1) {                                                             \
    data.s0 = __gen_ocl_read_image_word(image, coord, 0);                       \
  } else if (words == 4 && x >= 4096) {                                         \
    x = (x - 4096) * 4;                                                         \
    data.s0 = __gen_ocl_read_image_word(image, coord, 1);                       \
    x++;                                                                        \
    data.s1 = __gen_ocl_read_image_word(image, coord, 1);                       \
    x++;                                                                        \
    data.s2 = __gen_ocl_read_image_word(image, coord, 1);                       \
    x++;                                                                        \
    data.s3 = __gen_ocl_read_image_word(image, coord, 1);                       \
  } else {                                                                      \
    x *= words;                                                                 \
    data.s0 = __gen_ocl_read_image_word(image, coord, 0);                       \
    x++;                                                                        \
    data.s1 = __gen_ocl_read_image_word(image, coord, 0);                       \
    if (words == 4) {                                                           \
      x++;                                                                      \
      data.s2 = __gen_ocl_read_image_word(image, coord, 0);                     \
      x++;                                                                      \
      data.s3 = __gen_ocl_read_image_word(image, coord, 0);                     \
    }                                                                           \
  }                                                                             \
  return data;                                                                  \
}
DECL_READ_WORDS(image1d_t, 1, coord)
DECL_READ_WORDS(image1d_buffer_t, 2, coord.s0)
DECL_READ_WORDS(image1d_array_t, 2, coord.s0)
DECL_READ_WORDS(image2d_t, 2, coord.s0)
DECL_READ_WORDS(image2d_array_t, 3, coord.s0)
DECL_READ_WORDS(image2d_array_t, 4, coord.s0)
DECL_READ_WORDS(image3d_t, 3, coord.s0)
DECL_READ_WORDS(image3d_t, 4, coord.s0)
DECL_READ_WORDS(image2d_depth_t, 2, coord.s0)
DECL_READ_WORDS(image2d_array_depth_t, 4, coord.s0)
#undef DECL_READ_WORDS

// Each channel at the top of its number, the bits below are not defined
INLINE_OVERLOADABLE uint4 __gen_split_channels(uint4 data, int bits)
{
  return bits == 8    ? data.s0000 << (uint4)(24, 16, 8, 0)
         : bits == 16 ? data.s0011 << (uint4)(16, 0, 16, 0)
                      : data;
}

#define DECL_ADD_CHANNELS(type)                                                 \
INLINE_OVERLOADABLE type##4 __gen_add_channels(type##4 pixel, int order)        \
{                                                                               \
  const int count = __gen_channel_count(order);                                 \
  return count == 1 ? (type##4)(pixel.s0, 0, 0, 1) : count == 2 ? (type##4)(pixel.s01, 0, 1) : pixel; \
}
DECL_ADD_CHANNELS(int)
DECL_ADD_CHANNELS(uint)
DECL_ADD_CHANNELS(float)
#undef DECL_ADD_CHANNELS

INLINE_OVERLOADABLE uint4 __gen_convert_pixel_ui(uint4 data, int type, int order)
{
  const int bits = __gen_channel_bits(type);
  return __gen_add_channels(__gen_split_channels(data, bits) >> (uint)(32 - bits), order);
}

INLINE_OVERLOADABLE int4 __gen_convert_pixel_i(uint4 data, int type, int order)
{
  const int bits = __gen_channel_bits(type);
  return __gen_add_channels(as_int4(__gen_split_channels(data, bits)) >> (32 - bits), order);
}

float __gen_ocl_f16to32(short h);

INLINE_OVERLOADABLE float4 __gen_convert_pixel_f(uint4 data, int type, int order)
{
  const int bits = __gen_channel_bits(type);
  const uint4 channels = __gen_split_channels(data, bits);
  float4 pixel;
  if (type == CLK_FLOAT)
    pixel = as_float4(data);
  else if (type == CLK_HALF_FLOAT) {
    const short8 halves = as_short8(channels);
    pixel = (float4)(__gen_ocl_f16to32(halves.s1), __gen_ocl_f16to32(halves.s3), __gen_ocl_f16to32(halves.s5),
                     __gen_ocl_f16to32(halves.s7));
  } else if (type == CLK_UNORM_INT8 || type == CLK_UNORM_INT16)
    pixel = convert_float4(channels >> (uint)(32 - bits)) * (type == CLK_UNORM_INT8 ? 1 / 255.0f : 1 / 65535.0f);
  else
    pixel = max(convert_float4(as_int4(channels) >> (32 - bits)) * (type == CLK_SNORM_INT8 ? 1 / 127.0f : 1 / 32767.0f), -1.0f);
  if (order == CLK_BGRA) pixel = pixel.s2103;
  return __gen_add_channels(pixel, order);
}

#endif /* __opencl_c_read_write_images */

///////////////////////////////////////////////////////////////////////////////
// Built-in Image Read/Write Functions
///////////////////////////////////////////////////////////////////////////////

// 2D 3D Image Common Macro
#define GEN_FIX_FLOAT_ROUNDING 1
#define GEN_FIX_INT_CLAMPING 1

#define convert_float1 convert_float
#define convert_int1 convert_int

// For integer coordinates
#define DECL_READ_IMAGE0(int_clamping_fix, image_type,                        \
                         image_data_type, suffix, coord_type, n)              \
  OVERLOADABLE image_data_type read_image ##suffix(read_only image_type cl_image,       \
                                        const sampler_t sampler,              \
                                        coord_type coord)                     \
  {                                                                           \
    coord = __gen_validate_array_index(coord, cl_image);                      \
    if (int_clamping_fix && __gen_sampler_need_fix(sampler))                  \
      return __gen_ocl_read_image ##suffix(cl_image, sampler,                 \
                                           convert_int ##n(coord), 1);        \
    return __gen_ocl_read_image ##suffix(cl_image, sampler,                   \
                                         convert_float ##n (coord), 0);       \
  }

// For float coordinates
#define DECL_READ_IMAGE1(int_clamping_fix, image_type,                        \
                         image_data_type, suffix, coord_type, n)              \
  OVERLOADABLE image_data_type read_image ##suffix(read_only image_type cl_image,       \
                                        const sampler_t sampler,              \
                                        coord_type coord)                     \
  {                                                                           \
    coord_type tmpCoord = __gen_validate_array_index(coord, cl_image);        \
    if (GEN_FIX_FLOAT_ROUNDING | int_clamping_fix) {                          \
      if (__gen_sampler_need_fix(sampler)) {                                  \
        if (GEN_FIX_FLOAT_ROUNDING &&                                         \
            __gen_sampler_need_rounding_fix(sampler))                         \
          tmpCoord = __gen_fixup_float_coord(tmpCoord);                       \
        if (int_clamping_fix) {                                               \
            if (!__gen_sampler_need_rounding_fix(sampler))                    \
              tmpCoord = __gen_denormalize_coord(cl_image, tmpCoord);         \
            tmpCoord = __gen_fixup_neg_boundary(tmpCoord);                    \
            return __gen_ocl_read_image ##suffix(                             \
                     cl_image, sampler, convert_int ##n(tmpCoord), 1);        \
        }                                                                     \
      } else if (__gen_sampler_need_linear_fix(sampler))                      \
        tmpCoord = __gen_round_neg_coord(tmpCoord);                           \
    }                                                                         \
    return  __gen_ocl_read_image ##suffix(cl_image, sampler,                  \
                                          convert_float ##n (tmpCoord), 0);   \
  }

#define DECL_READ_IMAGE_NOSAMPLER(image_type, image_data_type,   \
                                  suffix, coord_type, n)                      \
  OVERLOADABLE image_data_type read_image ##suffix(read_only image_type cl_image, \
                                               coord_type coord)              \
  {                                                                           \
    coord = __gen_validate_array_index(coord, cl_image);                      \
    sampler_t defaultSampler = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_NONE \
                               | CLK_FILTER_NEAREST;                          \
    return __gen_ocl_read_image ##suffix(                                     \
             cl_image, defaultSampler, convert_float ##n (coord), 0);         \
  }

#define DECL_READ_PIXEL(image_type, image_data_type, suffix, coord_type)      \
  OVERLOADABLE image_data_type read_image ##suffix(read_write image_type cl_image, coord_type coord) \
  {                                                                           \
    return __gen_convert_pixel_ ##suffix(                                     \
             __gen_read_words(cl_image, __gen_validate_array_index(coord, cl_image)), \
             __gen_ocl_get_image_channel_data_type(cl_image),                 \
             __gen_ocl_get_image_channel_order(cl_image));                    \
  }

#define DECL_WRITE_IMAGE(access_qual, image_type, image_data_type, suffix, coord_type)   \
  OVERLOADABLE void write_image ##suffix(access_qual image_type cl_image,    \
                                         coord_type coord,                    \
                                         image_data_type color)               \
  {                                                                           \
    coord_type fixedCoord = __gen_validate_array_index(coord, cl_image);      \
    __gen_ocl_write_image ##suffix(cl_image, fixedCoord, color);              \
  }

#define DECL_IMAGE(int_clamping_fix, image_type, image_data_type, suffix, n)  \
  DECL_READ_IMAGE0(int_clamping_fix, image_type,                              \
                   image_data_type, suffix, int ##n, n)                       \
  DECL_READ_IMAGE1(int_clamping_fix, image_type,                              \
                   image_data_type, suffix, float ##n, n)                     \
  DECL_READ_IMAGE_NOSAMPLER(image_type, image_data_type, suffix, int ##n, n)  \
  DECL_WRITE_IMAGE(write_only, image_type, image_data_type, suffix, int ##n) \
  FOR_READ_WRITE(DECL_READ_PIXEL(image_type, image_data_type, suffix, int ##n)) \
  FOR_READ_WRITE(DECL_WRITE_IMAGE(read_write, image_type, image_data_type, suffix, int ##n))

// 1D
#define DECL_IMAGE_TYPE(image_type, n)                                        \
  DECL_IMAGE(GEN_FIX_INT_CLAMPING, image_type, int4, i, n)                    \
  DECL_IMAGE(GEN_FIX_INT_CLAMPING, image_type, uint4, ui, n)                  \
  DECL_IMAGE(0, image_type, float4, f, n)

DECL_IMAGE_TYPE(image1d_t, 1)
DECL_IMAGE_TYPE(image2d_t, 2)
DECL_IMAGE_TYPE(image3d_t, 4)
DECL_IMAGE_TYPE(image3d_t, 3)
DECL_IMAGE_TYPE(image2d_array_t, 4)
DECL_IMAGE_TYPE(image2d_array_t, 3)

// Depth images have one channel. Make the functions with four channels under other names
#define read_imagef __gen_read_depth
#define write_imagef __gen_write_depth
DECL_IMAGE(0, image2d_depth_t, float4, f, 2)
DECL_IMAGE(0, image2d_array_depth_t, float4, f, 4)
#undef read_imagef
#undef write_imagef

#define DECL_DEPTH_IMAGE_NOSAMPLER(read_type, write_type, n)                                 \
OVERLOADABLE float read_imagef(read_type image, int##n coord)                                \
{                                                                                            \
  return __gen_read_depth(image, coord).x;                                                   \
}                                                                                            \
OVERLOADABLE void write_imagef(write_type image, int##n coord, float depth)                  \
{                                                                                            \
  __gen_write_depth(image, coord, (float4)(depth, 0, 0, 1));                                 \
}

#define DECL_DEPTH_IMAGE(image_type, n)                                                      \
OVERLOADABLE float read_imagef(read_only image_type image, const sampler_t sampler, int##n coord) \
{                                                                                            \
  return __gen_read_depth(image, sampler, coord).x;                                          \
}                                                                                            \
OVERLOADABLE float read_imagef(read_only image_type image, const sampler_t sampler, float##n coord) \
{                                                                                            \
  return __gen_read_depth(image, sampler, coord).x;                                          \
}                                                                                            \
DECL_DEPTH_IMAGE_NOSAMPLER(read_only image_type, write_only image_type, n)                   \
FOR_READ_WRITE(DECL_DEPTH_IMAGE_NOSAMPLER(read_write image_type, read_write image_type, n))

DECL_DEPTH_IMAGE(image2d_depth_t, 2)
DECL_DEPTH_IMAGE(image2d_array_depth_t, 4)

#define DECL_READ_IMAGE1D_BUFFER_NOSAMPLER(image_type, image_data_type, \
                                  suffix, coord_type)                         \
  OVERLOADABLE image_data_type read_image ##suffix(read_only image_type cl_image,       \
                                               coord_type coord)              \
  {                                                                           \
    sampler_t defaultSampler = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_NONE \
                               | CLK_FILTER_NEAREST;                          \
    int2 effectCoord;                                                         \
    effectCoord.s0 = coord % 8192;                                            \
    effectCoord.s1 = coord / 8192;                                            \
    return __gen_ocl_read_image ##suffix(                                     \
             cl_image, defaultSampler, convert_float2(effectCoord), 0);       \
  }

#define DECL_READ_PIXEL1D_BUFFER(image_data_type, suffix)                     \
  OVERLOADABLE image_data_type read_image ##suffix(read_write image1d_buffer_t cl_image, int coord) \
  {                                                                           \
    return __gen_convert_pixel_ ##suffix(                                     \
             __gen_read_words(cl_image, (int2)(coord % 8192, coord / 8192)),  \
             __gen_ocl_get_image_channel_data_type(cl_image),                 \
             __gen_ocl_get_image_channel_order(cl_image));                    \
  }

#define DECL_WRITE_IMAGE1D_BUFFER(access_qual, image_type, image_data_type, suffix, coord_type) \
  OVERLOADABLE void write_image ##suffix(access_qual image_type cl_image,                 \
                                         coord_type coord,                    \
                                         image_data_type color)               \
  {                                                                           \
    int2 effectCoord;                                                         \
    effectCoord.s0 = coord %8192;                                             \
    effectCoord.s1 = coord / 8192;                                            \
    __gen_ocl_write_image ##suffix(cl_image, effectCoord, color);              \
  }

#define DECL_IMAGE_1DBuffer(int_clamping_fix, image_data_type, suffix)        \
  DECL_READ_IMAGE1D_BUFFER_NOSAMPLER(image1d_buffer_t, image_data_type,       \
                                     suffix, int)                             \
  DECL_WRITE_IMAGE1D_BUFFER(write_only, image1d_buffer_t, image_data_type, suffix, int) \
  FOR_READ_WRITE(DECL_READ_PIXEL1D_BUFFER(image_data_type, suffix)) \
  FOR_READ_WRITE(DECL_WRITE_IMAGE1D_BUFFER(read_write, image1d_buffer_t, image_data_type, suffix, int))

DECL_IMAGE_1DBuffer(GEN_FIX_INT_CLAMPING, int4, i)
DECL_IMAGE_1DBuffer(GEN_FIX_INT_CLAMPING, uint4, ui)
DECL_IMAGE_1DBuffer(0, float4, f)

// For 1D Array:
// fixup_1darray_coord functions are to convert 1d array coord to 2d array coord
// and the caller must set the sampler offset to 2 by using this converted coord.
// It is used to work around an image 1d array restrication which could not set
// ai in the LD message. We solve it by fake the same image as a 2D array, and
// then access it by LD message as a 3D sufface, treat the ai as the w coordinate.
INLINE_OVERLOADABLE float4 __gen_fixup_1darray_coord(float2 coord, image1d_array_t image)
{
  float4 newCoord;
  newCoord.s0 = coord.s0 < 0 ? -1 : coord.s0;
  newCoord.s1 = 0;
  newCoord.s2 = coord.s1;
  newCoord.s3 = 0;
  return newCoord;
}

INLINE_OVERLOADABLE int4 __gen_fixup_1darray_coord(int2 coord, image1d_array_t image)
{
  int4 newCoord;
  newCoord.s0 = coord.s0;
  newCoord.s1 = 0;
  newCoord.s2 = coord.s1;
  newCoord.s3 = 0;
  return newCoord;
}

// For integer coordinates
#define DECL_READ_IMAGE0_1DArray(int_clamping_fix,                            \
                                 image_data_type, suffix, coord_type)         \
  OVERLOADABLE image_data_type read_image ##suffix(image1d_array_t cl_image,  \
                                        const sampler_t sampler,              \
                                        coord_type coord)                     \
  {                                                                           \
    coord = __gen_validate_array_index(coord, cl_image);                      \
    if (int_clamping_fix && __gen_sampler_need_fix(sampler)) {                \
      int4 newCoord = __gen_fixup_1darray_coord(coord, cl_image);             \
      return __gen_ocl_read_image ##suffix(cl_image, sampler, newCoord, 2);   \
    }                                                                         \
    return  __gen_ocl_read_image ##suffix(cl_image, sampler,                  \
                                          convert_float2 (coord), 0);         \
  }

// For float coordiates
#define DECL_READ_IMAGE1_1DArray(int_clamping_fix, image_data_type,           \
                                 suffix, coord_type)                          \
  OVERLOADABLE image_data_type read_image ##suffix(image1d_array_t cl_image,  \
                                        const sampler_t sampler,              \
                                        coord_type coord)                     \
  {                                                                           \
    coord_type tmpCoord = __gen_validate_array_index(coord, cl_image);        \
    if (GEN_FIX_FLOAT_ROUNDING | int_clamping_fix) {                          \
      if (__gen_sampler_need_fix(sampler)) {                                  \
        if (GEN_FIX_FLOAT_ROUNDING &&                                         \
            __gen_sampler_need_rounding_fix(sampler))                         \
          tmpCoord = __gen_fixup_float_coord(tmpCoord);                       \
        if (int_clamping_fix) {                                               \
            if (!__gen_sampler_need_rounding_fix(sampler))                    \
              tmpCoord = __gen_denormalize_coord(cl_image, tmpCoord);         \
            float4 newCoord = __gen_fixup_1darray_coord(tmpCoord, cl_image);  \
            return __gen_ocl_read_image ##suffix(                             \
                     cl_image, sampler, convert_int4(newCoord), 2);         \
        }                                                                     \
      } else if (__gen_sampler_need_linear_fix(sampler))                      \
        tmpCoord = __gen_round_neg_coord(tmpCoord);                           \
    }                                                                         \
    return  __gen_ocl_read_image ##suffix(cl_image, sampler,                \
                                          convert_float2 (tmpCoord), 0);      \
  }

#define DECL_IMAGE_1DArray(int_clamping_fix, image_data_type, suffix)         \
  DECL_READ_IMAGE0_1DArray(int_clamping_fix, image_data_type, suffix, int2)   \
  DECL_READ_IMAGE1_1DArray(int_clamping_fix, image_data_type,                 \
                           suffix, float2)                                    \
  DECL_READ_IMAGE_NOSAMPLER(image1d_array_t, image_data_type, suffix, int2, 2) \
  DECL_WRITE_IMAGE(write_only, image1d_array_t, image_data_type, suffix, int2) \
  FOR_READ_WRITE(DECL_READ_PIXEL(image1d_array_t, image_data_type, suffix, int2)) \
  FOR_READ_WRITE(DECL_WRITE_IMAGE(read_write, image1d_array_t, image_data_type, suffix, int2))

DECL_IMAGE_1DArray(GEN_FIX_INT_CLAMPING, int4, i)
DECL_IMAGE_1DArray(GEN_FIX_INT_CLAMPING, uint4, ui)
DECL_IMAGE_1DArray(0, float4, f)

///////////////////////////////////////////////////////////////////////////////
// Built-in Image Query Functions
///////////////////////////////////////////////////////////////////////////////
#define DECL_IMAGE_INFO_COMMON(image_type)                                    \
  OVERLOADABLE  int get_image_channel_data_type(image_type image)             \
  {                                                                           \
    return __gen_ocl_get_image_channel_data_type(image);                      \
  }                                                                           \
  OVERLOADABLE  int get_image_channel_order(image_type image)                 \
  {                                                                           \
    return __gen_ocl_get_image_channel_order(image);                          \
  }                                                                           \
  OVERLOADABLE int get_image_width(image_type image)                          \
  {                                                                           \
    return __gen_ocl_get_image_width(image);                                  \
  }

// 2D extra Info
#define DECL_IMAGE_INFO_2D(image_type)                                        \
  OVERLOADABLE int get_image_height(image_type image)                         \
  {                                                                           \
    return __gen_ocl_get_image_height(image);                                 \
  }                                                                           \
  OVERLOADABLE int2 get_image_dim(image_type image)                           \
  {                                                                           \
    return (int2){get_image_width(image), get_image_height(image)};           \
  }
#define DECL_IMAGE_INFO_2D_ARRAY(image_type)                                  \
  DECL_IMAGE_INFO_2D(image_type)                                              \
  OVERLOADABLE size_t get_image_array_size(image_type image)                  \
  {                                                                           \
    return __gen_ocl_get_image_depth(image);                                  \
  }

#define DECL_IMAGE_INFO_3D(image_type)                                        \
  OVERLOADABLE int get_image_height(image_type image)                         \
  {                                                                           \
    return __gen_ocl_get_image_height(image);                                 \
  }                                                                           \
  OVERLOADABLE int get_image_depth(image_type image)                          \
  {                                                                           \
    return __gen_ocl_get_image_depth(image);                                  \
  }                                                                           \
  OVERLOADABLE int4 get_image_dim(image_type image)                           \
  {                                                                           \
    return (int4)(get_image_width(image), get_image_height(image), get_image_depth(image), 0); \
  }
#define DECL_IMAGE_INFO_1D_ARRAY(image_type)                                  \
  OVERLOADABLE size_t get_image_array_size(image_type image)                  \
  {                                                                           \
    return __gen_ocl_get_image_depth(image);                                  \
  }

#define DECL_IMAGE_INFO(access_qual) \
  DECL_IMAGE_INFO_COMMON(access_qual image1d_t) \
  DECL_IMAGE_INFO_COMMON(access_qual image1d_buffer_t) \
  DECL_IMAGE_INFO_COMMON(access_qual image1d_array_t) \
  DECL_IMAGE_INFO_COMMON(access_qual image2d_t) \
  DECL_IMAGE_INFO_COMMON(access_qual image2d_array_t) \
  DECL_IMAGE_INFO_COMMON(access_qual image3d_t) \
  DECL_IMAGE_INFO_COMMON(access_qual image2d_depth_t) \
  DECL_IMAGE_INFO_COMMON(access_qual image2d_array_depth_t) \
  DECL_IMAGE_INFO_1D_ARRAY(access_qual image1d_array_t) \
  DECL_IMAGE_INFO_2D(access_qual image2d_t) \
  DECL_IMAGE_INFO_2D(access_qual image2d_depth_t) \
  DECL_IMAGE_INFO_2D_ARRAY(access_qual image2d_array_t) \
  DECL_IMAGE_INFO_2D_ARRAY(access_qual image2d_array_depth_t) \
  DECL_IMAGE_INFO_3D(access_qual image3d_t)
DECL_IMAGE_INFO(read_only)
DECL_IMAGE_INFO(write_only)
FOR_READ_WRITE(DECL_IMAGE_INFO(read_write))

// half: the same with the functions for float
#define DECL_READ_HALF(image_type, coord_type) \
  OVERLOADABLE half4 read_imageh(image_type image, coord_type coord) { \
    return convert_half4(read_imagef(image, coord)); \
  }
#define DECL_WRITE_HALF(image_type, coord_type) \
  OVERLOADABLE void write_imageh(image_type image, coord_type coord, half4 color) { \
    write_imagef(image, coord, convert_float4(color)); \
  }
#define DECL_SAMPLE_HALF(image_type, coord_type) \
  OVERLOADABLE half4 read_imageh(image_type image, const sampler_t sampler, coord_type coord) { \
    return convert_half4(read_imagef(image, sampler, coord)); \
  }
#define DECL_PIXEL_HALF(image_type, n) \
  DECL_READ_HALF(read_only image_type, int##n) \
  DECL_WRITE_HALF(write_only image_type, int##n) \
  FOR_READ_WRITE(DECL_READ_HALF(read_write image_type, int##n)) \
  FOR_READ_WRITE(DECL_WRITE_HALF(read_write image_type, int##n))
#define DECL_IMAGE_HALF(image_type, n) \
  DECL_PIXEL_HALF(image_type, n) \
  DECL_SAMPLE_HALF(read_only image_type, int##n) \
  DECL_SAMPLE_HALF(read_only image_type, float##n)
DECL_PIXEL_HALF(image1d_buffer_t, )
DECL_IMAGE_HALF(image1d_t, )
DECL_IMAGE_HALF(image1d_array_t, 2)
DECL_IMAGE_HALF(image2d_t, 2)
DECL_IMAGE_HALF(image2d_array_t, 3)
DECL_IMAGE_HALF(image2d_array_t, 4)
DECL_IMAGE_HALF(image3d_t, 3)
DECL_IMAGE_HALF(image3d_t, 4)
