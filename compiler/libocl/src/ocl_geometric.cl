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
#include "ocl_geometric.h"
#include "ocl_common.h"
#include "ocl_relational.h"
#include "ocl_math.h"
#include "ocl_float.h"
#include "ocl_printf.h"
#include "ocl_workitem.h"

CONST float __gen_ocl_fabs(float x) __asm("llvm.fabs" ".f32");

OVERLOADABLE float dot(float p0, float p1) {
  return p0 * p1;
}
OVERLOADABLE float dot(float2 p0, float2 p1) {
  return p0.x * p1.x + p0.y * p1.y;
}
OVERLOADABLE float dot(float3 p0, float3 p1) {
  return p0.x * p1.x + p0.y * p1.y + p0.z * p1.z;
}
OVERLOADABLE float dot(float4 p0, float4 p1) {
  return p0.x * p1.x + p0.y * p1.y + p0.z * p1.z + p0.w * p1.w;
}
OVERLOADABLE float length(float x) { return __gen_ocl_fabs(x); }

INLINE_OVERLOADABLE float largest(float2 x) { return max(__gen_ocl_fabs(x.x), __gen_ocl_fabs(x.y)); }
INLINE_OVERLOADABLE float largest(float3 x) { return max(largest(x.xy), __gen_ocl_fabs(x.z)); }
INLINE_OVERLOADABLE float largest(float4 x) { return max(largest(x.xy), largest(x.zw)); }

/* Squares that are neither too large nor too small, so nothing was lost; also false for NaN */
INLINE bool isExact(float square) { return square >= 0x1p-80f && square <= 0x1p120f; }

#define DEF(TYPE) \
  OVERLOADABLE float length(TYPE x) { \
    float square = dot(x, x), scale = 1; \
    if (!isExact(square)) { \
      /* The power of two below the largest part, within the powers whose inverse is one too */ \
      scale = as_float(as_uint(clamp(largest(x), 0x1p-126f, 0x1p126f)) & 0x7f800000); \
      x *= as_float(0x7f000000 - as_uint(scale)); \
      square = dot(x, x); \
    } \
    return scale * sqrt(square); \
  }
DEF(float2)
DEF(float3)
DEF(float4)
#undef DEF
OVERLOADABLE float distance(float x, float y) { return length(x-y); }
OVERLOADABLE float distance(float2 x, float2 y) { return length(x-y); }
OVERLOADABLE float distance(float3 x, float3 y) { return length(x-y); }
OVERLOADABLE float distance(float4 x, float4 y) { return length(x-y); }
OVERLOADABLE float normalize(float x) {
  float m = length(x);
  m = m == 0.0f ? 1.0f : m;
  return x / m;
}

/* If a part is infinite, the others do not matter: it counts as 1 or -1. */
#define DEF(TYPE) \
  OVERLOADABLE TYPE normalize(TYPE x) { \
    float square = dot(x, x); \
    if (!isExact(square)) { \
      const float m = largest(x); \
      x = isinf(m) ? select(0 * x, copysign((TYPE)1, x), isinf(x)) : x / (m == 0 ? 1 : m); \
      square = m == 0 ? 1 : dot(x, x); \
    } \
    return x * rsqrt(square); \
  }
DEF(float2)
DEF(float3)
DEF(float4)
#undef DEF

OVERLOADABLE float fast_length(float x) { return __gen_ocl_fabs(x); }
OVERLOADABLE float fast_length(float2 x) { return sqrt(dot(x,x)); }
OVERLOADABLE float fast_length(float3 x) { return sqrt(dot(x,x)); }
OVERLOADABLE float fast_length(float4 x) { return sqrt(dot(x,x)); }
OVERLOADABLE float fast_distance(float x, float y) { return fast_length(x-y); }
OVERLOADABLE float fast_distance(float2 x, float2 y) { return fast_length(x-y); }
OVERLOADABLE float fast_distance(float3 x, float3 y) { return fast_length(x-y); }
OVERLOADABLE float fast_distance(float4 x, float4 y) { return fast_length(x-y); }
OVERLOADABLE float fast_normalize(float x) { return x > 0 ? 1.f : (x < 0 ? -1.f : 0.f); }
#define DEF(TYPE) \
  OVERLOADABLE TYPE fast_normalize(TYPE x) { \
    const float square = dot(x, x); \
    return square == 0 ? x : x * rsqrt(square); \
  }
DEF(float2)
DEF(float3)
DEF(float4)
#undef DEF

OVERLOADABLE float3 cross(float3 v0, float3 v1) {
   return v0.yzx*v1.zxy-v0.zxy*v1.yzx;
}
OVERLOADABLE float4 cross(float4 v0, float4 v1) {
   return (float4)(v0.yzx*v1.zxy-v0.zxy*v1.yzx, 0.f);
}
