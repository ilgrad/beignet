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

/* The functions for half. The ones for float are far more exact than a half, so nearly always their result gives the
 * nearest half. */
#include "ocl_math_half.h"
#include "ocl_as.h"
#include "ocl_common.h"
#include "ocl_convert.h"
#include "ocl_geometric.h"
#include "ocl_math.h"

#define DEF(NAME) \
  OVERLOADABLE half NAME(half x) { return (half)NAME((float)x); }
DEF(acos) DEF(acosh) DEF(acospi) DEF(asin) DEF(asinh) DEF(asinpi) DEF(atan) DEF(atanh) DEF(atanpi) DEF(cbrt)
DEF(ceil) DEF(cos) DEF(cosh) DEF(cospi) DEF(erf) DEF(erfc) DEF(exp) DEF(exp2) DEF(exp10) DEF(expm1) DEF(fabs)
DEF(floor) DEF(lgamma) DEF(log) DEF(log2) DEF(log10) DEF(log1p) DEF(logb) DEF(rint) DEF(round) DEF(rsqrt) DEF(sin)
DEF(sinh) DEF(sinpi) DEF(tan) DEF(tanh) DEF(tanpi) DEF(tgamma) DEF(trunc) DEF(degrees) DEF(radians)
DEF(sign)
#undef DEF
#define DEF(NAME) \
  OVERLOADABLE half NAME(half x, half y) { return (half)NAME((float)x, (float)y); }
DEF(atan2) DEF(atan2pi) DEF(fdim) DEF(fmax) DEF(fmin) DEF(fmod) DEF(hypot) DEF(maxmag) DEF(minmag)
DEF(pow) DEF(powr) DEF(remainder) DEF(step) DEF(max) DEF(min)
#undef DEF
#define DEF(NAME) \
  OVERLOADABLE half NAME(half x, half y, half z) { return (half)NAME((float)x, (float)y, (float)z); }
DEF(mad) DEF(mix) DEF(clamp) DEF(smoothstep)
#undef DEF
#define DEF(NAME) \
  OVERLOADABLE half NAME(half x, int n) { return (half)NAME((float)x, n); }
DEF(ldexp) DEF(pown) DEF(rootn)
#undef DEF

/* llvm_half.cpp rounds these only once */
CONST half __gen_ocl_fma_f16(half x, half y, half z) __asm("llvm.fma" ".f16");
CONST half __gen_ocl_sqrt_f16(half x) __asm("llvm.sqrt" ".f16");
OVERLOADABLE half fma(half x, half y, half z) { return __gen_ocl_fma_f16(x, y, z); }

OVERLOADABLE half sqrt(half x) { return __gen_ocl_sqrt_f16(x); }

OVERLOADABLE half copysign(half x, half y) {
  return as_half((ushort)((as_ushort(x) & 0x7fff) | (as_ushort(y) & 0x8000)));
}
OVERLOADABLE half nan(ushort code) { return as_half((ushort)(0x7e00 | (code & 0x1ff))); }
OVERLOADABLE int ilogb(half x) { return ilogb((float)x); }
OVERLOADABLE half nextafter(half x, half y) {
  const float a = x, b = y;
  if (a != a || b != b) return as_half((ushort)0x7e00);
  if (a == b) return y;
  if (a == 0) return as_half((ushort)(b > 0 ? 1 : 0x8001));
  return as_half((ushort)(as_ushort(x) + ((a < b) == (a > 0) ? 1 : -1)));
}

#define DEF(SPACE) \
  OVERLOADABLE half lgamma_r(half x, SPACE int *sign) { return (half)lgamma_r((float)x, sign); } \
  OVERLOADABLE half frexp(half x, SPACE int *exponent) { return (half)frexp((float)x, exponent); } \
  OVERLOADABLE half remquo(half x, half y, SPACE int *quotient) { \
    return (half)remquo((float)x, (float)y, quotient); \
  } \
  OVERLOADABLE half sincos(half x, SPACE half *cosval) { \
    *cosval = cos(x); \
    return sin(x); \
  } \
  OVERLOADABLE half modf(half x, SPACE half *integer) { \
    private float i; \
    const float r = modf((float)x, &i); \
    *integer = (half)i; \
    return (half)r; \
  } \
  OVERLOADABLE half fract(half x, SPACE half *integer) { \
    private float i; \
    const float r = fract((float)x, &i); \
    *integer = (half)i; \
    return (half)(r > 0x1.ffcp-1f ? 0x1.ffcp-1f : r); \
  }
DEF(global)
DEF(local)
DEF(private)
#undef DEF

#define DEF(N) \
  OVERLOADABLE half dot(half##N x, half##N y) { return (half)dot(convert_float##N(x), convert_float##N(y)); } \
  OVERLOADABLE half length(half##N x) { return (half)length(convert_float##N(x)); } \
  OVERLOADABLE half distance(half##N x, half##N y) { \
    return (half)distance(convert_float##N(x), convert_float##N(y)); \
  } \
  OVERLOADABLE half##N normalize(half##N x) { return convert_half##N(normalize(convert_float##N(x))); }
DEF()
DEF(2)
DEF(3)
DEF(4)
#undef DEF
OVERLOADABLE half3 cross(half3 x, half3 y) { return convert_half3(cross(convert_float3(x), convert_float3(y))); }
OVERLOADABLE half4 cross(half4 x, half4 y) { return convert_half4(cross(convert_float4(x), convert_float4(y))); }
