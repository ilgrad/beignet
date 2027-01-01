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

/* float and double to the bits of a half, with all directions of rounding */
#include "ocl_as.h"
#include "ocl_relational.h"

CONST float __gen_ocl_f16to32(short h);
CONST short __gen_ocl_f32to16(float f);

INLINE_OVERLOADABLE short half_rte(float f) { return __gen_ocl_f32to16(f); }

/* If the nearest number is on the wrong side, the next one is the result */
INLINE_OVERLOADABLE short half_rtp(float f) {
  const short s = half_rte(f);
  return f > __gen_ocl_f16to32(s) ? s - signbit(f) * 2 + 1 : s;
}
INLINE_OVERLOADABLE short half_rtn(float f) {
  const short s = half_rte(f);
  return __gen_ocl_f16to32(s) > f ? s + signbit(f) * 2 - 1 : s;
}
INLINE_OVERLOADABLE short half_rtz(float f) { return signbit(f) ? half_rtp(f) : half_rtn(f); }

/* A float from which a half can be made as if it was made from x: not the nearest
 * one, but if x is between two of them the odd one. It is never in the middle
 * between two halves then. It is not subnormal: the comparisons above take that for 0. */
INLINE float round_to_odd(double x) {
  if (x != 0 && __builtin_fabs(x) < 0x1p-100f) return x > 0 ? 0x1p-100f : -0x1p-100f;
  const float f = (float)x;
  const double d = f;
  const uint bits = as_uint(f), toward_zero = bits - (x < 0 ? d < x : d > x);
  return x == d || x != x ? f : as_float(toward_zero | 1);
}
#define DEF(NAME) \
  INLINE_OVERLOADABLE short NAME(double x) { return NAME(round_to_odd(x)); }
DEF(half_rte)
DEF(half_rtp)
DEF(half_rtn)
DEF(half_rtz)
#undef DEF
