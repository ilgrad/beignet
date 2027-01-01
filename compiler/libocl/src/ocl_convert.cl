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
#include "ocl_as.h"
#include "ocl_convert.h"
#include "ocl_float.h"
#include "ocl_half.h"
#include "ocl_integer.h"

CONST float __gen_ocl_rndz(float x) __asm("llvm.trunc" ".f32");
CONST float __gen_ocl_rnde(float x) __asm("llvm.rint" ".f32");
CONST float __gen_ocl_rndu(float x) __asm("llvm.ceil" ".f32");
CONST float __gen_ocl_rndd(float x) __asm("llvm.floor" ".f32");

double __gen_ocl_trunc_f64(double);
double __gen_ocl_rint_f64(double);
double __gen_ocl_ceil_f64(double);
double __gen_ocl_floor_f64(double);
#define __gen_ocl_rndz_f64 __gen_ocl_trunc_f64
#define __gen_ocl_rnde_f64 __gen_ocl_rint_f64
#define __gen_ocl_rndu_f64 __gen_ocl_ceil_f64
#define __gen_ocl_rndd_f64 __gen_ocl_floor_f64

/* The conversion of the GPU gives the nearest float. If that is on the wrong side
 * of x, the float next to it is the result: its bits are the next integer. The
 * nearest float may be 2^63 or 2^64, which do not fit into the integer type: from
 * LIMIT on it is. */
#define DEF(TO, BITS, TYPE, WIDE, LIMIT) \
  OVERLOADABLE TO __convert_##TO##_rtz(TYPE x) { \
    TO f = x; \
    WIDE back = f; \
    return x >= LIMIT || (x > 0 ? back > x : back < x) ? as_##TO(as_##BITS(f) - 1) : f; \
  } \
  OVERLOADABLE TO __convert_##TO##_rtp(TYPE x) { \
    TO f = x; \
    WIDE back = f; \
    return x < LIMIT && back < x ? as_##TO(as_##BITS(f) + (x > 0 ? 1 : -1)) : f; \
  } \
  OVERLOADABLE TO __convert_##TO##_rtn(TYPE x) { \
    TO f = x; \
    WIDE back = f; \
    return x >= LIMIT || back > x ? as_##TO(as_##BITS(f) - (x > 0 ? 1 : -1)) : f; \
  }
DEF(float, uint, int, long, 0x7fffffc0)
DEF(float, uint, uint, ulong, 0xffffff80)
DEF(float, uint, long, long, 0x7fffffc000000000)
DEF(float, uint, ulong, ulong, 0xffffff8000000000)
DEF(double, ulong, long, long, 0x7ffffffffffffe00)
DEF(double, ulong, ulong, ulong, 0xfffffffffffffc00)
#undef DEF

/* From double. The smallest numbers become 0 at first. A comparison of float can
 * not tell them from 0. */
OVERLOADABLE float __convert_float_rtp(double x) {
  const float f = x;
  const uint bits = as_uint(f);
  return f < x ? as_float(bits << 1 == 0 ? 1 : bits + (x > 0 ? 1 : -1)) : f;
}
OVERLOADABLE float __convert_float_rtn(double x) { return -__convert_float_rtp(-x); }
OVERLOADABLE float __convert_float_rtz(double x) {
  const float f = x;
  return __builtin_fabs((double)f) > __builtin_fabs(x) ? as_float(as_uint(f) - 1) : f;
}

#define DEF(ROUND) \
  OVERLOADABLE half __convert_half_##ROUND(float x) { return as_half(half_##ROUND(x)); } \
  OVERLOADABLE half __convert_half_##ROUND(double x) { return as_half(half_##ROUND(x)); }
DEF(rtz)
DEF(rtp)
DEF(rtn)
#undef DEF
