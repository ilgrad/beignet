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
#include "ocl_integer.h"

CONST float __gen_ocl_rndz(float x) __asm("llvm.trunc" ".f32");
CONST float __gen_ocl_rnde(float x) __asm("llvm.rint" ".f32");
CONST float __gen_ocl_rndu(float x) __asm("llvm.ceil" ".f32");
CONST float __gen_ocl_rndd(float x) __asm("llvm.floor" ".f32");

/* The conversion of the GPU gives the nearest float. If that is on the wrong side
 * of x, the float next to it is the result: its bits are the next integer. The
 * nearest float may be 2^63 or 2^64, which do not fit into the integer type: from
 * LIMIT on it is. */
#define DEF(TYPE, WIDE, LIMIT) \
  OVERLOADABLE float __convert_float_rtz(TYPE x) { \
    float f = x; \
    WIDE back = f; \
    return x >= LIMIT || (x > 0 ? back > x : back < x) ? as_float(as_uint(f) - 1) : f; \
  } \
  OVERLOADABLE float __convert_float_rtp(TYPE x) { \
    float f = x; \
    WIDE back = f; \
    return x < LIMIT && back < x ? as_float(as_uint(f) + (x > 0 ? 1 : -1)) : f; \
  } \
  OVERLOADABLE float __convert_float_rtn(TYPE x) { \
    float f = x; \
    WIDE back = f; \
    return x >= LIMIT || back > x ? as_float(as_uint(f) - (x > 0 ? 1 : -1)) : f; \
  }
DEF(int, long, 0x7fffffc0)
DEF(uint, ulong, 0xffffff80)
DEF(long, long, 0x7fffffc000000000)
DEF(ulong, ulong, 0xffffff8000000000)
#undef DEF
