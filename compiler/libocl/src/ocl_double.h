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

/**
 * The parts of a double, for ocl_double.cl and ocl_math_double.cl
 */
#include "ocl.h"

#define SIGN 0x8000000000000000UL
#define INF 0x7ff0000000000000UL
#define BITS(x) as_ulong(x)
#define HIGH(x) ((uint)(as_ulong(x) >> 32))

/* 2^e with -1022 <= e <= 1023 */
INLINE double power2(int e) { return as_double((ulong)(uint)(e + 1023) << 52); }

/* x * 2^e, one rounding. The first two products are exact if the last one is subnormal. */
INLINE double scale(double x, int e) {
  e = e < -2100 ? -2100 : e > 2100 ? 2100 : e;
  const int part = e / 3;
  if (e < -1022 || e > 1023) return x * power2(part) * power2(part) * power2(e - 2 * part);
  return x * power2(e);
}

/* The mantissa in [1, 2) of a number that is neither 0 nor infinite nor NaN */
INLINE double mantissa(double x, int *exponent) {
  int e = (HIGH(x) >> 20) & 0x7ff;
  if (e == 0) { // subnormal
    x *= 0x1p54;
    e = (int)((HIGH(x) >> 20) & 0x7ff) - 54;
  }
  *exponent = e - 1023;
  return as_double((BITS(x) & 0x000fffffffffffffUL) | 0x3ff0000000000000UL);
}

/* 1 / b correctly rounded, 1 <= b < 2, except for the largest b */
INLINE double reciprocal(double b) {
  double r = 1.0f / (float)b;
  r = __builtin_fma(__builtin_fma(-b, r, 1.0), r, r);
  r = __builtin_fma(__builtin_fma(-b, r, 1.0), r, r);
  return __builtin_fma(__builtin_fma(-b, r, 1.0), r, r);
}

double __gen_ocl_rest_f64(double x, double y, uint *quotient);
