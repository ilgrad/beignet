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
 * The operations with double that the hardware does not have. The compiler calls
 * these functions for / % and for the builtins, see llvm_double.cpp.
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

/* a / b correctly rounded for numbers in [1, 2), r = 1 / b. The first quotient
 * can be wrong by more than one unit, the second one can not. Then the exact rest
 * leads to the right result (Markstein). */
INLINE double divide(double a, double b, double r) {
  double q = a * r;
  q = __builtin_fma(__builtin_fma(-b, q, a), r, q);
  return __builtin_fma(__builtin_fma(-b, q, a), r, q);
}

double __gen_ocl_div_f64(double a, double b) {
  const ulong sign = (BITS(a) ^ BITS(b)) & SIGN;
  int ea = (HIGH(a) >> 20) & 0x7ff, eb = (HIGH(b) >> 20) & 0x7ff;
  int e = ea - eb;
  const ulong fraction = 0x000fffffffffffffUL, one = 0x3ff0000000000000UL;
  if (ea - 1u < 2046 && eb - 1u < 2046 && e >= -1021 && e <= 1022 && (BITS(b) & fraction) != fraction) {
    const double m = as_double((BITS(b) & fraction) | one);
    const double q = divide(as_double((BITS(a) & fraction) | one), m, reciprocal(m));
    return as_double((BITS(q) + ((ulong)(uint)e << 52)) | sign);
  }
  const ulong ma = BITS(a) & ~SIGN, mb = BITS(b) & ~SIGN;
  if (ma > INF || mb > INF || (ma == mb && (ma == 0 || ma == INF))) return __builtin_nan("");
  if (ma == INF || mb == 0) return as_double(sign | INF);
  if (mb == INF || ma == 0) return as_double(sign);
  a = mantissa(a, &ea);
  b = mantissa(b, &eb);
  e = ea - eb;
  const double q = divide(a, b, b == 0x1.fffffffffffffp0 ? 0x1.0000000000001p-1 : reciprocal(b));
  double r = scale(q, e);
  if (e < -1021 && e > -1077) {
    // r is subnormal and was rounded twice. That is wrong if q was rounded to
    // the middle between two results. Then the exact rest knows better.
    const double back = scale(r, -e);
    if (__builtin_fabs(q - back) == scale(0.5, -1074 - e)) {
      const double rest = __builtin_fma(-b, back, a), middle = scale(0.5, -1074 - e) * b;
      if (rest > middle) r = as_double(BITS(r) + 1);
      if (rest < -middle) r = as_double(BITS(r) - 1);
    }
  }
  return as_double(BITS(r) | sign);
}

double __gen_ocl_sqrt_f64(double x) {
  if (!(x > 0) || BITS(x) == INF) return x == 0 || x > 0 ? x : __builtin_nan("");
  int e;
  double m = mantissa(x, &e);
  if (e & 1) m *= 2;
  double h = __builtin_sqrtf(1.0f / (float)m); // 1 / sqrt(m), then half of it
  double s = m * h;
  h *= 0.5;
  double r = __builtin_fma(-s, h, 0.5);
  s = __builtin_fma(s, r, s);
  h = __builtin_fma(h, r, h);
  r = __builtin_fma(-s, h, 0.5);
  h = __builtin_fma(h, r, h);
  // The exact rest decides, like in divide()
  s = __builtin_fma(__builtin_fma(-s, s, m), h, s);
  s = __builtin_fma(__builtin_fma(-s, s, m), h, s);
  return as_double(BITS(s) + ((ulong)(e >> 1) << 52));
}

/* Numbers from 2^52 have no fraction. Below, the sum with 2^52 is rounded to an integer. */
double __gen_ocl_rint_f64(double x) {
  const double a = __builtin_fabs(x);
  return a < 0x1p52 ? __builtin_copysign((a + 0x1p52) - 0x1p52, x) : x;
}
double __gen_ocl_trunc_f64(double x) {
  const double a = __builtin_fabs(x);
  if (!(a < 0x1p52)) return x;
  const double r = (a + 0x1p52) - 0x1p52;
  return __builtin_copysign(r > a ? r - 1 : r, x);
}
double __gen_ocl_floor_f64(double x) {
  if (!(__builtin_fabs(x) < 0x1p52)) return x;
  const double r = __gen_ocl_rint_f64(x);
  return r > x ? r - 1 : r;
}
double __gen_ocl_ceil_f64(double x) {
  if (!(__builtin_fabs(x) < 0x1p52)) return x;
  const double r = __gen_ocl_rint_f64(x);
  return __builtin_copysign(r < x ? r + 1 : r, x);
}
double __gen_ocl_round_f64(double x) { // away from zero in the middle
  const double a = __builtin_fabs(x);
  if (!(a < 0x1p52)) return x;
  const double r = (a + 0x1p52) - 0x1p52;
  return __builtin_copysign(r - a == -0.5 ? r + 1 : r, x);
}

/* The rest of |x| / |y| and the lowest bits of the quotient, both exact */
INLINE double rest(double x, double y, uint *quotient) {
  int ex, ey;
  mantissa(x, &ex);
  const double m = mantissa(y, &ey), r = reciprocal(m);
  uint q = 0;
  int step = ex - ey;
  while (step >= 0) {
    // Subtract a multiple of y * 2^step. It has 50 bits at most, so it is exact.
    step = step > 48 ? step - 48 : 0;
    // both in the range where nothing is lost
    const double unit = scale(y, step), part = __gen_ocl_trunc_f64(scale(x, -ey - step) * r);
    x = __builtin_fma(-part, unit, x);
    q = step > 31 ? 0 : q + ((uint)(ulong)part << step);
    // The estimate is wrong by one at most
    if (x < 0) { x += unit; q -= step > 31 ? 0 : 1u << step; }
    if (x >= unit) { x -= unit; q += step > 31 ? 0 : 1u << step; }
    if (step == 0) break;
  }
  *quotient = q;
  return x;
}

double __gen_ocl_rem_f64(double x, double y) {
  const double a = __builtin_fabs(x), b = __builtin_fabs(y);
  if (!(a < __builtin_inf()) || !(b > 0)) return __builtin_nan("");
  if (a < b || a == 0) return x;
  uint q;
  return __builtin_copysign(rest(a, b, &q), x);
}
