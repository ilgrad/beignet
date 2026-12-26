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
#ifndef __OCL_MATH_DOUBLE_H__
#define __OCL_MATH_DOUBLE_H__

#include "ocl_types.h"

/* The functions for double, in the order of ocl_math_double.cl. script/gen_vector.py
 * adds the ones for vectors to ocl_math_common, ocl_math and ocl_common. */
#define DEF(NAME) OVERLOADABLE double NAME(double x);
DEF(exp) DEF(exp10) DEF(exp2) DEF(expm1) DEF(sinh) DEF(cosh) DEF(tanh)
DEF(log) DEF(log2) DEF(log10) DEF(log1p) DEF(asinh) DEF(acosh) DEF(atanh)
DEF(cbrt) DEF(sqrt) DEF(rsqrt)
DEF(sin) DEF(cos) DEF(tan) DEF(sinpi) DEF(cospi) DEF(tanpi)
DEF(atan) DEF(atanpi) DEF(asin) DEF(asinpi) DEF(acos) DEF(acospi)
DEF(erf) DEF(erfc) DEF(tgamma) DEF(lgamma)
DEF(fabs) DEF(rint) DEF(trunc) DEF(floor) DEF(ceil) DEF(round) DEF(logb)
#undef DEF

#define DEF(NAME) OVERLOADABLE double NAME(double x, double y);
DEF(powr) DEF(pow) DEF(hypot) DEF(atan2) DEF(atan2pi)
DEF(copysign) DEF(fmin) DEF(fmax) DEF(fdim) DEF(maxmag) DEF(minmag)
DEF(fmod) DEF(nextafter) DEF(remainder)
#undef DEF

OVERLOADABLE double pown(double x, int n);
OVERLOADABLE double rootn(double x, int n);
OVERLOADABLE double ldexp(double x, int n);
OVERLOADABLE double fma(double a, double b, double c);
OVERLOADABLE double mad(double a, double b, double c);
OVERLOADABLE double nan(ulong code);
OVERLOADABLE int ilogb(double x);

#define DEF(SPACE) \
  OVERLOADABLE double lgamma_r(double x, SPACE int *sign); \
  OVERLOADABLE double sincos(double x, SPACE double *cosval); \
  OVERLOADABLE double frexp(double x, SPACE int *exponent); \
  OVERLOADABLE double modf(double x, SPACE double *integer); \
  OVERLOADABLE double fract(double x, SPACE double *integer); \
  OVERLOADABLE double remquo(double x, double y, SPACE int *quotient);
DEF(global)
DEF(local)
DEF(private)
#undef DEF

/* Common functions */
OVERLOADABLE double step(double edge, double x);
OVERLOADABLE double max(double a, double b);
OVERLOADABLE double min(double a, double b);
OVERLOADABLE double mix(double x, double y, double a);
OVERLOADABLE double clamp(double v, double l, double u);
OVERLOADABLE double degrees(double radians);
OVERLOADABLE double radians(double degrees);
OVERLOADABLE double smoothstep(double e0, double e1, double x);
OVERLOADABLE double sign(double x);

/* Geometric functions */
#define DEF(TYPE) \
  OVERLOADABLE double dot(TYPE x, TYPE y); \
  OVERLOADABLE double length(TYPE x); \
  OVERLOADABLE double distance(TYPE x, TYPE y); \
  OVERLOADABLE TYPE normalize(TYPE x);
DEF(double)
DEF(double2)
DEF(double3)
DEF(double4)
#undef DEF
OVERLOADABLE double3 cross(double3 x, double3 y);
OVERLOADABLE double4 cross(double4 x, double4 y);

#endif
