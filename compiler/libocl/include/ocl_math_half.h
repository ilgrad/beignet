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
#ifndef __OCL_MATH_HALF_H__
#define __OCL_MATH_HALF_H__

#include "ocl_types.h"

/* The functions for half, in the order of ocl_math_half.cl. script/gen_vector.py makes the ones for vectors */
#define DEF(NAME) OVERLOADABLE half NAME(half x)
DEF(acos);
DEF(acosh);
DEF(acospi);
DEF(asin);
DEF(asinh);
DEF(asinpi);
DEF(atan);
DEF(atanh);
DEF(atanpi);
DEF(cbrt);
DEF(ceil);
DEF(cos);
DEF(cosh);
DEF(cospi);
DEF(erf);
DEF(erfc);
DEF(exp);
DEF(exp2);
DEF(exp10);
DEF(expm1);
DEF(fabs);
DEF(floor);
DEF(lgamma);
DEF(log);
DEF(log2);
DEF(log10);
DEF(log1p);
DEF(logb);
DEF(rint);
DEF(round);
DEF(rsqrt);
DEF(sin);
DEF(sinh);
DEF(sinpi);
DEF(sqrt);
DEF(tan);
DEF(tanh);
DEF(tanpi);
DEF(tgamma);
DEF(trunc);
DEF(degrees);
DEF(radians);
DEF(sign);
#undef DEF
#define DEF(NAME) OVERLOADABLE half NAME(half x, half y)
DEF(atan2);
DEF(atan2pi);
DEF(copysign);
DEF(fdim);
DEF(fmax);
DEF(fmin);
DEF(fmod);
DEF(hypot);
DEF(maxmag);
DEF(minmag);
DEF(nextafter);
DEF(pow);
DEF(powr);
DEF(remainder);
DEF(step);
DEF(max);
DEF(min);
#undef DEF
#define DEF(NAME) OVERLOADABLE half NAME(half x, half y, half z)
DEF(fma);
DEF(mad);
DEF(mix);
DEF(clamp);
DEF(smoothstep);
#undef DEF
#define DEF(NAME) OVERLOADABLE half NAME(half x, int n)
DEF(ldexp);
DEF(pown);
DEF(rootn);
#undef DEF
OVERLOADABLE half nan(ushort code);
OVERLOADABLE int ilogb(half x);

#define DEF(SPACE)                                               \
  OVERLOADABLE half lgamma_r(half x, SPACE int *sign);           \
  OVERLOADABLE half frexp(half x, SPACE int *exponent);          \
  OVERLOADABLE half remquo(half x, half y, SPACE int *quotient); \
  OVERLOADABLE half sincos(half x, SPACE half *cosval);          \
  OVERLOADABLE half modf(half x, SPACE half *integer);           \
  OVERLOADABLE half fract(half x, SPACE half *integer);
DEF(global)
DEF(local)
DEF(private)
#undef DEF

#define DEF(TYPE)                             \
  OVERLOADABLE half dot(TYPE x, TYPE y);      \
  OVERLOADABLE half length(TYPE x);           \
  OVERLOADABLE half distance(TYPE x, TYPE y); \
  OVERLOADABLE TYPE normalize(TYPE x);
DEF(half)
DEF(half2)
DEF(half3)
DEF(half4)
#undef DEF
OVERLOADABLE half3 cross(half3 x, half3 y);
OVERLOADABLE half4 cross(half4 x, half4 y);

#endif /* __OCL_MATH_HALF_H__ */
