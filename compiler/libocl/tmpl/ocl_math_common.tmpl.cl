/*
 * Copyright © 2012 - 2017 Intel Corporation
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
#include "ocl_math_common.h"
#include "ocl_float.h"
#include "ocl_relational.h"
#include "ocl_common.h"
#include "ocl_integer.h"
#include "ocl_convert.h"

/*
 * ====================================================
 * Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
 *
 * Developed at SunSoft, a Sun Microsystems, Inc. business.
 * Permission to use, copy, modify, and distribute this
 * software is freely granted, provided that this notice
 * is preserved.
 * ====================================================
 */

extern constant int __ocl_math_fastpath_flag;

CONST float __gen_ocl_fabs(float x) __asm("llvm.fabs" ".f32");
CONST float __gen_ocl_sin(float x) __asm("llvm.sin" ".f32");
CONST float __gen_ocl_cos(float x) __asm("llvm.cos" ".f32");
CONST float __gen_ocl_sqrt(float x) __asm("llvm.sqrt" ".f32");
CONST float __gen_ocl_rsqrt(float x);
CONST float __gen_ocl_log(float x) __asm("llvm.log2" ".f32");
CONST float __gen_ocl_exp(float x) __asm("llvm.exp2" ".f32");
CONST float __gen_ocl_pow(float x, float y) __asm("llvm.pow" ".f32");
CONST bool __gen_ocl_is_constant(float x); /* the compiler answers it when all functions are inline */
CONST float __gen_ocl_rcp(float x);
CONST float __gen_ocl_rndz(float x) __asm("llvm.trunc" ".f32");
CONST float __gen_ocl_rnde(float x) __asm("llvm.rint" ".f32");
CONST float __gen_ocl_rndu(float x) __asm("llvm.ceil" ".f32");
CONST float __gen_ocl_rndd(float x) __asm("llvm.floor" ".f32");

/* native functions */
OVERLOADABLE float native_cos(float x) { return __gen_ocl_cos(x); }
OVERLOADABLE float native_sin(float x) { return __gen_ocl_sin(x); }
OVERLOADABLE float native_sqrt(float x) { return __gen_ocl_sqrt(x); }
OVERLOADABLE float native_rsqrt(float x) { return __gen_ocl_rsqrt(x); }
OVERLOADABLE float native_log2(float x) { return __gen_ocl_log(x); }
OVERLOADABLE float native_log(float x) {
  return native_log2(x) * 0.6931472002f;
}
OVERLOADABLE float native_log10(float x) {
  return native_log2(x) * 0.3010299956f;
}
/* The exponents that need only a few multiplications, once the compiler knows them */
INLINE bool __gen_ocl_is_easy_power(float y) {
  float a = __gen_ocl_fabs(y);
  return __gen_ocl_is_constant(y) && (a == 0.5f || a == 1.0f || a == 2.0f || a == 3.0f || a == 4.0f);
}
INLINE float __gen_ocl_easy_power(float x, float y) {
  float a = __gen_ocl_fabs(y);
  if (a == 0.5f) /* -0 gives 0 and -infinity gives infinity */
    x = x == -INFINITY ? INFINITY : __gen_ocl_sqrt(x) + 0.0f;
  if (y < 0.0f)
    x = __gen_ocl_rcp(x);
  float square = x * x;
  return a <= 1.0f ? x : a == 2.0f ? square : a == 3.0f ? square * x : square * square;
}

OVERLOADABLE float native_powr(float x, float y) {
  return __gen_ocl_is_easy_power(y) ? __gen_ocl_easy_power(x, y) : __gen_ocl_pow(x, y);
}
OVERLOADABLE float native_recip(float x) { return __gen_ocl_rcp(x); }
OVERLOADABLE float native_tan(float x) {
  return native_sin(x) / native_cos(x);
}
OVERLOADABLE float native_exp2(float x) { return __gen_ocl_exp(x); }
OVERLOADABLE float native_exp(float x) { return __gen_ocl_exp(M_LOG2E_F*x); }
OVERLOADABLE float native_exp10(float x) { return __gen_ocl_exp(M_LOG210_F*x); }
OVERLOADABLE float native_divide(float x, float y) { return x/y; }

OVERLOADABLE float __gen_ocl_internal_copysign(float x, float y);

/* Fast path */
OVERLOADABLE float __gen_ocl_internal_fastpath_acosh (float x) {
    return native_log(x + native_sqrt(x + 1) * native_sqrt(x - 1));
}
OVERLOADABLE float __gen_ocl_internal_fastpath_asinh (float x) {
    float a = __gen_ocl_fabs(x);
    return __gen_ocl_internal_copysign(native_log(a + native_sqrt(a * a + 1)), x);
}
OVERLOADABLE float __gen_ocl_internal_fastpath_atanh (float x) {
    return __gen_ocl_fabs(x) < 0x1p-10f ? x : 0.5f * native_log((1 + x) / (1 - x));
}
OVERLOADABLE float __gen_ocl_internal_fastpath_cbrt (float x) {
    return __gen_ocl_internal_copysign(__gen_ocl_pow(__gen_ocl_fabs(x), 0.3333333333f), x);
}
OVERLOADABLE float __gen_ocl_internal_fastpath_cos (float x) {
    return native_cos(x);
}
OVERLOADABLE float __gen_ocl_internal_fastpath_cosh (float x) {
    return 0.5f * (native_exp(x) + native_exp(-x));
}
OVERLOADABLE float __gen_ocl_internal_fastpath_cospi (float x) {
    return __gen_ocl_cos(x * M_PI_F);
}
OVERLOADABLE float __gen_ocl_internal_fastpath_exp (float x) {
    return native_exp(x);
}
OVERLOADABLE float __gen_ocl_internal_fastpath_exp10 (float x) {
    return native_exp10(x);
}
OVERLOADABLE float __gen_ocl_internal_fastpath_expm1 (float x) {
    return __gen_ocl_pow(M_E_F, x) - 1;
}
OVERLOADABLE float __gen_ocl_internal_fastpath_fmod (float x, float y) {
    return x-y*__gen_ocl_rndz(x/y);
}
OVERLOADABLE float __gen_ocl_internal_fastpath_hypot (float x, float y) {
    return __gen_ocl_sqrt(x*x + y*y);
}
OVERLOADABLE float __gen_ocl_internal_fastpath_log (float x) {
    return native_log(x);
}
OVERLOADABLE float __gen_ocl_internal_fastpath_log2 (float x) {
    return native_log2(x);
}
OVERLOADABLE float __gen_ocl_internal_fastpath_log10 (float x) {
    return native_log10(x);
}
OVERLOADABLE float __gen_ocl_internal_fastpath_log1p (float x) {
    return native_log(x + 1);
}
OVERLOADABLE float __gen_ocl_internal_fastpath_remainder (float x, float y) {
    return x-y*__gen_ocl_rnde(x/y);
}
OVERLOADABLE float __gen_ocl_internal_fastpath_sin (float x) {
    return native_sin(x);
}

OVERLOADABLE float __gen_ocl_internal_fastpath_sinh (float x) {
    return __gen_ocl_fabs(x) < 0x1p-10f ? x : 0.5f * (native_exp(x) - native_exp(-x));
}
OVERLOADABLE float __gen_ocl_internal_fastpath_sinpi (float x) {
    return __gen_ocl_sin(x * M_PI_F);
}
OVERLOADABLE float __gen_ocl_internal_fastpath_tan (float x) {
    return native_tan(x);
}
OVERLOADABLE float __gen_ocl_internal_fastpath_tanh (float x) {
    float a = __gen_ocl_fabs(x);
    float y = native_exp(-2 * a);  // never infinite
    return a < 0x1p-10f ? x : __gen_ocl_internal_copysign((1 - y) / (1 + y), x);
}

/* Internal implement, high accuracy. */
OVERLOADABLE float __gen_ocl_internal_floor(float x) { return __gen_ocl_rndd(x); }
OVERLOADABLE float __gen_ocl_internal_copysign(float x, float y) {
  union { unsigned u; float f; } ux, uy;
  ux.f = x;
  uy.f = y;
  ux.u = (ux.u & 0x7fffffff) | (uy.u & 0x80000000u);
  return ux.f;
}

/* log(1 + f) for |f| < 0.1 */
INLINE float __gen_ocl_log_near_1(float f) {
  float p = mad(-0x1.5986e4p-3f, f, 0x1.9db598p-3f);
  p = mad(p, f, -0x1.fffb50p-3f);
  p = mad(p, f, 0x1.5553b4p-2f);
  p = mad(p, f, -0.5f);
  return mad(f * f, p, f);
}

/* The logarithm of the hardware is only bad near 1. mad rounds once, like fma. */
OVERLOADABLE float __gen_ocl_internal_log(float x) {
  float f = x - 1.0f, near = __gen_ocl_log_near_1(f), far = native_log(x);
  return __gen_ocl_fabs(f) < 0.1f ? near : far;
}

OVERLOADABLE float __gen_ocl_internal_log2(float x) {
  float f = x - 1.0f, near = __gen_ocl_log_near_1(f) * M_LOG2E_F, far = native_log2(x);
  return __gen_ocl_fabs(f) < 0.1f ? near : far;
}

OVERLOADABLE float __gen_ocl_internal_log10(float x) {
  float f = x - 1.0f, near = __gen_ocl_log_near_1(f) * M_LOG10E_F, far = native_log10(x);
  return __gen_ocl_fabs(f) < 0.1f ? near : far;
}

/* log(1 + z), or log(2 * x) if x is large and 1 + z could be infinite */
INLINE float __gen_ocl_log1p_large(float z, bool large, float x) {
  float u = large ? x : 1.0f + z;
  float lost = z - (u - 1.0f); /* the rounding error of u */
  float l = native_log2(u), rest = lost * __gen_ocl_rcp(u);
  l = large ? l + 1.0f : l;
  rest = large || __gen_ocl_fabs(l) == INFINITY ? 0.0f : rest;
  l = mad(l, 0x1.62e430p-1f, rest);
  float p = mad(0x1.2ec4dep-3f, z, -0x1.5f9e76p-3f);
  p = mad(p, z, 0x1.99769cp-3f);
  p = mad(p, z, -0x1.ffe252p-3f);
  p = mad(p, z, 0x1.555566p-2f);
  p = mad(p, z, -0x1.000006p-1f);
  p = mad(z * z, p, z);
  return __gen_ocl_fabs(z) < 0.15f ? p : l;
}


float __gen_ocl_scalbnf (float x, int n){
  /* copy from fdlibm */
  float two25 = 3.355443200e+07,	/* 0x4c000000 */
  twom25 = 2.9802322388e-08,	        /* 0x33000000 */
  huge = 1.0e+30,
  tiny = 1.0e-30;
  int k,ix;
  GEN_OCL_GET_FLOAT_WORD(ix,x);
  k = (ix&0x7f800000)>>23; /* extract exponent */
  if (k==0) {	/* 0 or subnormal x */
    if ((ix&0x7fffffff)==0) return x; /* +-0 */
    x *= two25;
    GEN_OCL_GET_FLOAT_WORD(ix,x);
    k = ((ix&0x7f800000)>>23) - 25;
  }
  if (k==0xff) return x+x;	/* NaN or Inf */
  if (n< -50000)
    return tiny*__gen_ocl_internal_copysign(tiny,x);	/*underflow*/
  if (n> 50000 || k+n > 0xfe)
    return huge*__gen_ocl_internal_copysign(huge,x); /* overflow  */
  /* Now k and n are bounded we know that k = k+n does not overflow. */
  k = k+n;
  if (k > 0) { /* normal result */
    GEN_OCL_SET_FLOAT_WORD(x,(ix&0x807fffff)|(k<<23));
    return x;
  }
  if (k <= -25)
    return tiny*__gen_ocl_internal_copysign(tiny,x);	/*underflow*/
  k += 25;				/* subnormal result */
  GEN_OCL_SET_FLOAT_WORD(x,(ix&0x807fffff)|(k<<23));
  return x*twom25;
}

const __constant unsigned int two_over_pi[] = {
0, 0, 0xA2F, 0x983, 0x6E4, 0xe44, 0x152, 0x9FC,
0x275, 0x7D1, 0xF53, 0x4DD, 0xC0D, 0xB62,
0x959, 0x93C, 0x439, 0x041, 0xFE5, 0x163,
};

// The main idea is from "Radian Reduction for Trigonometric Functions"
// written by Mary H. Payne and Robert N. Hanek. Also another reference
// is "A Continued-Fraction Analysis of Trigonometric Argument Reduction"
// written by Roger Alan Smith, who gave the worst case in this paper.
// for single float, worst x = 0x1.47d0fep34, and there are 29 bit
// leading zeros in the fraction part of x*(2.0/pi). so we need at least
// 29 (leading zero)+ 24 (fraction )+12 (integer) + guard bits. that is,
// 65 + guard bits, as we calculate in 12*7 = 84bits, which means we have
// about 19 guard bits. If we need further precision, we may need more
// guard bits
// Note we place two 0 in two_over_pi, which is used to handle input less
// than 0x1.0p23

int payne_hanek(float x, float *y) {
  union { float f; unsigned u;} ieee;
  ieee.f = x;
  unsigned u = ieee.u;
  int k = ((u & 0x7f800000) >> 23)-127;
  int ma = (u & 0x7fffff) | 0x800000;
  unsigned  high, low;
  high = (ma & 0xfff000) >> 12;
  low = ma & 0xfff;

  // Two tune below macro, you need to fully understand the algorithm
#define CALC_BLOCKS 7
#define ZERO_BITS 2

  unsigned result[CALC_BLOCKS];

  // round down, note we need 2 bits integer precision
  int index = (k-23-2) < 0 ? (k-23-2-11)/12 : (k-23-2)/12;

  for (int i = 0; i < CALC_BLOCKS; i++) {
    result[i] =  low * two_over_pi[index+i+ZERO_BITS] ;
    result[i] +=  high * two_over_pi[index+i+1+ZERO_BITS];
  }

  for (int i = CALC_BLOCKS-1; i > 0; i--) {
    int temp = result[i] >> 12;
    result[i]  -= temp << 12;
    result[i-1] += temp;
  }
#undef CALC_BLOCKS
#undef ZERO_BITS

  // get number of integer digits in result[0], note we only consider 12 valid bits
  // and also it means the fraction digits in result[0] is (12-intDigit)

  int intDigit = index*(-12) + (k-23);

  // As the integer bits may be all included in result[0], and also maybe
  // some bits in result[0], and some in result[1]. So we merge succesive bits,
  // which makes easy coding.

  unsigned b0 = (result[0] << 12) | result[1];
  unsigned b1 = (result[2] << 12) | result[3];
  unsigned b2 = (result[4] << 12) | result[5];
  unsigned b3 = (result[6] << 12);

  unsigned intPart = b0 >> (24-intDigit);

  unsigned fract1 = ((b0 << intDigit) | (b1 >> (24-intDigit))) & 0xffffff;
  unsigned fract2 = ((b1 << intDigit) | (b2 >> (24-intDigit))) & 0xffffff;
  unsigned fract3 = ((b2 << intDigit) | (b3 >> (24-intDigit))) & 0xffffff;

  // larger than 0.5? which mean larger than pi/4, we need
  // transform from [0,pi/2] to [-pi/4, pi/4] through -(1.0-fract)
  int largerPiBy4 = ((fract1 & 0x800000) != 0);
  int sign = largerPiBy4 ? 1 : 0;
  intPart = largerPiBy4 ? (intPart+1) : intPart;

  fract1 = largerPiBy4 ? (fract1 ^ 0x00ffffff) : fract1;
  fract2 = largerPiBy4 ? (fract2 ^ 0x00ffffff) : fract2;
  fract3 = largerPiBy4 ? (fract3 ^ 0x00ffffff) : fract3;

  int leadingZero = (fract1 == 0);

  // +1 is for the hidden bit 1 in floating-point format
  int exponent = leadingZero ? -(24+1) : -(0+1);

  fract1 = leadingZero ? fract2 : fract1;
  fract2 = leadingZero ? fract3 : fract2;

  // fract1 may have leading zeros, add it
  int shift = clz(fract1)-8;
  exponent += -shift;

  float pio2 = 0x1.921fb6p+0;
  unsigned fdigit = ((fract1 << shift) | (fract2 >> (24-shift))) & 0xffffff;

  // we know that denormal number will not appear here
  ieee.u = (sign << 31) | ((exponent+127) << 23) | (fdigit & 0x7fffff);
  *y = ieee.f * pio2;
  return intPart;
}

/* mad rounds once, so three parts of pi / 2 are enough */
int argumentReduceSmall(float x, float *remainder) {
  int n = mad(0x1.45f306p-1f, x, 0.5f);
  float y = n;
  float r = mad(y, -0x1.921fb6p+0f, x);
  r = mad(y, 0x1.777a5cp-25f, r);
  *remainder = mad(y, 0x1.ee59dap-50f, r);
  return n;
}

int __ieee754_rem_pio2f(float x, float *y) {
  if (x < 1e5f) {
    return argumentReduceSmall(x, y);
  } else {
    return payne_hanek(x, y);
  }
}

OVERLOADABLE float __kernel_sinf(float x)
{
  /* copied from fdlibm */
  const float
  S1  = -1.6666667163e-01, /* 0xbe2aaaab */
  S2  =  8.3333337680e-03, /* 0x3c088889 */
  S3  = -1.9841270114e-04, /* 0xb9500d01 */
  S4  =  2.7557314297e-06; /* 0x3638ef1b */
  float z,r,v;
  z =  x*x;
  v =  z*x;
  r = mad(z, mad(z, mad(z, S4, S3), S2), S1);

  return mad(v, r, x);
}

OVERLOADABLE float sin(float x)
{
  if (__ocl_math_fastpath_flag)
    return __gen_ocl_internal_fastpath_sin(x);

  float y;
  float na ;
  uint n, ix;
  uint negative = as_uint(x) & 0x80000000u;
  x = fabs(x);

  /* sin(Inf or NaN) is NaN */
  na = x -x;

  uint n0, n1;
  float v;
  n = __ieee754_rem_pio2f(x,&y);
  float s = __kernel_sinf(y);
  float c = sqrt(mad(-s, s, 1.0f));
  n0 = (n&0x1);
  n1 = (n&0x2);
  v = (n0)?c:s;
  v = (n1)?-v:v;
  /* n&3   return
	  0    sin(y)
	  1    cos(y)
	  2   -sin(y)
	  3   -cos(y)
  */
  return as_float(as_uint(v + na) ^ negative);
}

OVERLOADABLE float cos(float x)
{
  if (__ocl_math_fastpath_flag)
    return __gen_ocl_internal_fastpath_cos(x);

  float y;
  float na ;
  
  uint n, ix;
  x = __gen_ocl_fabs(x);

  /* cos(Inf or NaN) is NaN */
  na = x -x;

  uint n0, n1;
  float v;

  n = __ieee754_rem_pio2f(x,&y);
  float s = __kernel_sinf(y);
  float c = sqrt(fabs(mad(s, s, -1.0f)));

  n0 = (n&0x1);
  n1 = (n&0x2);

  float ss = n1 - 1.0f;
  v = (n0)?s:-c;

  /* n&3   return
      0    cos(y)
      1   -sin(y)
      2   -cos(y)
      3    sin(y)
  */
  return mad(v, ss, na);
}

/*Author : David Defour, Catherine Daramy, Florent de Dinechin, Christoph Lauter Contact :
David.Defour@ens-lyon.fr, catherine_daramy@ens-lyon.fr
    
    This program is free software; you can redistribute it and/or modify it under the terms
of the GNU Lesser General Public License as published by the Free Software Foundation; either
version 2 of the License, or (at your option) any later version. This program is distributed 
in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty
of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
You should have received a copy of the GNU Lesser General Public License along with this program;
if not, write to the Free Software Foundation, Inc., 59 Temple Place - Suite 330, Boston, MA 02111-1307, USA*/

/*                                                        23 */
/*      tan(x) ~ x + T1*x + ... + T13*x      */
float __kernel_tanf_fast(float x, float y, int iy)
{
    float x2 = x*x;
    float sum;

    sum = mad(0.0000392783222196f, x2, 0.0000969153770711f);
    sum = mad(sum, x2, 0.0002391291200183f);
    sum = mad(sum, x2, 0.0005900274263695f);
    sum = mad(sum, x2, 0.0014558343682438f);
    sum = mad(sum, x2, 0.0035921279340982f);
    sum = mad(sum, x2, 0.0088632358238101f);
    sum = mad(sum, x2, 0.0218694880604744f);
    sum = mad(sum, x2, 0.0539682544767857f);
    sum = mad(sum, x2, 0.1333333402872086f);
    sum = mad(sum, x2, 0.3333333432674408f);
    sum = sum*x2;
    sum = mad(sum, x, x);

    if(iy == 1)
    {
        sum = 1.0f/sum;
        sum = -sum;
    }

    return sum;
}

OVERLOADABLE float tan(float x)
{
    if (__ocl_math_fastpath_flag)
      return __gen_ocl_internal_fastpath_tan(x);

    float y,na=0.0;
    int n, ix;
    uint negative = as_uint(x) & 0x80000000u;
    x = fabs(x);
    na = x -x;
    n = __ieee754_rem_pio2f(x,&y);
    return as_float(as_uint(__kernel_tanf_fast(y, 0.0f, (n&1)) + na) ^ negative);
}

/* sin(pi * x) for |x| <= 0.5 */
INLINE float __gen_ocl_sinpi_half(float x) {
  float z = x * x, p = mad(0x1.3db054p-4f, z, -0x1.324cd2p-1f);
  p = mad(p, z, 0x1.4668b0p+1f);
  p = mad(p, z, -0x1.4abbc2p+2f);
  p = mad(p, z, 0x1.921fb6p+1f);
  return x * p;
}

OVERLOADABLE float __gen_ocl_internal_cospi(float x) {
  x = mad(-2.0f, __gen_ocl_rnde(x * 0.5f), x); /* -1 to 1 */
  return __gen_ocl_sinpi_half(0.5f - __gen_ocl_fabs(x));
}

OVERLOADABLE float __gen_ocl_internal_sinpi(float x) {
  float a = __gen_ocl_fabs(x);
  a = mad(-2.0f, __gen_ocl_rnde(a * 0.5f), a); /* -1 to 1 */
  float b = __gen_ocl_fabs(a), r = __gen_ocl_sinpi_half(min(b, 1.0f - b));
  r = __gen_ocl_internal_copysign(r, a) + 0.0f; /* +0 for every whole a */
  return as_float(as_uint(r) ^ (as_uint(x) & 0x80000000u));
}

OVERLOADABLE float lgamma(float x) {
/*
 * ====================================================
 * Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
 *
 * Developed at SunPro, a Sun Microsystems, Inc. business.
 * Permission to use, copy, modify, and distribute this
 * software is freely granted, provided that this notice
 * is preserved.
 * ====================================================
 */
    const float
        zero=  0.,
        one =  1.0000000000e+00,
        pi  =  3.1415927410e+00,
        a0  =  7.7215664089e-02,
        a1  =  3.2246702909e-01,
        a2  =  6.7352302372e-02,
        a3  =  2.0580807701e-02,
        a4  =  7.3855509982e-03,
        a5  =  2.8905137442e-03,
        a6  =  1.1927076848e-03,
        a7  =  5.1006977446e-04,
        a8  =  2.2086278477e-04,
        a9  =  1.0801156895e-04,
        a10 =  2.5214456400e-05,
        a11 =  4.4864096708e-05,
        tc  =  1.4616321325e+00,
        tf  = -1.2148628384e-01,
        tt  =  6.6971006518e-09,
        t0  =  4.8383611441e-01,
        t1  = -1.4758771658e-01,
        t2  =  6.4624942839e-02,
        t3  = -3.2788541168e-02,
        t4  =  1.7970675603e-02,
        t5  = -1.0314224288e-02,
        t6  =  6.1005386524e-03,
        t7  = -3.6845202558e-03,
        t8  =  2.2596477065e-03,
        t9  = -1.4034647029e-03,
        t10 =  8.8108185446e-04,
        t11 = -5.3859531181e-04,
        t12 =  3.1563205994e-04,
        t13 = -3.1275415677e-04,
        t14 =  3.3552918467e-04,
        u0  = -7.7215664089e-02,
        u1  =  6.3282704353e-01,
        u2  =  1.4549225569e+00,
        u3  =  9.7771751881e-01,
        u4  =  2.2896373272e-01,
        u5  =  1.3381091878e-02,
        v1  =  2.4559779167e+00,
        v2  =  2.1284897327e+00,
        v3  =  7.6928514242e-01,
        v4  =  1.0422264785e-01,
        v5  =  3.2170924824e-03,
        s0  = -7.7215664089e-02,
        s1  =  2.1498242021e-01,
        s2  =  3.2577878237e-01,
        s3  =  1.4635047317e-01,
        s4  =  2.6642270386e-02,
        s5  =  1.8402845599e-03,
        s6  =  3.1947532989e-05,
        r1  =  1.3920053244e+00,
        r2  =  7.2193557024e-01,
        r3  =  1.7193385959e-01,
        r4  =  1.8645919859e-02,
        r5  =  7.7794247773e-04,
        r6  =  7.3266842264e-06,
        w0  =  4.1893854737e-01,
        w1  =  8.3333335817e-02,
        w2  = -2.7777778450e-03,
        w3  =  7.9365057172e-04,
        w4  = -5.9518753551e-04,
        w5  =  8.3633989561e-04,
        w6  = -1.6309292987e-03;
	float t, y, z, nadj, p, p1, p2, p3, q, r, w;
	int i, hx, ix;
	nadj = 0;
	hx = *(int *)&x;
	ix = hx & 0x7fffffff;
	if (ix >= 0x7f800000)
		return x * x;
	if (ix == 0)
		return ((x + one) / zero);
	if (ix < 0x35000000) {
		if (hx < 0) {
			return -native_log(-x);
		} else
			return -native_log(x);
	}
	if (hx < 0) {
		if (ix >= 0x4b000000)
			return ((-x) / zero);
		t = __gen_ocl_internal_sinpi(x);
		if (t == zero)
			return ((-x) / zero);
		nadj = native_log(pi / __gen_ocl_fabs(t * x));
		x = -x;
	}
	if (ix == 0x3f800000 || ix == 0x40000000)
		r = 0;
	else if (ix < 0x40000000) {
		if (ix <= 0x3f666666) {
			r = -native_log(x);
			if (ix >= 0x3f3b4a20) {
				y = one - x;
				i = 0;
			} else if (ix >= 0x3e6d3308) {
				y = x - (tc - one);
				i = 1;
			} else {
				y = x;
				i = 2;
			}
		} else {
			r = zero;
			if (ix >= 0x3fdda618) {
				y = (float) 2.0 - x;
				i = 0;
			}
			else if (ix >= 0x3F9da620) {
				y = x - tc;
				i = 1;
			}
			else {
				y = x - one;
				i = 2;
			}
		}
		switch (i) {
		case 0:
			z = y * y;
			p1 = mad(z, mad(z, mad(z, mad(z, mad(z, a10, a8), a6), a4), a2), a0);
			p2 = z * mad(z, mad(z, mad(z, mad(z, mad(z, a11, a9), a7), a5), a3), a1);
			p = mad(y, p1, p2);
			r += (p - (float) 0.5 * y);
			break;
		case 1:
			z = y * y;
			w = z * y;
			p1 = mad(w, mad(w, mad(w, mad(w, t12, t9), t6), t3), t0);
			p2 = mad(w, mad(w, mad(w, mad(w, t13, t10), t7), t4), t1);
			p3 = mad(w, mad(w, mad(w, mad(w, t14, t11), t8), t5), t2);
			p = mad(p1, z, mad(w, mad(y, p3, p2), -tt));
			r += (tf + p);
			break;
		case 2:
			p1 = y * mad(y, mad(y, mad(y, mad(y, mad(y, u5, u4), u3), u2), u1), u0);
			p2 = mad(y, mad(y, mad(y, mad(y, mad(y, v5, v4), v3), v2), v1), one);
			r += (-(float) 0.5 * y + p1 / p2);
		}
	} else if (ix < 0x41000000) {
		i = (int) x;
		t = zero;
		y = x - (float) i;

		p =y * mad(y, mad(y, mad(y, mad(y, mad(y, mad(y, s6, s5), s4), s3), s2), s1), s0);
		q = mad(y, mad(y, mad(y, mad(y, mad(y, mad(y, r6, r5), r4), r3), r2), r1), one);
		r = .5f * y + p / q;
		z = one;

		switch (i) {
		case 7:
			z *= (y + 6.0f);
		case 6:
			z *= (y + 5.0f);
		case 5:
			z *= (y + 4.0f);
		case 4:
			z *= (y + 3.0f);
		case 3:
			z *= (y + 2.0f);
			r += native_log(z);
			break;
		}

	} else if (ix < 0x5c800000) {
		t = native_log(x);
		z = one / x;
		y = z * z;
		w = mad(z, mad(y, mad(y, mad(y, mad(y, mad(y, w6, w5), w4), w3), w2), w1), w0);
		r = (x - .5f) * (t - one) + w;
	} else
		r = x * (native_log(x) - one);
	if (hx < 0)
		r = nadj - r;
	return r;
}

OVERLOADABLE float log1p(float x) {
  if (__ocl_math_fastpath_flag)
    return __gen_ocl_internal_fastpath_log1p(x);

  return __gen_ocl_log1p_large(x, false, x);
}

OVERLOADABLE float logb(float x) {
  union {float f; unsigned i;} u;
  u.f = x;
  int e =  ((u.i & 0x7f800000) >> 23);
  float r1 = e-127;
  float r2 = -INFINITY;
  float r3 = x*x;
    /* sub normal or +/-0 */
  float r = e == 0 ? r2 : r1;
    /* inf & nan */
  return e == 0xff ? r3 : r;
}

OVERLOADABLE int ilogb(float x) {
  union { int i; float f; } u;
  if (isnan(x))
    return FP_ILOGBNAN;
  if (isinf(x))
    return 0x7FFFFFFF;
  u.f = x;
  u.i &= 0x7fffffff;
  if (u.i == 0)
    return FP_ILOGB0;
  if (u.i >= 0x800000)
    return (u.i >> 23) - 127;
  int r = -126;
  int a = u.i & 0x7FFFFF;
  while(a < 0x800000) {
    a <<= 1;
    r --;
  }
  return r;
}
OVERLOADABLE float nan(uint code) {
  return NAN;
}
OVERLOADABLE float __gen_ocl_internal_tanpi(float x) {
  float a = __gen_ocl_fabs(x);
  a = mad(-2.0f, __gen_ocl_rndd(a * 0.5f), a); /* 0 to 2 */
  float b = a - __gen_ocl_rndd(a), c = min(b, 1.0f - b), d = 0.5f - c;
  bool negative = ((a > 0.5f) & (a <= 1.0f)) | (a >= 1.5f), steep = c > 0.25f;
  c = steep ? d : c;
  float z = c * c, p = mad(0x1.aeedaep+14f, z, 0x1.aa06a6p+9f);
  p = mad(p, z, 0x1.6ea928p+9f);
  p = mad(p, z, 0x1.4242b8p+7f);
  p = mad(p, z, 0x1.4694dcp+5f);
  p = mad(p, z, 0x1.4abb28p+3f);
  p = mad(p, z, 0x1.921fb6p+1f);
  p *= c;
  float r = __gen_ocl_rcp(p);
  r = steep ? r : p;
  return as_float(as_uint(r) ^ (as_uint(x) & 0x80000000u) ^ (negative ? 0x80000000u : 0u));
}
OVERLOADABLE float __gen_ocl_internal_cbrt(float x) {
  float a = __gen_ocl_fabs(x), large = a * 0x1p60f;
  bool small = a < 0x1p-60f; /* a^3 - x would be subnormal */
  large = small ? large : a;
  float t = native_exp2(native_log2(large) * 0x1.555556p-2f), t2 = t * t;
  t = mad(-mad(t2, t, -large), __gen_ocl_rcp(3.0f * t2), t); /* Newton */
  float r = t * 0x1p-20f;
  r = small ? r : t;
  float same = x + x; /* 0, infinite or NaN */
  r = ((a > 0.0f) & (a < INFINITY)) ? r : same;
  return __gen_ocl_internal_copysign(r, x);
}

/* asin(s) for 0 <= s <= 0.5, z = s * s */
INLINE float __gen_ocl_asin_half(float s, float z) {
  float p = mad(0x1.596cdcp-5f, z, 0x1.8c289cp-6f);
  p = mad(p, z, 0x1.747e40p-5f);
  p = mad(p, z, 0x1.3301e4p-4f);
  p = mad(p, z, 0x1.5555c8p-3f);
  return mad(s * z, p, s);
}

/* asin(a) for a <= 0.5, else (pi / 2 - asin(a)) / 2 */
INLINE float __gen_ocl_asin_part(float a) {
  float z = mad(-0.5f, a, 0.5f), s = __gen_ocl_sqrt(z), a2 = a * a;
  return __gen_ocl_asin_half(a > 0.5f ? s : a, a > 0.5f ? z : a2);
}

OVERLOADABLE float __gen_ocl_internal_asin(float x) {
  float a = __gen_ocl_fabs(x), r = __gen_ocl_asin_part(a), rest = mad(-2.0f, r, M_PI_2_F);
  return __gen_ocl_internal_copysign(a > 0.5f ? rest : r, x);
}
OVERLOADABLE float __gen_ocl_internal_asinpi(float x) {
  return __gen_ocl_internal_asin(x) / M_PI_F;
}
OVERLOADABLE float __gen_ocl_internal_acos(float x) {
  float a = __gen_ocl_fabs(x), r = __gen_ocl_asin_part(a);
  float middle = M_PI_2_F - __gen_ocl_internal_copysign(r, x);
  float near_1 = 2.0f * r, near_minus_1 = mad(-2.0f, r, M_PI_F);
  near_1 = x < 0.0f ? near_minus_1 : near_1;
  return a > 0.5f ? near_1 : middle;
}
OVERLOADABLE float __gen_ocl_internal_acospi(float x) {
  return __gen_ocl_internal_acos(x) / M_PI_F;
}

/* atan(a) for 0 <= a <= 1 */
INLINE float __gen_ocl_atan_1(float a) {
  float z = a * a, p = mad(0x1.7ed1c6p-9f, z, -0x1.0c2be0p-6f);
  p = mad(p, z, 0x1.61fdb2p-5f);
  p = mad(p, z, -0x1.3556a6p-4f);
  p = mad(p, z, 0x1.b4e124p-4f);
  p = mad(p, z, -0x1.230adap-3f);
  p = mad(p, z, 0x1.9978f4p-3f);
  p = mad(p, z, -0x1.5554dcp-2f);
  return mad(a * z, p, a);
}

OVERLOADABLE float __gen_ocl_internal_atan(float x) {
  float a = __gen_ocl_fabs(x), r = __gen_ocl_atan_1(min(a, __gen_ocl_rcp(a))), rest = M_PI_2_F - r;
  return __gen_ocl_internal_copysign(a > 1.0f ? rest : r, x);
}
OVERLOADABLE float __gen_ocl_internal_atanpi(float x) {
  return __gen_ocl_internal_atan(x) / M_PI_F;
}

// XXX work-around PTX profile
OVERLOADABLE float sqrt(float x) { return native_sqrt(x); }
OVERLOADABLE float rsqrt(float x) { return native_rsqrt(x); }

/*
 * Copyright (c) 2014 Advanced Micro Devices, Inc.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 */
OVERLOADABLE float __gen_ocl_internal_atan2(float y, float x) {
  float ax = __gen_ocl_fabs(x), ay = __gen_ocl_fabs(y), u = max(ax, ay), v = min(ax, ay);
  float scale = u > 0x1p96f ? 0x1p-32f : 1.0f; /* 1 / u must not be subnormal */
  float su = scale * u, sv = scale * v, i = __gen_ocl_rcp(su), a = sv * i;
  a = mad(i, mad(-a, su, sv), a);
  a = u == INFINITY ? 0.0f : a;
  a = u == v ? 1.0f : a;
  a = u == 0.0f ? 0.0f : a;
  float r = __gen_ocl_atan_1(a), rest = M_PI_2_F - r;
  r = ay > ax ? rest : r;
  rest = M_PI_F - r;
  r = as_int(x) < 0 ? rest : r;
  r = isnan(x) | isnan(y) ? NAN : r;
  return __gen_ocl_internal_copysign(r, y);
}

OVERLOADABLE float __gen_ocl_internal_atan2pi(float y, float x) {
  return __gen_ocl_internal_atan2(y, x) / M_PI_F;
}
OVERLOADABLE float __gen_ocl_internal_fabs(float x)  { return __gen_ocl_fabs(x); }
OVERLOADABLE float __gen_ocl_internal_trunc(float x) { return __gen_ocl_rndz(x); }
OVERLOADABLE float __gen_ocl_internal_round(float x) {
  float y = __gen_ocl_rndz(x);
  if (__gen_ocl_fabs(x - y) >= 0.5f)
    y += __gen_ocl_internal_copysign(1.f, x);
  return y;
}
OVERLOADABLE float __gen_ocl_internal_ceil(float x)  { return __gen_ocl_rndu(x); }
OVERLOADABLE float __gen_ocl_internal_rint(float x) {
  return __gen_ocl_rnde(x);
}

/* 2^h * (1 + t). The argument of an exponential function rounded to h has the error t, the result needs it.
 * h is at most the last number with a finite result, more makes t large. */
#define __GEN_OCL_EXP2_MAX 0x1.fffffep+6f
INLINE float __gen_ocl_exp2_sum(float h, float t) {
  float y = native_exp2(h), sum = mad(y, t, y);
  return h > -128.0f ? sum : y;
}

/* x - h * log(2) */
INLINE float __gen_ocl_exp_rest(float h, float x) {
  return mad(h, 0x1.05c610p-29f, mad(h, -0x1.62e430p-1f, x));
}

OVERLOADABLE float __gen_ocl_internal_exp(float x) {
  float h = min(x * M_LOG2E_F, __GEN_OCL_EXP2_MAX);
  return __gen_ocl_exp2_sum(h, __gen_ocl_exp_rest(h, x));
}

/* exp(x) / 2 for x >= 0 */
INLINE float __gen_ocl_half_exp(float x) {
  float h = min(x * M_LOG2E_F, 0x1.01fffep+7f), y = native_exp2(h - 1.0f);
  return mad(y, __gen_ocl_exp_rest(h, x), y);
}


/* erf,erfc from glibc s_erff.c -- float version of s_erf.c.
 * Conversion to float by Ian Lance Taylor, Cygnus Support, ian@cygnus.com.
 */

/*
 * ====================================================
 * Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
 *
 * Developed at SunPro, a Sun Microsystems, Inc. business.
 * Permission to use, copy, modify, and distribute this
 * software is freely granted, provided that this notice
 * is preserved.
 * ====================================================
 */

/* erf(|x|) with the sign of x */
INLINE float __gen_ocl_erf(float x) {
  float a = __gen_ocl_fabs(x), z = a * a;
  float p = mad(-0x1.274192p-11f, z, 0x1.42477cp-8f);
  p = mad(p, z, -0x1.b5a386p-6f);
  p = mad(p, z, 0x1.ce0948p-4f);
  p = mad(p, z, -0x1.812676p-2f);
  p = mad(p, z, 0x1.06eba2p-3f);
  p = mad(p, a, a);
  /* 1 - exp(-t * q(t)), from 4 on the result is 1 */
  float t = a > 4.0f ? 4.0f : a, q = mad(-0x1.be7a86p-13f, t, 0x1.a43538p-9f);
  q = mad(q, t, -0x1.768d2cp-6f);
  q = mad(q, t, 0x1.aef6f2p-4f);
  q = mad(q, t, 0x1.45817ap-1f);
  q = mad(q, t, 0x1.20e5a0p+0f);
  q = 1.0f - native_exp2(q * t * -M_LOG2E_F);
  return __gen_ocl_internal_copysign(a < 1.0f ? p : q, x);
}

INLINE_OVERLOADABLE float __gen_ocl_internal_erf(float x) {
  return __gen_ocl_erf(x);
}
INLINE_OVERLOADABLE float __gen_ocl_internal_erfc(float x) {
  float near = 1.0f - __gen_ocl_erf(x);
  /* exp(-a^2) * u * p(u), u = 1 / (1 + a / 2) */
  float a = x > 10.5f ? 10.5f : x, z = a * a, h = z * -M_LOG2E_F;
  float y = native_exp2(h);
  y = mad(y, __gen_ocl_exp_rest(h, -z) - mad(a, a, -z), y);
  float u = __gen_ocl_rcp(mad(0.5f, a, 1.0f)), p = mad(-0x1.f7eebap-5f, u, 0x1.3084e8p-2f);
  p = mad(p, u, -0x1.0722b4p-1f);
  p = mad(p, u, 0x1.3b0540p-2f);
  p = mad(p, u, -0x1.768446p-5f);
  p = mad(p, u, 0x1.ae3d3cp-3f);
  p = mad(p, u, 0x1.ee7138p-3f);
  p = mad(p, u, 0x1.215c72p-2f);
  p = mad(p, u, 0x1.20d898p-2f);
  float far = p * u * y;
  return x < 0.5f ? near : far;
}

/* |x| - n * |y| with the nearest n, in units of the power of 2 in y. ix and iy are the bits of |x| >= |y| / 4 and |y|,
 * normal numbers. Each step is exact and finds 20 bits of n, *quotient gets the last 32. */
INLINE float __gen_ocl_rem_loop(int ix, int iy, int *quotient) {
  int e = (ix >> 23) - (iy >> 23), n = 0;
  float m = as_float((iy & 0x7fffff) | 0x3f800000), r = as_float((ix & 0x7fffff) | 0x3f800000);
  float inverse = __gen_ocl_rcp(m);
  do {
    int k = min(e, 20);
    r *= as_float((k + 127) << 23);
    float q = __gen_ocl_rnde(r * inverse);
    r = mad(-q, m, r);
    n = (n << (k & 31)) + (int)q;
    e -= k;
  } while (e > 0);
  *quotient = n;
  return r;
}

INLINE bool __gen_ocl_rem_defined(int ix, int iy) {
  return (ix < 0x7f800000) & (iy >= 0x00800000) & (iy <= 0x7f800000);
}

OVERLOADABLE float __gen_ocl_internal_fmod(float x, float y) {
  int ix = as_int(__gen_ocl_fabs(x)), iy = as_int(__gen_ocl_fabs(y)), n;
  bool defined = __gen_ocl_rem_defined(ix, iy);
  float r = x;
  if (defined & (ix >= iy)) {
    r = __gen_ocl_rem_loop(ix, iy, &n);
    float up = r + as_float((iy & 0x7fffff) | 0x3f800000);
    r = r < 0.0f ? up : r;
    r = __gen_ocl_internal_copysign(r * as_float(iy & 0x7f800000), x);
  }
  return defined ? r : NAN;
}

float __gen_ocl_remquo(float x, float y, private int *quotient) {
  int ix = as_int(__gen_ocl_fabs(x)), iy = as_int(__gen_ocl_fabs(y)), n = 0;
  bool defined = __gen_ocl_rem_defined(ix, iy);
  float r = ix < 0x00800000 ? __gen_ocl_internal_copysign(0.0f, x) : x; /* no subnormal numbers */
  if (defined & (ix >= max(iy - 0x00800000, 0x00800000)) & (iy < 0x7f800000)) {
    r = __gen_ocl_rem_loop(ix, iy, &n);
    float m = as_float((iy & 0x7fffff) | 0x3f800000), twice = 2.0f * __gen_ocl_fabs(r);
    float other = r - __gen_ocl_internal_copysign(m, r);
    /* a tie goes to the even quotient */
    bool wrong = (twice > m) | ((twice == m) & (n & 1));
    n += wrong ? (r < 0.0f ? -1 : 1) : 0;
    r = (wrong ? other : r) * as_float(iy & 0x7f800000);
    r = r == 0.0f ? 0.0f : r;
    r = as_float(as_uint(r) ^ (as_uint(x) & 0x80000000u));
  }
  n = defined ? n & 0x7f : 0;
  *quotient = (as_int(x) ^ as_int(y)) < 0 ? -n : n;
  return defined ? r : NAN;
}

OVERLOADABLE float __gen_ocl_internal_expm1(float x) {
  float h = min(x * M_LOG2E_F, __GEN_OCL_EXP2_MAX), y = native_exp2(h);
  float far = y - 1.0f, sum = mad(y, __gen_ocl_exp_rest(h, x), far);
  far = h > -128.0f ? sum : far;
  float p = mad(0x1.720ca8p-19f, x, 0x1.ac79ecp-16f);
  p = mad(p, x, 0x1.a04cb6p-13f);
  p = mad(p, x, 0x1.6beba0p-10f);
  p = mad(p, x, 0x1.111052p-7f);
  p = mad(p, x, 0x1.5555c2p-5f);
  p = mad(p, x, 0x1.555558p-3f);
  p = mad(p, x, 0x1.fffffep-2f);
  p = mad(x * x, p, x);
  return __gen_ocl_internal_copysign(__gen_ocl_fabs(x) < 1.1f ? p : far, x);
}

OVERLOADABLE float __gen_ocl_internal_acosh(float x) {
  float t = x - 1.0f;
  float r = __gen_ocl_log1p_large(t + __gen_ocl_sqrt(t * (t + 2.0f)), x > 0x1p30f, x);
  return x < 1.0f ? NAN : r;
}

OVERLOADABLE float __gen_ocl_internal_asinh(float x) {
  /* asinh(a) = log(1 + a + a / (1/a + sqrt(1/a^2 + 1))) */
  float a = __gen_ocl_fabs(x), i = __gen_ocl_rcp(a);
  float z = mad(a, __gen_ocl_rcp(i + __gen_ocl_sqrt(mad(i, i, 1.0f))), a);
  return __gen_ocl_internal_copysign(__gen_ocl_log1p_large(z, a > 0x1p30f, a), x);
}

OVERLOADABLE float __gen_ocl_internal_sinh(float x) {
  float a = __gen_ocl_fabs(x), z = x * x, e = __gen_ocl_half_exp(a);
  float far = __gen_ocl_internal_copysign(mad(-0.25f, __gen_ocl_rcp(e), e), x);
  float p = mad(0x1.ab3c60p-13f, z, 0x1.10f77cp-7f);
  p = mad(p, z, 0x1.555598p-3f);
  p = mad(x * z, p, x);
  return a < 1.0f ? p : far;
}

OVERLOADABLE float __gen_ocl_internal_tanh(float x) {
  float a = __gen_ocl_fabs(x), z = x * x;
  float far = mad(-2.0f, __gen_ocl_rcp(native_exp2(a * (2.0f * M_LOG2E_F)) + 1.0f), 1.0f);
  float p = mad(0x1.0d503cp-6f, z, -0x1.af7ccep-5f);
  p = mad(p, z, 0x1.10cef6p-3f);
  p = mad(p, z, -0x1.555452p-2f);
  p = mad(x * z, p, x);
  return __gen_ocl_internal_copysign(a < 0.55f ? p : far, x);
}

OVERLOADABLE float __gen_ocl_internal_cosh(float x) {
  float e = __gen_ocl_half_exp(__gen_ocl_fabs(x));
  return mad(0.25f, __gen_ocl_rcp(e), e);
}

OVERLOADABLE float __gen_ocl_internal_remainder(float x, float p) {
  int n;
  return __gen_ocl_remquo(x, p, &n);
}

OVERLOADABLE float __gen_ocl_internal_ldexp(float x, int n) {
  x = __gen_ocl_scalbnf(x,n);
  return x;
}

OVERLOADABLE float __gen_ocl_internal_atanh(float x) {
  float a = __gen_ocl_fabs(x);
  float r = 0.5f * log1p(2.0f * a * __gen_ocl_rcp(1.0f - a));
  return __gen_ocl_internal_copysign(a > 1.0f ? NAN : r, x);
}

OVERLOADABLE float __gen_ocl_internal_exp10(float x) {
  float h = min(x * M_LOG210_F, __GEN_OCL_EXP2_MAX);
  float t = mad(h, 0x1.ec10c0p-27f, mad(h, -0x1.344136p-2f, x)); /* x - h * log10(2) */
  return __gen_ocl_exp2_sum(h, t * M_LN10_F);
}

OVERLOADABLE float cospi(float x) {
  if (__ocl_math_fastpath_flag)
    return __gen_ocl_internal_fastpath_cospi(x);

  return __gen_ocl_internal_cospi(x);
}

OVERLOADABLE float cosh(float x) {
  if (__ocl_math_fastpath_flag)
    return __gen_ocl_internal_fastpath_cosh(x);

  return  __gen_ocl_internal_cosh(x);
}

OVERLOADABLE float acos(float x) {
  return __gen_ocl_internal_acos(x);
}

OVERLOADABLE float acospi(float x) {
  return __gen_ocl_internal_acospi(x);
}

OVERLOADABLE float acosh(float x) {
  if (__ocl_math_fastpath_flag)
    return __gen_ocl_internal_fastpath_acosh(x);

  return __gen_ocl_internal_acosh(x);
}

OVERLOADABLE float sinpi(float x) {
  if (__ocl_math_fastpath_flag)
    return __gen_ocl_internal_fastpath_sinpi(x);

  return __gen_ocl_internal_sinpi(x);
}

OVERLOADABLE float sinh(float x) {
  if (__ocl_math_fastpath_flag)
    return __gen_ocl_internal_fastpath_sinh(x);

  return __gen_ocl_internal_sinh(x);
}

OVERLOADABLE float asin(float x) {
  return __gen_ocl_internal_asin(x);
}

OVERLOADABLE float asinpi(float x) {
  return __gen_ocl_internal_asinpi(x);
}

OVERLOADABLE float asinh(float x) {
  if (__ocl_math_fastpath_flag)
    return __gen_ocl_internal_fastpath_asinh(x);

  return __gen_ocl_internal_asinh(x);
}

OVERLOADABLE float tanpi(float x) {
  return __gen_ocl_internal_tanpi(x);
}

OVERLOADABLE float tanh(float x) {
  if (__ocl_math_fastpath_flag)
    return __gen_ocl_internal_fastpath_tanh(x);

  return __gen_ocl_internal_tanh(x);
}

OVERLOADABLE float atan(float x) {
  return __gen_ocl_internal_atan(x);
}

OVERLOADABLE float atan2(float y, float x) {
  return __gen_ocl_internal_atan2(y, x);
}

OVERLOADABLE float atan2pi(float y, float x) {
  return __gen_ocl_internal_atan2pi(y, x);
}

OVERLOADABLE float atanpi(float x) {
  return __gen_ocl_internal_atanpi(x);
}

OVERLOADABLE float atanh(float x) {
  if (__ocl_math_fastpath_flag)
    return __gen_ocl_internal_fastpath_atanh(x);

  return __gen_ocl_internal_atanh(x);
}

OVERLOADABLE float cbrt(float x) {
  if (__ocl_math_fastpath_flag)
    return __gen_ocl_internal_fastpath_cbrt(x);

  return __gen_ocl_internal_cbrt(x);
}

OVERLOADABLE float rint(float x) {
  return __gen_ocl_internal_rint(x);
}

OVERLOADABLE float copysign(float x, float y) {
  return __gen_ocl_internal_copysign(x, y);
}

OVERLOADABLE float erf(float x) {
  return __gen_ocl_internal_erf(x);
}

OVERLOADABLE float erfc(float x) {
  return __gen_ocl_internal_erfc(x);
}

OVERLOADABLE float fmod (float x, float y) {
  if (__ocl_math_fastpath_flag)
    return __gen_ocl_internal_fastpath_fmod(x, y);

  return __gen_ocl_internal_fmod(x, y);
}

OVERLOADABLE float remainder(float x, float p) {
  if (__ocl_math_fastpath_flag)
    return __gen_ocl_internal_fastpath_remainder(x, p);

  return __gen_ocl_internal_remainder(x, p);
}

OVERLOADABLE float ldexp(float x, int n) {
  if (x == 0.0f) x = __gen_ocl_internal_copysign(0.0f, x);
  return __gen_ocl_internal_ldexp(x, n);
}

CONST OVERLOADABLE float __gen_ocl_mad(float a, float b, float c) __asm("llvm.fma" ".f32");
CONST float __gen_ocl_fmax(float a, float b);
CONST float __gen_ocl_fmin(float a, float b);

OVERLOADABLE float mad(float a, float b, float c) {
  return __gen_ocl_mad(a, b, c);
}

OVERLOADABLE float __gen_ocl_internal_fmax(float a, float b) { return max(a,b); }
OVERLOADABLE float __gen_ocl_internal_fmin(float a, float b) { return min(a,b); }
OVERLOADABLE float __gen_ocl_internal_maxmag(float x, float y) {
  float a = __gen_ocl_fabs(x), b = __gen_ocl_fabs(y);
  return a > b ? x : b > a ? y : max(x, y);
}
OVERLOADABLE float __gen_ocl_internal_minmag(float x, float y) {
  float a = __gen_ocl_fabs(x), b = __gen_ocl_fabs(y);
  return a < b ? x : b < a ? y : min(x, y);
}
OVERLOADABLE float __gen_ocl_internal_fdim(float x, float y) {
  if(isnan(x))
    return x;
  if(isnan(y))
    return y;
  return x > y ? (x - y) : +0.f;
}
/*
 * the pow/pown high precision implementation are copied from msun library.
 * Conversion to float by Ian Lance Taylor, Cygnus Support, ian@cygnus.com.
 */

/*
 * ====================================================
 * Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
 *
 * Developed at SunPro, a Sun Microsystems, Inc. business.
 * Permission to use, copy, modify, and distribute this
 * software is freely granted, provided that this notice
 * is preserved.
 * ====================================================
 */

/* log2(a) for a >= 0, the sum of the result and *low has about 30 right bits */
INLINE float __gen_ocl_log2_sum(float a, float *low) {
  /* a = 2^k * m, sqrt(0.5) <= m < sqrt(2) */
  int i = as_int(a), k = (i - 0x3f3504f3) >> 23;
  float m = as_float(i - (k << 23)), f = m - 1.0f, g = m + 1.0f;
  /* s + s_low = f / (m + 1), log2(m) = 2 / log(2) * atanh(s) */
  float r = __gen_ocl_rcp(g), s = f * r, z = s * s;
  float s_low = mad(-s, m - (g - 1.0f), mad(-s, g, f)) * r;
  float q = mad(0x1.745d18p-4f, z, 0x1.c71c72p-4f);
  q = mad(q, z, 0x1.24924ap-3f);
  q = mad(q, z, 0x1.99999ap-3f);
  q = mad(q, z, 0x1.555556p-2f);
  float p = s * 0x1.715476p+1f;
  float p_low = mad(s, 0x1.4ae0c0p-25f, mad(s, 0x1.715476p+1f, -p));
  p_low = mad(p, q * z, mad(s_low, 0x1.715476p+1f, p_low));
  /* k + p + p_low */
  float sum = p + p_low, whole = k, h = whole + sum;
  p_low = (p_low - (sum - p)) + (sum - (h - whole));
  bool normal = as_uint(i - 0x00800000) < 0x7f000000u;
  *low = normal ? p_low : 0.0f;
  return normal ? h : native_log2(a);
}

/* log2(a) * y for a >= 0 and |y| <= 2^40, the sum of the result and *low */
INLINE float __gen_ocl_pow_log2(float a, float y, float *low) {
  float l_low, l = __gen_ocl_log2_sum(a, &l_low);
  float h = min(y * l, __GEN_OCL_EXP2_MAX);
  *low = mad(y, l_low, mad(y, l, -h));
  return h;
}

/* Beyond that the result is 0, 1 or infinite, and 2^40 is as even as infinity */
INLINE float __gen_ocl_pow_limit(float y) {
  return __gen_ocl_fabs(y) > 0x1p40f ? __gen_ocl_internal_copysign(0x1p40f, y) : y;
}

OVERLOADABLE float __gen_ocl_internal_pow(float x, float y) {
  float n = __gen_ocl_pow_limit(y), pairs = __gen_ocl_fabs(n) * 0.5f;
  float low, h = __gen_ocl_pow_log2(__gen_ocl_fabs(x), n, &low);
  float r = __gen_ocl_exp2_sum(h, low * M_LN2_F);
  uint odd = pairs - __gen_ocl_rndd(pairs) == 0.5f ? 0x80000000u : 0u;
  r = as_float(as_uint(r) | (as_uint(x) & odd));
  r = ((x < 0.0f) & (x != -INFINITY) & (n != __gen_ocl_rndd(n))) ? NAN : r;
  return ((x == 1.0f) | (y == 0.0f)) ? 1.0f : r;
}

OVERLOADABLE float tgamma (float x)
{
  /* based on glibc __ieee754_gammaf_r by Ulrich Drepper <drepper@cygnus.com> */

  unsigned int hx;
  GEN_OCL_GET_FLOAT_WORD(hx,x);
  if (hx == 0xff800000)
    {
      /* x == -Inf.  According to ISO this is NaN.  */
      return NAN;
    }
  if ((hx & 0x7f800000) == 0x7f800000)
    {
      /* Positive infinity (return positive infinity) or NaN (return
	 NaN).  */
      return x;
    }
  if (x < 0.0f && __gen_ocl_internal_floor (x) == x)
    {
      /* integer x < 0 */
      return NAN;
    }

  if (x >= 36.0f)
    {
      /* Overflow.  */
      return INFINITY;
    }
  else if (x <= 0.0f && x >= -FLT_EPSILON / 4.0f)
    {
      return 1.0f / x;
    }
  else
    {
      float sinpix = __gen_ocl_internal_sinpi(x);
      if (x <= -42.0f)
	/* Underflow.  */
	{return 0.0f * sinpix /*for sign*/;}
      int exp2_adj = 0;
      float x_abs = __gen_ocl_fabs(x);
      float gam0;

      if (x_abs < 4.0f) {
        /* gamma = exp(lgamma) is only accurate for small lgamma */
        float prod,x_adj;
        if (x_abs < 0.5f) {
          prod = 1.0f / x_abs;
          x_adj = x_abs + 1.0f;
        } else if (x_abs <= 1.5f) {
          prod = 1.0f;
          x_adj = x_abs;
        } else if (x_abs < 2.5f) {
          x_adj = x_abs - 1.0f;
          prod = x_adj;
        } else {
          x_adj = x_abs - 2.0f;
          prod = x_adj * (x_abs - 1.0f);
        }
        gam0 = __gen_ocl_internal_exp (lgamma (x_adj)) * prod;
      }
      else {
        /* Compute gamma (X) using Stirling's approximation,
  	 starting by computing pow (X, X) with a power of 2
  	 factored out to avoid intermediate overflow.  */
        float x_int = __gen_ocl_internal_round (x_abs);
        float x_frac = x_abs - x_int;
        int x_log2;
	 float x_mant;
	 bool skip = false;
	 if (isnan(x_abs) || isinf(x_abs)) {
	  x_log2 = 0;
	  x_mant = x_abs;
	  skip = true;
	 }

	 uint u = as_uint(x_abs);
	 uint a = u & 0x7FFFFFFFu;
	 if (a == 0) {
	  x_log2 = 0;
	  x_mant = x_abs;
	  skip = true;
	 }
	 if (a >= 0x800000 && !skip) {
	  x_log2 = (a >> 23) - 126;
	  x_mant = as_float((u & (0x807FFFFFu)) | 0x3F000000);
	  skip = true;
	 }

	 int e = -126;
	 if(!skip)
	 {
		while (a < 0x400000) {
		  e --;
		  a <<= 1;
		}
		a <<= 1;
		x_log2 = e;
		x_mant = as_float((a & (0x807FFFFFu)) | (u & 0x80000000u) | 0x3F000000);
	 }

        if (x_mant < M_SQRT1_2_F)
          {
          x_log2--;
          x_mant *= 2.0f;
          }
        exp2_adj = x_log2 * (int) x_int;
        float ret = (__gen_ocl_internal_pow(x_mant, x_abs)
  		   * exp2 (x_log2 * x_frac)
  		   * __gen_ocl_internal_exp (-x_abs)
  		   * sqrt (2.0f * M_PI_F / x_abs) );

        float x2 = x_abs * x_abs;
        float bsum = (0x3.403404p-12f / x2 -0xb.60b61p-12f) / x2 + 0x1.555556p-4f;
        gam0 = ret + ret * __gen_ocl_internal_expm1 (bsum / x_abs);
      }
      if (x > 0.0f) {return __gen_ocl_internal_ldexp (gam0, exp2_adj);}
      float gam1 = M_PI_F / (-x * sinpix * gam0);
      return __gen_ocl_internal_ldexp (gam1, -exp2_adj);
    }
}
#undef BODY

float __gen_ocl_internal_pown(float x, int n) {
  float y = n, lost = n - convert_int_sat(y); /* the rounding error of y */
  float low, h = __gen_ocl_pow_log2(__gen_ocl_fabs(x), y, &low);
  float r = __gen_ocl_exp2_sum(h, mad(lost * __gen_ocl_rcp(y), h, low) * M_LN2_F);
  r = as_float(as_uint(r) | (as_uint(x) & ((uint)n << 31)));
  return n == 0 ? 1.0f : r;
}

OVERLOADABLE float hypot(float x, float y) {
  if (__ocl_math_fastpath_flag)
    return __gen_ocl_internal_fastpath_hypot(x, y);

  float a = max(__gen_ocl_fabs(x), __gen_ocl_fabs(y));
  /* a power of 2 brings the larger one near 1 */
  int e = min(as_int(a) & 0x7f800000, 0x7e800000);
  float scale = as_float(0x7f000000 - e);
  x *= scale;
  y *= scale;
  float r = __gen_ocl_sqrt(mad(x, x, y * y)) * as_float(e);
  return a == INFINITY ? a : r;
}

OVERLOADABLE float powr(float x, float y) {
  if (__gen_ocl_is_easy_power(y))
    return x < 0.0f ? NAN : __gen_ocl_easy_power(__gen_ocl_fabs(x), y);
  if (__ocl_math_fastpath_flag)
    return __gen_ocl_pow(x,y);

  float low, h = __gen_ocl_pow_log2(x, __gen_ocl_pow_limit(y), &low);
  float r = __gen_ocl_exp2_sum(h, low * M_LN2_F);
  return ((x == 1.0f) & (__gen_ocl_fabs(y) == INFINITY)) ? NAN : r;
}

OVERLOADABLE float pown(float x, int n) {
  if (__gen_ocl_is_easy_power(n))
    return __gen_ocl_easy_power(x, n);
  if (__ocl_math_fastpath_flag) {
    if (x == 0.f && n == 0)
      return 1.f;
    if (x < 0.f && (n&1) )
      return -powr(-x, n);
    return powr(x, n);
  }
  return __gen_ocl_internal_pown(x, n);
}

OVERLOADABLE float pow(float x, float y) {
  if (__gen_ocl_is_easy_power(y))
    return __gen_ocl_easy_power(x, y);
  if (!__ocl_math_fastpath_flag)
    return __gen_ocl_internal_pow(x,y);
  else {
    int n;
    if (x == 0.f && y == 0.f)
      return 1.f;
    if (x >= 0.f)
      return powr(x, y);
    n = y;
    if ((float)n == y)//is exact integer
      return pown(x, n);
    return NAN;
  }
}

OVERLOADABLE float rootn(float x, int n) {
  float y = __gen_ocl_rcp((float)n), a = __gen_ocl_fabs(x), r;
  if (__ocl_math_fastpath_flag)
    r = __gen_ocl_pow(a, y);
  else {
    float low, h = __gen_ocl_pow_log2(a, y, &low);
    low = mad(mad(-y, (float)n, 1.0f), h, low); /* y is not exactly 1 / n */
    r = __gen_ocl_exp2_sum(h, low * M_LN2_F);
  }
  r = as_float(as_uint(r) | (as_uint(x) & ((uint)n << 31)));
  return ((n == 0) | ((x < 0.0f) & !(n & 1))) ? NAN : r;
}

OVERLOADABLE float fabs(float x) {
  return __gen_ocl_internal_fabs(x);
}

OVERLOADABLE float trunc(float x) {
  return  __gen_ocl_internal_trunc(x);
}

OVERLOADABLE float round(float x) {
  return __gen_ocl_internal_round(x);
}

OVERLOADABLE float floor(float x) {
  return __gen_ocl_internal_floor(x);
}

OVERLOADABLE float ceil(float x) {
  return __gen_ocl_internal_ceil(x);
}

OVERLOADABLE float log(float x) {
  if (__ocl_math_fastpath_flag)
    return __gen_ocl_internal_fastpath_log(x);

  return  __gen_ocl_internal_log(x);
}

OVERLOADABLE float log2(float x) {
  if (__ocl_math_fastpath_flag)
    return __gen_ocl_internal_fastpath_log2(x);

  return  __gen_ocl_internal_log2(x);
}

OVERLOADABLE float log10(float x) {
  if (__ocl_math_fastpath_flag)
    return __gen_ocl_internal_fastpath_log10(x);

  return  __gen_ocl_internal_log10(x);
}

OVERLOADABLE float exp(float x) {
  if (__ocl_math_fastpath_flag)
    return __gen_ocl_internal_fastpath_exp(x);

  return __gen_ocl_internal_exp(x);
}

OVERLOADABLE float exp2(float x) {
  /* Use native instruction when it has enough precision, exp2 always */
  return native_exp2(x);
}

OVERLOADABLE float exp10(float x) {
  if (__ocl_math_fastpath_flag)
    return __gen_ocl_internal_fastpath_exp10(x);

  return  __gen_ocl_internal_exp10(x);
}

OVERLOADABLE float expm1(float x) {
  if (__ocl_math_fastpath_flag)
    return __gen_ocl_internal_fastpath_expm1(x);

  return  __gen_ocl_internal_expm1(x);
}

OVERLOADABLE float fmin(float a, float b) {
  return __gen_ocl_internal_fmin(a, b);
}

OVERLOADABLE float fmax(float a, float b) {
  return __gen_ocl_internal_fmax(a, b);
}

OVERLOADABLE float fma(float a, float b, float c) {
  return mad(a, b, c);
}

OVERLOADABLE float fdim(float x, float y) {
  return __gen_ocl_internal_fdim(x, y);
}

OVERLOADABLE float maxmag(float x, float y) {
  return __gen_ocl_internal_maxmag(x, y);
}

OVERLOADABLE float minmag(float x, float y) {
  return __gen_ocl_internal_minmag(x, y);
}

OVERLOADABLE float nextafter(float x, float y) {
  int hx, hy, ix, iy;
  hx = as_int(x);
  hy = as_int(y);
  ix = hx & 0x7fffffff;
  iy = hy & 0x7fffffff;
  if(ix == 0)
    ix = hx & 0x7fffff;
  if(iy == 0)
    iy = hy & 0x7fffff;
  if(ix>0x7f800000 || iy>0x7f800000)
    return x+y;
  if(hx == hy)
    return y;
  if(ix == 0) {
    if(iy == 0)
      return y;
    else
      return as_float((hy&0x80000000) | 1);
  }
  if(hx >= 0) {
    if(hx > hy) {
      hx -= 1;
    } else {
      hx += 1;
    }
  } else {
    if(hy >= 0 || hx > hy){
      hx -= 1;
    } else {
      hx += 1;
    }
  }
  return as_float(hx);
}

OVERLOADABLE float half_cos(float x) {
  return (float)cos(x);
}
OVERLOADABLE float half_divide(float x, float y) {
  return (float)native_divide(x, y);
}
OVERLOADABLE float half_exp(float x) {
  return (float)native_exp(x);
}
OVERLOADABLE float half_exp2(float x){
  return (float)native_exp2(x);
}
OVERLOADABLE float half_exp10(float x){
  return (float)native_exp10(x);
}
OVERLOADABLE float half_log(float x){
  return (float)native_log(x);
}
OVERLOADABLE float half_log2(float x){
  return (float)native_log2(x);
}
OVERLOADABLE float half_log10(float x){
  return (float)native_log10(x);
}
OVERLOADABLE float half_powr(float x, float y){
  return (float)powr(x, y);
}
OVERLOADABLE float half_recip(float x){
  return (float)native_recip(x);
}
OVERLOADABLE float half_rsqrt(float x){
  return (float)native_rsqrt(x);
}
OVERLOADABLE float half_sin(float x){
  return (float)sin(x);
}
OVERLOADABLE float half_sqrt(float x){
  return (float)native_sqrt(x);
}
OVERLOADABLE float half_tan(float x){
  return (float)tan(x);
}
