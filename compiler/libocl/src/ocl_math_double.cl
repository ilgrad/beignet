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
 * The math functions for double.
 *
 * Most of them calculate with a pair of double numbers, a sum x + y with
 * |y| <= ulp(x) / 2: about 106 bits. fma() of the hardware makes that cheap. There
 * is one exponential function, one logarithm, one arc tangent and so on, which all
 * other functions share. The polynomials interpolate at the nodes of Chebyshev;
 * their relative error (of the result) is below 2^-55.
 */
#include "ocl_double.h"

#define FMA __builtin_fma
#define ABS __builtin_fabs
#define COPYSIGN __builtin_copysign
#define QNAN __builtin_nan("")
#define INFINITE __builtin_inf()
#define RINT __gen_ocl_rint_f64

double __gen_ocl_sqrt_f64(double);
double __gen_ocl_rint_f64(double);
double __gen_ocl_trunc_f64(double);
double __gen_ocl_floor_f64(double);
double __gen_ocl_ceil_f64(double);
double __gen_ocl_round_f64(double);
double __gen_ocl_rem_f64(double, double);

/* a + b z + c z^2 ... */
#define P2(z, a, b) FMA(b, z, a)
#define P3(z, a, ...) FMA(P2(z, __VA_ARGS__), z, a)
#define P4(z, a, ...) FMA(P3(z, __VA_ARGS__), z, a)
#define P5(z, a, ...) FMA(P4(z, __VA_ARGS__), z, a)
#define P6(z, a, ...) FMA(P5(z, __VA_ARGS__), z, a)
#define P7(z, a, ...) FMA(P6(z, __VA_ARGS__), z, a)
#define P8(z, a, ...) FMA(P7(z, __VA_ARGS__), z, a)
#define P9(z, a, ...) FMA(P8(z, __VA_ARGS__), z, a)
#define P10(z, a, ...) FMA(P9(z, __VA_ARGS__), z, a)
#define P11(z, a, ...) FMA(P10(z, __VA_ARGS__), z, a)
#define P12(z, a, ...) FMA(P11(z, __VA_ARGS__), z, a)
#define P13(z, a, ...) FMA(P12(z, __VA_ARGS__), z, a)
#define P14(z, a, ...) FMA(P13(z, __VA_ARGS__), z, a)
#define P15(z, a, ...) FMA(P14(z, __VA_ARGS__), z, a)
#define P16(z, a, ...) FMA(P15(z, __VA_ARGS__), z, a)
#define P17(z, a, ...) FMA(P16(z, __VA_ARGS__), z, a)
#define P18(z, a, ...) FMA(P17(z, __VA_ARGS__), z, a)
#define P19(z, a, ...) FMA(P18(z, __VA_ARGS__), z, a)
#define P20(z, a, ...) FMA(P19(z, __VA_ARGS__), z, a)
#define P21(z, a, ...) FMA(P20(z, __VA_ARGS__), z, a)

/////////////////////////////////////////////////////////////////////////////
// Pairs
/////////////////////////////////////////////////////////////////////////////
typedef double2 pair;

#define LN2 ((pair)(0x1.62e42fefa39efp-1, 0x1.abc9e3b39803fp-56))
#define LN10 ((pair)(0x1.26bb1bbb55516p+1, -0x1.f48ad494ea3e9p-53))
#define LOG2_E ((pair)(0x1.71547652b82fep+0, 0x1.777d0ffda0d24p-56))
#define LOG10_E ((pair)(0x1.bcb7b1526e50ep-2, 0x1.95355baaafad3p-57))
#define PI ((pair)(0x1.921fb54442d18p+1, 0x1.1a62633145c07p-53))
#define PI_2 ((pair)(0x1.921fb54442d18p+0, 0x1.1a62633145c07p-54))
#define ONE_PI ((pair)(0x1.45f306dc9c883p-2, -0x1.6b01ec5417056p-56))

/* The exact sum, |a| >= |b| or a = 0 */
INLINE pair sum_ordered(double a, double b) {
  const double s = a + b;
  return (pair)(s, b - (s - a));
}
/* The exact sum */
INLINE pair sum(double a, double b) {
  const double s = a + b, t = s - a;
  return (pair)(s, (a - (s - t)) + (b - t));
}
/* The exact product */
INLINE pair product(double a, double b) {
  const double p = a * b;
  return (pair)(p, FMA(a, b, -p));
}
INLINE pair add(pair a, pair b) {
  const pair s = sum(a.x, b.x);
  return sum_ordered(s.x, s.y + (a.y + b.y));
}
INLINE pair times(pair a, double b) {
  const pair p = product(a.x, b);
  return sum_ordered(p.x, FMA(a.y, b, p.y));
}
INLINE pair multiply(pair a, pair b) {
  const pair p = product(a.x, b.x);
  return sum_ordered(p.x, FMA(a.x, b.y, FMA(a.y, b.x, p.y)));
}
/* 1 / b with 48 bits, |b| in the range of float */
INLINE double about_reciprocal(double b) {
  const double r = 1.0f / (float)b;
  return FMA(FMA(-b, r, 1.0), r, r);
}
/* 1 / b, wrong by one unit at most */
INLINE double fast_reciprocal(double b) {
  const double r = about_reciprocal(b);
  return FMA(FMA(-b, r, 1.0), r, r);
}
/* a / b, |b| in the range of float */
INLINE pair quotient(pair a, pair b) {
  const double r = about_reciprocal(b.x), q = a.x * r;
  return sum_ordered(q, (FMA(-q, b.x, a.x) + FMA(-q, b.y, a.y)) * r);
}
/* sqrt(a), a.x = 0 or >= 2^-100 */
INLINE pair root(pair a) {
  const double s = __gen_ocl_sqrt_f64(a.x);
  return (pair)(s, a.x == 0 ? 0 : (FMA(-s, s, a.x) + a.y) * (0.5f / (float)s));
}

/////////////////////////////////////////////////////////////////////////////
// Exponential functions
/////////////////////////////////////////////////////////////////////////////

/* y * 2^e, y near 1, |e| <= 2000 */
INLINE double scale_result(double y, int e) {
  const int part = e >> 1;
  return y * power2(part) * power2(e - part);
}

/* e^(a.x + a.y) = (1 + result) * 2^exponent. Beyond +-1100 the result does not matter. */
INLINE pair exp_rest(pair a, int *exponent) {
  const double x = a.x > 1100 ? 1100 : a.x < -1100 ? -1100 : a.x;
  const double k = RINT(x * LOG2_E.x);
  const double r = FMA(-k, LN2.x, x); // exact
  const double t = x == a.x ? FMA(-k, LN2.y, a.y) : 0;
  const double p = P11(r, 0x1.0000000000000p-1, 0x1.5555555555557p-3, 0x1.5555555555556p-5, 0x1.111111110ff87p-7,
                       0x1.6c16c16c16212p-10, 0x1.a01a01aca0134p-13, 0x1.a01a01a741b3cp-16, 0x1.71ddffef9e7b1p-19,
                       0x1.27e4da1a3bf04p-22, 0x1.af52906239de4p-26, 0x1.1f75aba0b1e2ep-29);
  *exponent = (int)k;
  const double q = r * r * p;
  return (pair)(r, q + FMA(t, r + q, t)); // e^r - 1 + t e^r
}
INLINE double exp_pair(pair a, int *exponent) {
  const pair r = exp_rest(a, exponent);
  return 1 + (r.x + r.y);
}
/* e^a * 2^more */
INLINE double exp_scaled(pair a, int more) {
  int e;
  const double y = exp_pair(a, &e);
  return scale_result(y, e + more);
}

OVERLOADABLE double exp(double x) { return exp_scaled((pair)(x, 0), 0); }
OVERLOADABLE double exp10(double x) {
  x = x > 400 ? 400 : x < -400 ? -400 : x;
  return exp_scaled(times(LN10, x), 0);
}
OVERLOADABLE double exp2(double x) {
  x = x > 1100 ? 1100 : x < -1100 ? -1100 : x;
  const double k = RINT(x);
  return exp_scaled(times(LN2, x - k), (int)k);
}
OVERLOADABLE double expm1(double x) {
  if (x > 40) return exp(x);
  int e;
  const pair r = exp_rest((pair)(x < -40 ? -40 : x, 0), &e), q = sum_ordered(r.x, r.y);
  const double unit = power2(e);
  const pair s = sum(unit, -1);
  const pair t = sum(s.x, unit * q.x);
  return ABS(x) < 0x1p-54 ? x : t.x + (t.y + (s.y + unit * q.y));
}
OVERLOADABLE double sinh(double x) {
  const double a = ABS(x), z = x * x;
  if (a < 1)
    return FMA(x * z, P8(z, 0x1.5555555555555p-3, 0x1.1111111111111p-7, 0x1.a01a01a019fffp-13, 0x1.71de3a556fbfdp-19,
                         0x1.ae645678ea417p-26, 0x1.612467ffd0251p-33, 0x1.ae775423a3f88p-41, 0x1.99fcc5959506bp-49), x);
  return COPYSIGN(exp_scaled((pair)(a, 0), -1) - exp_scaled((pair)(-a, 0), -1), x);
}
OVERLOADABLE double cosh(double x) {
  const double a = ABS(x);
  return exp_scaled((pair)(a, 0), -1) + exp_scaled((pair)(-a, 0), -1);
}
OVERLOADABLE double tanh(double x) {
  const double a = ABS(x), t = expm1(a > 20 ? 40 : 2 * a);
  return a < 0x1p-28 ? x : COPYSIGN(t / (t + 2), x);
}

/////////////////////////////////////////////////////////////////////////////
// Logarithms
/////////////////////////////////////////////////////////////////////////////

/* log(x), 0 <= x <= inf. The error is 2^-64 of the result. */
INLINE pair log_pair(double x) {
  int e;
  double m = mantissa(x, &e);
  if (m > 0x1.6a09e667f3bcdp+0) { // sqrt(2)
    m *= 0.5;
    e++;
  }
  // log(m) = 2 atanh(s) = 2s + s^3 (2/3 + 2/5 s^2 ...), s = (m - 1) / (m + 1)
  const double f = m - 1, d = m + 1;
  const pair s = quotient((pair)(f, 0), (pair)(d, m - (d - 1)));
  const pair z = multiply(s, s);
  const pair c = sum_ordered(0x1.5555555555555p-1,
                             z.x * P8(z.x, 0x1.999999999999ap-2, 0x1.2492492492537p-2, 0x1.c71c71c6e441bp-3,
                                      0x1.745d17802c2c5p-3, 0x1.3b139383219ecp-3, 0x1.11194432dbb5fp-3,
                                      0x1.df6309497fd78p-4, 0x1.e1390904a24bap-4));
  const pair t = multiply(multiply(s, z), (pair)(c.x, c.y + 0x1.5555555555555p-55));
  const pair l = sum_ordered(2 * s.x, t.x);
  const pair p = times(LN2, e);
  const pair r = sum_ordered(p.x, l.x);
  const pair y = sum_ordered(r.x, r.y + (l.y + (p.y + (t.y + 2 * s.y))));
  return x == 0 ? (pair)(-INFINITE, 0) : BITS(x) >= INF ? (pair)(x, 0) : y;
}
/* log(a.x + a.y), 2^-60 < a.x < 2^60 */
INLINE pair log_sum(pair a) {
  const pair l = log_pair(a.x);
  return sum_ordered(l.x, FMA(a.y, about_reciprocal(a.x), l.y));
}
/* x is NaN if there is no logarithm */
INLINE double positive(double x) { return x < 0 ? QNAN : x; }

OVERLOADABLE double log(double x) { return log_pair(positive(x)).x; }
OVERLOADABLE double log2(double x) {
  const pair l = log_pair(positive(x));
  return ABS(l.x) < INFINITE ? multiply(l, LOG2_E).x : l.x;
}
OVERLOADABLE double log10(double x) {
  const pair l = log_pair(positive(x));
  return ABS(l.x) < INFINITE ? multiply(l, LOG10_E).x : l.x;
}
OVERLOADABLE double log1p(double x) {
  if (x > 0x1p60) return log(x);
  if (!(x > -1)) return x == -1 ? -INFINITE : QNAN;
  return ABS(x) < 0x1p-54 ? x : log_sum(sum(1, x)).x;
}
OVERLOADABLE double asinh(double x) {
  const double a = ABS(x), b = a < 0x1p30 ? a : 0;
  const pair t = product(b, b), u = sum(1, t.x);
  const pair s = root((pair)(u.x, u.y + t.y)), v = sum(s.x, b);
  // For large x it is log(2x)
  const pair w = b == a ? (pair)(v.x, v.y + s.y) : (pair)(1, 0);
  const pair l = add(b == a ? log_sum(w) : log_pair(a), b == a ? (pair)(0, 0) : LN2);
  return a < 0x1p-28 || !(a < INFINITE) ? x : COPYSIGN(l.x, x);
}
OVERLOADABLE double acosh(double x) {
  if (!(x >= 1)) return QNAN;
  if (x >= 0x1p30) return x < INFINITE ? add(log_pair(x), LN2).x : x;
  const pair t = product(x, x), u = sum(t.x, -1);
  const pair s = root(sum_ordered(u.x, u.y + t.y)), v = sum(x, s.x);
  return log_sum((pair)(v.x, v.y + s.y)).x;
}
OVERLOADABLE double atanh(double x) {
  const double a = ABS(x);
  if (!(a < 1)) return a == 1 ? COPYSIGN(INFINITE, x) : QNAN;
  const pair l = log_sum(quotient(sum(1, a), sum(1, -a)));
  return a < 0x1p-28 ? x : COPYSIGN(0.5 * l.x, x);
}

/////////////////////////////////////////////////////////////////////////////
// Powers
/////////////////////////////////////////////////////////////////////////////

/* |x|^y. NaN for 0^0, inf^0 and 1^inf */
INLINE double power(double x, double y) {
  const pair l = log_pair(ABS(x)), p = product(l.x, y);
  return exp_scaled((pair)(p.x, FMA(l.y, y, p.y)), 0);
}

OVERLOADABLE double powr(double x, double y) { return x < 0 ? QNAN : power(x, y); }
OVERLOADABLE double pow(double x, double y) {
  if (y == 0 || x == 1) return 1;
  if (x == -1 && ABS(y) == INFINITE) return 1;
  const double r = power(x, y);
  const bool integer = RINT(y) == y, odd = integer && RINT(0.5 * y) != 0.5 * y;
  if (x < 0 && !integer && x > -INFINITE) return QNAN;
  return odd ? COPYSIGN(r, x) : r;
}
OVERLOADABLE double pown(double x, int n) { return pow(x, (double)n); }
OVERLOADABLE double rootn(double x, int n) {
  if (n == 0 || (x < 0 && !(n & 1))) return QNAN;
  const pair l = log_pair(ABS(x));
  const double r = exp_scaled(ABS(l.x) < INFINITE ? quotient(l, (pair)(n, 0)) : n < 0 ? -l : l, 0);
  return n & 1 ? COPYSIGN(r, x) : r;
}
OVERLOADABLE double cbrt(double x) {
  if (x == 0 || !(ABS(x) < INFINITE)) return x;
  int e;
  double m = mantissa(x, &e);
  const int third = (e + 3072) / 3 - 1024;
  m *= power2(e - 3 * third); // 1 <= m < 8
  // Newton: the first step gives 44 bits, the second one all
  double t = cbrt((float)m);
  const double c = 1 / (3.0f * (float)t * (float)t);
  t = FMA(-FMA(t * t, t, -m), c, t);
  t = FMA(-FMA(t * t, t, -m), c, t);
  return COPYSIGN(t * power2(third), x);
}
OVERLOADABLE double sqrt(double x) { return __gen_ocl_sqrt_f64(x); }
OVERLOADABLE double rsqrt(double x) {
  if (!(x > 0) || x == INFINITE) return x == 0 ? COPYSIGN(INFINITE, x) : x > 0 ? 0 : QNAN;
  int e;
  double m = mantissa(x, &e);
  if (e & 1) m *= 2;
  double r = __builtin_sqrtf(1.0f / (float)m);
  r = FMA(FMA(-m * r, r, 1.0), 0.5 * r, r);
  const pair p = product(m, r); // for the last step without any loss
  r = FMA(FMA(-p.x, r, 1.0) - p.y * r, 0.5 * r, r);
  return r * power2(-(e >> 1));
}
OVERLOADABLE double hypot(double x, double y) {
  const double a = ABS(x), b = ABS(y), high = a > b ? a : b, low = a > b ? b : a;
  if (a == INFINITE || b == INFINITE) return INFINITE;
  if (x != x || y != y) return QNAN;
  if (high == 0) return 0;
  int e;
  const double m = mantissa(high, &e), n = scale(low, -e);
  return scale(__gen_ocl_sqrt_f64(FMA(m, m, n * n)), e);
}

/////////////////////////////////////////////////////////////////////////////
// Trigonometric functions
/////////////////////////////////////////////////////////////////////////////

/* 2 / pi after 64 zero bits */
constant ulong two_over_pi_f64[] = {
  0, 0xa2f9836e4e441529UL, 0xfc2757d1f534ddc0UL, 0xdb6295993c439041UL, 0xfe5163abdebbc561UL,
  0xb7246e3a424dd2e0UL, 0x06492eea09d1921cUL, 0xfe1deb1cb129a73eUL, 0xe88235f52ebb4484UL, 0xe99c7026b45f7e41UL,
  0x3991d639835339f4UL, 0x9c845f8bbdf9283bUL, 0x1ff897ffde05980fUL, 0xef2f118b5a0a6d1fUL, 0x6d367ecf27cb09b7UL,
  0x4f463f669e5fea2dUL, 0x7527bac7ebe5f17bUL, 0x3d0739f78a5292eaUL, 0x6bfb5fb11f8d5d08UL, 0x56033046fc7b6babUL,
  0xf0cfbc209af4361dUL
};

/* The word of 64 bits from position BIT on */
INLINE ulong bits_from(int bit) {
  const int word = bit >> 6, shift = bit & 63;
  return shift ? (two_over_pi_f64[word] << shift) | (two_over_pi_f64[word + 1] >> (64 - shift)) : two_over_pi_f64[word];
}

/* x = n pi/2 + result, |result| <= pi/4, x >= 2^30 (Payne and Hanek) */
INLINE pair reduce_large(double x, int *n) {
  int e;
  mantissa(x, &e);
  const ulong m = (BITS(x) & 0x000fffffffffffffUL) | 0x0010000000000000UL; // x = m * 2^(e - 52)
  // Bits which only give a multiple of 4 are left out
  const int first = e - 52 - 2 + 64;
  const ulong w0 = bits_from(first), w1 = bits_from(first + 64), w2 = bits_from(first + 128);
  const ulong low = m * w2, middle = m * w1 + mul_hi(m, w2);
  const ulong high = m * w0 + mul_hi(m, w1) + (middle < m * w1 ? 1 : 0);
  // 2 bits for n, then the fraction. From 1/2 on it is n + 1 and a negative rest.
  ulong f0 = (high << 2) | (middle >> 62), f1 = (middle << 2) | (low >> 62);
  const bool negative = f0 >> 63;
  *n = (int)(high >> 62) + negative;
  if (negative) {
    f0 = ~f0 + (f1 == 0);
    f1 = -f1;
  }
  const pair h = sum_ordered((double)(uint)(f0 >> 32) * 0x1p-32, (double)(uint)f0 * 0x1p-64);
  const pair f = sum_ordered(h.x, h.y + ((double)(uint)(f1 >> 32) * 0x1p-96 + (double)(uint)f1 * 0x1p-128));
  const pair r = multiply(f, PI_2);
  return negative ? -r : r;
}

/* x = n pi/2 + result, |result| <= pi/4, x >= 0 */
INLINE pair reduce(double x, int *n) {
  if (x >= 0x1p30 && x < INFINITE) return reduce_large(x, n);
  const double k = RINT(x * 0x1.45f306dc9c883p-1);
  const pair p = product(k, PI_2.y);
  const pair r = sum(FMA(-k, PI_2.x, x), -p.x); // fma is exact
  *n = (int)k;
  return sum_ordered(r.x, FMA(k, 0x1.f1976b7ed8fbcp-110, r.y - p.y));
}

/* sin(r) and cos(r), |r| <= pi/4 */
INLINE double sin_part(pair r) {
  const double z = r.x * r.x;
  const double p = P7(z, -0x1.5555555555555p-3, 0x1.1111111111110p-7, -0x1.a01a01a0198dep-13, 0x1.71de3a5455b9ap-19,
                      -0x1.ae64540000f84p-26, 0x1.6121703ee57b1p-33, -0x1.ab0f25d21fd92p-41);
  return r.x + FMA(r.x * z, p, FMA(-0.5 * z, r.y, r.y));
}
INLINE double cos_part(pair r) {
  const double z = r.x * r.x, h = 0.5 * z, w = 1 - h;
  const double p = P6(z, 0x1.5555555555555p-5, -0x1.6c16c16c16944p-10, 0x1.a01a019f4671dp-16, -0x1.27e4fa0d3726cp-22,
                      0x1.1eeb5de1e2b95p-29, -0x1.9075bb669682cp-37);
  return w + (((1 - w) - h) + FMA(z * z, p, -r.x * r.y));
}
INLINE double negate_if(double x, int condition) { return as_double(BITS(x) ^ ((ulong)(uint)(condition != 0) << 63)); }

/* The result for n pi/2 + r */
INLINE double sin_quadrant(pair r, int n) { return negate_if(n & 1 ? cos_part(r) : sin_part(r), n & 2); }
INLINE pair sin_cos(pair r, int n) {
  const double s = sin_part(r), c = cos_part(r);
  return (pair)(negate_if(n & 1 ? c : s, n & 2), negate_if(n & 1 ? s : c, (n + 1) & 2));
}

OVERLOADABLE double sin(double x) {
  int n;
  const pair r = reduce(ABS(x), &n);
  return negate_if(sin_quadrant(r, n), HIGH(x) >> 31);
}
OVERLOADABLE double cos(double x) {
  int n;
  const pair r = reduce(ABS(x), &n);
  return sin_quadrant(r, n + 1);
}
OVERLOADABLE double tan(double x) {
  int n;
  const pair r = reduce(ABS(x), &n), t = sin_cos(r, n);
  return negate_if(t.x / t.y, HIGH(x) >> 31);
}

/* |x| = n / 2 + result / pi */
INLINE pair reduce_pi(double x, int *n) {
  x = ABS(x);
  x = FMA(-2.0, RINT(0.5 * x), x); // exact, |x| <= 1
  const double k = RINT(2 * x);
  *n = (int)k;
  return times(PI, FMA(-0.5, k, x));
}
OVERLOADABLE double sinpi(double x) {
  int n;
  const pair r = reduce_pi(x, &n);
  const double s = sin_quadrant(r, n);
  return COPYSIGN(1.0, x) * (s == 0 ? 0 : s);
}
OVERLOADABLE double cospi(double x) {
  int n;
  const pair r = reduce_pi(x, &n);
  const double c = sin_quadrant(r, n + 1);
  return c == 0 ? 0 : c;
}
OVERLOADABLE double tanpi(double x) {
  int n;
  const pair r = reduce_pi(x, &n), t = sin_cos(r, n);
  return COPYSIGN(1.0, x) * ((t.x == 0 ? 0 : t.x) / (t.y == 0 ? 0 : t.y));
}

/* atan(j / 8) */
constant double atan_high[] = {
  0, 0x1.fd5ba9aac2f6ep-4, 0x1.f5b75f92c80ddp-3, 0x1.6f61941e4def1p-2, 0x1.dac670561bb4fp-2,
  0x1.1e00babdefeb4p-1, 0x1.4978fa3269ee1p-1, 0x1.700a7c5784634p-1, 0x1.921fb54442d18p-1
};
constant double atan_low[] = {
  0, -0x1.cd37686760c17p-59, 0x1.8ab6e3cf7afbdp-57, -0x1.c63aae6f6e918p-56, 0x1.a2b7f222f65e2p-56,
  -0x1.928df287a668fp-58, 0x1.2419a87f2a458p-56, -0x1.8c34d25aadef6p-56, 0x1.1a62633145c07p-55
};

/* The angle of the point (x, |y|), from 0 to pi */
INLINE pair angle(double y, double x) {
  const double u = ABS(x), v = ABS(y);
  const bool steep = v > u;
  double a = steep ? u : v, b = steep ? v : u;
  if (b == 0) b = 1;
  if (b == INFINITE) {
    a = a == b;
    b = 1;
  }
  int e;
  b = mantissa(b, &e);
  a = scale(a, -e);
  // atan(a / b) = atan(c) + atan((a - c b) / (b + c a))
  const float j = __builtin_rintf(8.0f * (float)a / (float)b);
  const double c = 0.125f * j, d = FMA(c, a, b), n = FMA(-c, b, a), i = fast_reciprocal(d);
  double t = n * i;
  t = FMA(FMA(-t, d, n), i, t);
  const double z = t * t;
  const double p = P6(z, -0x1.5555555555555p-2, 0x1.9999999999939p-3, -0x1.249249244eee3p-3, 0x1.c71c6fa36be17p-4,
                      -0x1.74592846fb9dcp-4, 0x1.37bd563cbd794p-4);
  const pair s = sum_ordered(t, FMA(t * z, p, atan_low[(int)j]));
  const pair h = sum(atan_high[(int)j], s.x);
  const pair r = (pair)(h.x, h.y + s.y);
  // The other seven parts of the plane
  const bool left = HIGH(x) >> 31;
  const double turns = steep ? 1 : left ? 2 : 0;
  const pair w = sum_ordered(turns * PI_2.x, steep != left ? -r.x : r.x);
  const pair q = sum_ordered(w.x, w.y + FMA(turns, PI_2.y, steep != left ? -r.y : r.y));
  return x != x || y != y ? (pair)(QNAN, 0) : q;
}
INLINE pair pair_sign(pair a, double sign) { return HIGH(sign) >> 31 ? -a : a; }

OVERLOADABLE double atan(double x) { return COPYSIGN(angle(x, 1).x, x); }
OVERLOADABLE double atanpi(double x) { return COPYSIGN(multiply(angle(x, 1), ONE_PI).x, x); }
OVERLOADABLE double atan2(double y, double x) { return COPYSIGN(angle(y, x).x, y); }
OVERLOADABLE double atan2pi(double y, double x) { return COPYSIGN(multiply(angle(y, x), ONE_PI).x, y); }

/* asin(|x|) = turns * pi/2 - (result), for acos too */
INLINE pair asin_part(double x, bool *large) {
  const double a = ABS(x);
  *large = a > 0.5;
  // asin(a) = pi/2 - 2 asin(sqrt((1 - a) / 2))
  const pair s = *large ? root((pair)(0.5 - 0.5 * a, 0)) : (pair)(a, 0);
  const double z = *large ? 0.5 - 0.5 * a : a * a;
  const double p = P14(z, 0x1.5555555555555p-3, 0x1.3333333333396p-4, 0x1.6db6db6daa843p-5, 0x1.f1c71c7b7fc24p-6,
                       0x1.6e8ba0eab8ef7p-6, 0x1.1c4f035140cafp-6, 0x1.c98fc0359b439p-7, 0x1.7b0de2492bb89p-7,
                       0x1.3aea4ea1db5e3p-7, 0x1.338704721e746p-7, 0x1.6deed6fe9d326p-9, 0x1.4ab2c978dbf74p-6,
                       -0x1.4a2cf5781d0f5p-6, 0x1.eeb07b354236ep-6);
  const pair r = sum_ordered(s.x, FMA(s.x * z, p, s.y));
  return *large ? 2 * r : r;
}
INLINE pair asin_pair(double x) {
  bool large;
  const pair r = asin_part(x, &large);
  return large ? add(PI_2, -r) : r;
}
INLINE pair acos_pair(double x) {
  bool large;
  const pair r = asin_part(x, &large);
  if (large) return x < 0 ? add(PI, -r) : r;
  return add(PI_2, x < 0 ? r : -r);
}
OVERLOADABLE double asin(double x) { return COPYSIGN(asin_pair(x).x, x); }
OVERLOADABLE double asinpi(double x) { return COPYSIGN(multiply(asin_pair(x), ONE_PI).x, x); }
OVERLOADABLE double acos(double x) { return acos_pair(x).x; }
OVERLOADABLE double acospi(double x) { return multiply(acos_pair(x), ONE_PI).x; }

/////////////////////////////////////////////////////////////////////////////
// Error and gamma functions
/////////////////////////////////////////////////////////////////////////////

/* erf(x) for |x| <= 0.85 */
INLINE double erf_small(double x) {
  const double z = x * x;
  return FMA(x, P11(z, 0x1.06eba8214db68p-3, -0x1.812746b037996p-2, 0x1.ce2f21a03e6a5p-4, -0x1.b82ce31115e45p-6,
                    0x1.565bccceaece6p-8, -0x1.c02da73362bedp-11, 0x1.f9a18bc1eed26p-14, -0x1.f4b11a465fe5bp-17,
                    0x1.b829bfb8e1d57p-20, -0x1.50d5458362d5fp-23, 0x1.6d9bfdd730ed4p-27), x);
}
/* erfc(x) for x >= 0.5: e^(-x^2) * p(t) / (1 + 2x) with t = (x - 4) / (x + 4) */
INLINE double erfc_large(double x) {
  x = x > 28 ? 28 : x;
  const double t = quotient((pair)(x - 4, 0), sum(x, 4)).x;
  const double p = P21(t, 0x1.3ba5916e9fd7fp+0, -0x1.1df1ad154a270p-3, 0x1.f7f5df66fcb10p-7, 0x1.16ecefcfa3590p-4,
                       -0x1.9ddb23c3e2b84p-4, 0x1.7fee004e58265p-4, -0x1.0fb06dfee5e3ap-4, 0x1.3079eded2b09fp-5,
                       -0x1.09623866592eep-6, 0x1.49c67548c0745p-8, -0x1.8d4ab5b11fa60p-11, -0x1.a1e11de260823p-13,
                       0x1.3be22b0973e45p-13, -0x1.9920774ec9826p-16, -0x1.78dafdc180b09p-17, 0x1.7d1ee989ba842p-18,
                       0x1.4c70eb4028acfp-22, -0x1.a3bde9f5e1f3bp-21, 0x1.f5496f1f9732ap-25, 0x1.3e7c5811d447cp-24,
                       -0x1.372cc3b3de138p-27);
  const pair z = product(x, x);
  int e;
  const double y = exp_pair(-z, &e) * p * fast_reciprocal(FMA(2.0, x, 1.0));
  return scale_result(y, e);
}
OVERLOADABLE double erf(double x) {
  const double a = ABS(x);
  if (a < 0.85) return erf_small(x);
  return COPYSIGN(1 - erfc_large(a), x);
}
OVERLOADABLE double erfc(double x) {
  if (x < 0.5) {
    if (x > -0.85) return 1 - erf_small(x);
    return 2 - erfc_large(-x);
  }
  return erfc_large(x);
}

/* log(gamma(a)) = result - log(divisor), a > 0 */
INLINE pair log_gamma(pair a, pair *divisor) {
  // gamma(a) = gamma(a + 1) / a until the series of Stirling is good enough
  pair d = (pair)(1, 0);
  while (a.x < 8) {
    d = multiply(d, a);
    a = add(a, (pair)(1, 0));
  }
  *divisor = d;
  // (a - 1/2) log(a) - a + log(sqrt(2 pi)) + 1/(12 a) ...
  pair l = log_pair(a.x);
  const double i = a.x < 0x1p100 ? about_reciprocal(a.x) : 0;
  l.y = FMA(a.y, i, l.y);
  const double w = i * i;
  const double r = i * P7(w, 0x1.5555555555555p-4, -0x1.6c16c16c149f4p-9, 0x1.a01a017dcf9e1p-11, -0x1.38134d4f8896fp-11,
                          0x1.b92c33f9445e5p-11, -0x1.ef8d748aeb0f2p-10, 0x1.4bffc9d8b455bp-8);
  const pair s = multiply(add(l, (pair)(-1, 0)), add(a, (pair)(-0.5, 0)));
  const pair t = add(s, add((pair)(0x1.acfe390c97d69p-2, 0x1.3494bc9001442p-56), (pair)(r, 0)));
  return a.x < 0x1p1000 ? t : (pair)(s.x > 0x1p1000 && s.x < INFINITE ? s.x : INFINITE, 0);
}

OVERLOADABLE double tgamma(double x) {
  if (!(ABS(x) < INFINITE)) return x > 0 ? x : QNAN;
  if (ABS(x) < 0x1p-60) return 1 / x;
  const bool negative = x < 0;
  if (negative && RINT(x) == x) return QNAN;
  if (x > 180) return INFINITE;
  if (x < -190) return RINT(0.5 * __gen_ocl_floor_f64(x)) == 0.5 * __gen_ocl_floor_f64(x) ? 0.0 : -0.0;
  pair d;
  const pair l = log_gamma(negative ? sum(1, -x) : (pair)(x, 0), &d);
  int e;
  // gamma(x) = pi / (sin(pi x) gamma(1 - x))
  if (negative) d = quotient(times(d, PI.x), (pair)(sinpi(x), 0));
  const double y = exp_pair(negative ? -l : l, &e);
  int f; // the divisor may be large, the result subnormal
  const double m = mantissa(d.x, &f);
  return negative ? scale(COPYSIGN(y * m, d.x), e + f) : scale(y * reciprocal(m), e - f);
}

/* lgamma(center + x) / x for |x| <= 1/8 */
INLINE double lgamma_near(double x, bool two) {
#define C(ONE, TWO) (two ? TWO : ONE)
  return P14(x, C(-0x1.2788cfc6fb619p-1, 0x1.b0ee6072093cep-2), C(0x1.a51a6625307d3p-1, 0x1.4a34cc4a60fa6p-2),
             C(-0x1.9a4d55beab1e5p-2, -0x1.13e001a557606p-4), C(0x1.151322ac7d766p-2, 0x1.51322ac7d8483p-6),
             C(-0x1.a8b9c17b1ce7bp-3, -0x1.e404fc218f7bdp-8), C(0x1.5b40cb107ba02p-3, 0x1.7add6eadb6ddep-9),
             C(-0x1.2703a12dc071ap-3, -0x1.38ac5c2b4f66fp-10), C(0x1.010b360b410b2p-3, 0x1.0b36af859aa86p-11),
             C(-0x1.c8076612739c1p-4, -0x1.d3fd502f548d8p-13), C(0x1.9a02c9e3273a2p-4, 0x1.a127b46dd9629p-14),
             C(-0x1.7433f6fef601dp-4, -0x1.78d8fe83f7ea9p-15), C(0x1.551817f2bf4e5p-4, 0x1.5808c84de7c19p-16),
             C(-0x1.4ac07e9bd646bp-4, -0x1.409132e7976c5p-17), C(0x1.334060c870cf6p-4, 0x1.292e4dc497991p-18));
#undef C
}
INLINE double lgamma_sign(double x, int *sign) {
  const double a = ABS(x), half_floor = 0.5 * __gen_ocl_floor_f64(x);
  const bool negative = x < 0;
  *sign = 1;
  if (!(a < INFINITE)) return a;
  if (negative && RINT(x) == x) {
    *sign = 0;
    return INFINITE;
  }
  if (HIGH(x) >> 31 && (!negative || RINT(half_floor) != half_floor)) *sign = -1;
  if (a < 0x1p-60) return -log(a);
  const bool two = x > 1.5;
  const double u = x - (two ? 2 : 1);
  if (ABS(u) <= 0.125) return u * lgamma_near(u, two);
  pair d;
  pair l = log_gamma(negative ? sum(1, -x) : (pair)(x, 0), &d);
  if (negative) {
    d = quotient(times(d, PI.x), (pair)(ABS(sinpi(x)), 0));
    l = -l;
    return add(l, log_pair(d.x)).x;
  }
  return l.x < INFINITE ? add(l, -log_sum(d)).x : l.x;
}
OVERLOADABLE double lgamma(double x) {
  int sign;
  return lgamma_sign(x, &sign);
}

/////////////////////////////////////////////////////////////////////////////
// Parts of numbers
/////////////////////////////////////////////////////////////////////////////
OVERLOADABLE double fabs(double x) { return ABS(x); }
OVERLOADABLE double copysign(double x, double y) { return COPYSIGN(x, y); }
OVERLOADABLE double rint(double x) { return __gen_ocl_rint_f64(x); }
OVERLOADABLE double trunc(double x) { return __gen_ocl_trunc_f64(x); }
OVERLOADABLE double floor(double x) { return __gen_ocl_floor_f64(x); }
OVERLOADABLE double ceil(double x) { return __gen_ocl_ceil_f64(x); }
OVERLOADABLE double round(double x) { return __gen_ocl_round_f64(x); }
OVERLOADABLE double fma(double a, double b, double c) { return FMA(a, b, c); }
OVERLOADABLE double mad(double a, double b, double c) { return FMA(a, b, c); }
OVERLOADABLE double fmin(double x, double y) { return x <= y || y != y ? x : y; }
OVERLOADABLE double fmax(double x, double y) { return x >= y || y != y ? x : y; }
OVERLOADABLE double fdim(double x, double y) { return x != x || y != y ? QNAN : x > y ? x - y : 0; }
OVERLOADABLE double maxmag(double x, double y) { return ABS(x) > ABS(y) ? x : ABS(y) > ABS(x) ? y : fmax(x, y); }
OVERLOADABLE double minmag(double x, double y) { return ABS(x) < ABS(y) ? x : ABS(y) < ABS(x) ? y : fmin(x, y); }
OVERLOADABLE double nan(ulong code) { return as_double(0x7ff8000000000000UL | (code >> 13)); }
OVERLOADABLE double fmod(double x, double y) { return __gen_ocl_rem_f64(x, y); }
OVERLOADABLE double ldexp(double x, int n) { return scale(x, n); }
OVERLOADABLE int ilogb(double x) {
  int e;
  mantissa(x, &e);
  return x == 0 ? FP_ILOGB0 : x != x ? FP_ILOGBNAN : ABS(x) == INFINITE ? INT_MAX : e;
}
OVERLOADABLE double logb(double x) {
  int e;
  mantissa(x, &e);
  return x == 0 ? -INFINITE : ABS(x) < INFINITE ? (double)e : ABS(x);
}
OVERLOADABLE double nextafter(double x, double y) {
  if (x != x || y != y) return QNAN;
  if (x == y) return y;
  if (x == 0) return COPYSIGN(0x1p-1074, y);
  return as_double(BITS(x) + ((x < y) == (x > 0) ? 1L : -1L));
}

INLINE double remainder_quotient(double x, double y, int *quotient) {
  const double a = ABS(x), b = ABS(y);
  *quotient = 0;
  if (!(a < INFINITE) || !(b > 0)) return QNAN;
  uint q = 0;
  double r = a < b ? a : __gen_ocl_rest_f64(a, b, &q);
  if (r > b - r || (r == b - r && (q & 1))) {
    r -= b;
    q++;
  }
  q &= 127;
  *quotient = (HIGH(x) ^ HIGH(y)) >> 31 ? -(int)q : (int)q;
  return negate_if(r, HIGH(x) >> 31);
}
OVERLOADABLE double remainder(double x, double y) {
  int q;
  return remainder_quotient(x, y, &q);
}

#define DEF(SPACE) \
  OVERLOADABLE double lgamma_r(double x, SPACE int *sign) { \
    int s; \
    const double r = lgamma_sign(x, &s); \
    *sign = s; \
    return r; \
  } \
  OVERLOADABLE double sincos(double x, SPACE double *cosval) { \
    int n; \
    const pair r = reduce(ABS(x), &n), t = sin_cos(r, n); \
    *cosval = t.y; \
    return negate_if(t.x, HIGH(x) >> 31); \
  } \
  OVERLOADABLE double frexp(double x, SPACE int *exponent) { \
    int e; \
    const double m = 0.5 * mantissa(x, &e); \
    const bool number = x != 0 && ABS(x) < INFINITE; \
    *exponent = number ? e + 1 : 0; \
    return number ? COPYSIGN(m, x) : x; \
  } \
  OVERLOADABLE double modf(double x, SPACE double *integer) { \
    const double i = trunc(x); \
    *integer = i; \
    return COPYSIGN(ABS(x) == INFINITE ? 0 : x - i, x); \
  } \
  OVERLOADABLE double fract(double x, SPACE double *integer) { \
    const double i = floor(x), r = x - i; \
    *integer = i; \
    return ABS(x) == INFINITE ? COPYSIGN(0, x) : r >= 1 ? 0x1.fffffffffffffp-1 : x == 0 ? x : r; \
  } \
  OVERLOADABLE double remquo(double x, double y, SPACE int *quotient) { \
    int q; \
    const double r = remainder_quotient(x, y, &q); \
    *quotient = q; \
    return r; \
  }
DEF(global)
DEF(local)
DEF(private)
#undef DEF

/////////////////////////////////////////////////////////////////////////////
// Common and geometric functions
/////////////////////////////////////////////////////////////////////////////
OVERLOADABLE double step(double edge, double x) { return x < edge ? 0 : 1; }
OVERLOADABLE double max(double a, double b) { return a < b ? b : a; }
OVERLOADABLE double min(double a, double b) { return b < a ? b : a; }
OVERLOADABLE double mix(double x, double y, double a) { return FMA(y - x, a, x); }
OVERLOADABLE double clamp(double v, double l, double u) { return min(max(v, l), u); }
OVERLOADABLE double degrees(double radians) { return 0x1.ca5dc1a63c1f8p+5 * radians; }
OVERLOADABLE double radians(double degrees) { return 0x1.1df46a2529d39p-6 * degrees; }
OVERLOADABLE double smoothstep(double e0, double e1, double x) {
  x = clamp((x - e0) / (e1 - e0), 0.0, 1.0);
  return x * x * (3 - 2 * x);
}
OVERLOADABLE double sign(double x) { return x != x ? 0 : x == 0 ? x : COPYSIGN(1.0, x); }

OVERLOADABLE double dot(double x, double y) { return x * y; }
OVERLOADABLE double dot(double2 x, double2 y) { return FMA(x.x, y.x, x.y * y.y); }
OVERLOADABLE double dot(double3 x, double3 y) { return FMA(x.z, y.z, dot(x.xy, y.xy)); }
OVERLOADABLE double dot(double4 x, double4 y) { return FMA(x.w, y.w, dot(x.xyz, y.xyz)); }

/* A factor to keep the squares in the range of double */
INLINE double range_factor(double x) { return x > 0x1p500 ? 0x1p-600 : x < 0x1p-450 ? 0x1p600 : 1; }
/* If a part is infinite, normalize() counts it as 1 or -1 and the others as 0. */
INLINE_OVERLOADABLE double largest(double2 x) { return fmax(ABS(x.x), ABS(x.y)); }
INLINE_OVERLOADABLE double largest(double3 x) { return fmax(largest(x.xy), ABS(x.z)); }
INLINE_OVERLOADABLE double largest(double4 x) { return fmax(largest(x.xy), largest(x.zw)); }

OVERLOADABLE double length(double x) { return ABS(x); }
OVERLOADABLE double distance(double x, double y) { return ABS(x - y); }
OVERLOADABLE double normalize(double x) { return sign(x); }
#define DEF(TYPE) \
  OVERLOADABLE double length(TYPE x) { \
    const double factor = range_factor(largest(x)); \
    x *= factor; \
    return sqrt(dot(x, x)) * (factor == 1 ? 1 : factor < 1 ? 0x1p600 : 0x1p-600); \
  } \
  OVERLOADABLE double distance(TYPE x, TYPE y) { return length(x - y); } \
  OVERLOADABLE TYPE normalize(TYPE x) { \
    const double m = largest(x); \
    if (m == 0) return x; \
    if (m == INFINITE) x = select(0 * x, copysign((TYPE)1, x), isinf(x)); \
    const double factor = m == INFINITE ? 1 : range_factor(m); \
    const TYPE y = x * factor; \
    const double r = rsqrt(dot(y, y)); \
    return factor < 1 ? x * r * factor : y * r; /* x * factor loses the bits of small parts */ \
  }
DEF(double2)
DEF(double3)
DEF(double4)
#undef DEF
OVERLOADABLE double3 cross(double3 x, double3 y) { return x.yzx * y.zxy - x.zxy * y.yzx; }
OVERLOADABLE double4 cross(double4 x, double4 y) { return (double4)(cross(x.xyz, y.xyz), 0); }
