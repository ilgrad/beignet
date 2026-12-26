#pragma OPENCL EXTENSION cl_khr_fp64 : enable

/* One result per function, in the order of tests/builtin_double.cpp */
kernel void builtin_double(global const double *input, global double *r) {
  const double x = input[get_global_id(0)], small = x / 32, a = fabs(x);
  r += 40 * get_global_id(0);
  double cosine;
  r[0] = exp(x);
  r[1] = exp2(x);
  r[2] = exp10(x);
  r[3] = expm1(x);
  r[4] = sinh(x);
  r[5] = cosh(x);
  r[6] = tanh(x);
  r[7] = log(a);
  r[8] = log2(a);
  r[9] = log10(a);
  r[10] = log1p(a);
  r[11] = asinh(x);
  r[12] = acosh(1 + a);
  r[13] = atanh(small);
  r[14] = cbrt(x);
  r[15] = rsqrt(a);
  r[16] = sincos(x, &cosine);
  r[17] = cosine;
  r[18] = tan(x);
  r[19] = sin(x * 1e20);
  r[20] = atan(x);
  r[21] = atan2(x, small + 1);
  r[22] = asin(small);
  r[23] = acos(small);
  r[24] = erf(x);
  r[25] = erfc(x);
  r[26] = tgamma(a + 0.5);
  r[27] = lgamma(a + 3);
  r[28] = pow(a, x);
  r[29] = pown(x, 5);
  r[30] = rootn(a, 5);
  r[31] = hypot(x, 3);
  r[32] = fmod(x * 1e9, 3);
  r[33] = remainder(x, 0.7);
  r[34] = sinpi(x);
  r[35] = cospi(x);
  r[36] = length((double4)(x, 1, 2, 3));
  r[37] = mix(x, 2, 0.25);
  r[38] = smoothstep(-32.0, 32.0, x);
  r[39] = nextafter(x, 100);
}

/* The same for vectors: only compiled for the other devices */
kernel void builtin_double_vector(global const double *input, global double *r) {
  const size_t i = get_global_id(0);
  const double8 x = vload8(i, input), a = fabs(x);
  double8 y = exp(x) + sin(x) + log(a) * pow(a, x) + atan2(x, a) / sqrt(a) + fmod(x, 3 * a);
  y = select(y, a, isless(x, 2)) + convert_double8(convert_long8_sat_rtp(x)) + convert_double8(convert_float8_rtz(x));
  vstore8(y, i, r);
}
