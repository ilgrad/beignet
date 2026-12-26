kernel void builtin_float_special(global float *f, global int *n, float tiny, float big, int k)
{
  int e;
  f[0] = clamp(NAN, 0.0f * big, INFINITY);
  f[1] = frexp(tiny, &e);              /* 0x1p-130, a denormal number */
  n[0] = e;
  f[2] = lgamma(-0x1p-70f * big);
  f[3] = rootn(big * 0x1p120f, 3);
  f[4] = cbrt(-8.0f * big);
  f[5] = logb(-8.0f * big);
  f[6] = tanh(-41664.0f * big);
  f[7] = asinh(-41664.0f * big);
  f[8] = ldexp(0x1p-126f * big, 128);
  n[1] = as_int(nextafter(0.0f, tiny));
  n[2] = as_int(tiny) & 0x7fffffff;
  n[3] = as_int(tiny) ^ 0x80000000;
  n[4] = as_int(cbrt(tiny)) & 0x7f800000;
  n[5] = mul24(k, k) >= 0;             /* 0x7fffff squared does not fit */
  n[6] = mad24(k, k, k);
  int3 v = (int3)(k, k + 1, k + 2);
  int3 r = 5;
  if (v.x & 1) r.x = 1;
  if (v.y & 1) r.y = 2;
  if (v.z & 1) r.z = 3;
  n[7] = r.x * 100 + r.y * 10 + r.z;
  n[8] = ilogb(-8.0f * big);
}
