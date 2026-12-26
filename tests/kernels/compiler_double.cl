#pragma OPENCL EXTENSION cl_khr_fp64 : enable

struct pair { int number; double value; };

/* The operators, comparisons, conversions and functions */
kernel void compiler_double(global const double *a, global const double *b, global double *r) {
  const size_t i = get_global_id(0);
  const double x = a[i], y = b[i];
  global double *o = r + 24 * i;
  o[0] = x + y;
  o[1] = x - y;
  o[2] = x * y;
  o[3] = x / y;
  o[4] = -x;
  o[5] = fabs(x);
  o[6] = sqrt(fabs(x));
  o[7] = fma(x, y, 0.1);
  o[8] = x < y ? x : y;
  o[9] = (x == y) + 2 * (x != y) + 4 * (x > y) + 8 * (x >= y) + 16 * (x <= y);
  o[10] = floor(x);
  o[11] = rint(y);
  o[12] = fmod(x, y);
  o[13] = (int)y;
  o[14] = (double)(int)i / 3;
  o[15] = (float)x;
  o[16] = (double)(long)(y * 1e6);
  o[17] = (double)(as_ulong(x) >> 1);
  o[18] = (short)y;
  o[19] = (uchar)(int)fabs(y);
  o[20] = ldexp(x, (int)i - 32);
  o[21] = max(x, y);
  o[22] = 0.1; /* not a float */
  o[23] = 5e-324 * (i + 1);
}

/* Arguments, loops, branches, private and local memory, structures, vectors */
kernel void compiler_double_memory(double factor, double2 shift, struct pair pair, constant double *table,
                                   local double *shared, global const double *a, global double *r) {
  const int i = get_global_id(0), l = get_local_id(0), n = get_local_size(0);
  double history[16];
  double x = a[i];
  for (int j = 0; j < 16; j++) {
    x = x > 1 ? x * 0.5 : x * factor + table[j & 3];
    history[j] = x;
    if (x > pair.value) break;
    x += shift.y;
  }
  double sum = 0;
  for (int j = 0; j <= (i & 15); j++) sum += j * factor;
  shared[l] = sum + shift.x;
  barrier(CLK_LOCAL_MEM_FENCE);
  const double4 v = (double4)(x, history[0], shared[(l + 1) % n], pair.number);
  vstore4(v.wzyx * 2, i, r);
}

/* More numbers than registers */
kernel void compiler_double_spill(global const double *a, global double *r) {
  const int i = get_global_id(0);
  double16 v = vload16(0, a + i), w = v * 1.5, x = v - w, y = v * w, z = w + 0.25;
  for (int j = 0; j < 3; j++) {
    v = fma(v, w.s123456789abcdef0, x);
    if ((i + j) & 1) w = y - z.sfedcba9876543210;
    x = x * 0.75 + v;
    y = w - x * 0.5;
    z = z + y * 0.125;
  }
  vstore16(v + w + x + y + z, i, r);
}
