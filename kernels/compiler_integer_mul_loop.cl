__kernel void compiler_integer_mul_loop(__global uint *dst, __global const uint *a, __global const uint *b)
{
  size_t i = get_global_id(0);
  uint x = a[i], y = b[i];
  for (int k = 0; k < 256; k++) {
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    x *= y;
  }
  dst[i] = x;
}
