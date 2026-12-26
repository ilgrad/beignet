kernel void compiler_int64_division(global ulong *dst, global const ulong *src)
{
  size_t i = get_global_id(0);
  ulong a = src[2 * i], b = src[2 * i + 1];
  long sa = as_long(a), sb = as_long(b);
  global ulong *d = dst + 12 * i;
  d[0] = a / b;
  d[1] = a % b;
  d[2] = as_ulong(sa / sb);
  d[3] = as_ulong(sa % sb);
  d[4] = a / 1000000007UL;
  d[5] = as_ulong(sa % 1000L);
  d[6] = (a >> 32) / ((b & 0xffff) + 1);           /* fits in 32 bits */
  d[7] = (a & 0xffffffffUL) * (b & 0xffffffffUL);
  d[8] = as_ulong((long)(int)a * (long)(int)b);
  d[9] = (a << 7) ^ (a >> 33) ^ as_ulong(sa >> 40);
  d[10] = (a << 32) + (b >> 32) - (a >> 5);
  d[11] = a * b;
}
