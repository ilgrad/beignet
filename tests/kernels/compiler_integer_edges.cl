/* Integer functions at the ends of the value range, inside a branch so that
 * only some of the channels run. */
#define R(n) dst[i * 24 + n]
kernel void compiler_integer_edges(global ulong *dst, global const ulong *src, int bound)
{
  int i = get_global_id(0);
  ulong a = src[i * 2], b = src[i * 2 + 1];
  int x = (int)a, y = (int)b;
  for (int j = 0; j < 24; j++)
    R(j) = 0;
  if ((i % 5) < bound) {
    R(0) = (uint)hadd(x, y);
    R(1) = (uint)rhadd(x, y);
    R(2) = rhadd((uint)x, (uint)y);
    R(3) = (ulong)hadd((long)a, (long)b);
    R(4) = (ulong)rhadd((long)a, (long)b);
    R(5) = rhadd(a, b);
    R(6) = abs_diff(x, y);
    R(7) = abs_diff((long)a, (long)b);
    R(8) = rotate((uchar)x, (uchar)y);
    R(9) = rotate((ushort)x, (ushort)y);
    R(10) = rotate((uint)x, (uint)y);
    R(11) = rotate(a, b);
    R(12) = (uint)upsample((short)x, (ushort)y);
    R(13) = (ushort)upsample((char)x, (uchar)y);
    R(14) = (ulong)mul_hi((long)a, (long)b);
    R(15) = mul_hi(a, b);
    R(16) = (uint)sub_sat(x, x);
    R(17) = (uint)sub_sat(x, y);
    R(18) = (uint)add_sat((int)abs(x), (int)abs(y));
    R(19) = (int)abs(x) > y;
    ulong n = a;
    for (int j = 0; j < y % 4; j++)
      n = clz(n);
    R(20) = n;
    /* one bit out of many: a long4 turns into 256 bits */
    ulong4 v = vload4(0, src + i);
    R(21) = (v.s2 & 1) ? 5 : 7;
    /* instcombine makes a signed bit of this comparison */
    R(22) = (uint)convert_int(convert_float(convert_short2((int2)(x, y) != (int2)(y, 3)).s1));
    R(23) = mad_hi((long)a, (long)b, (long)a);
  }
}
