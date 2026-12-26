/* Casts of the longest vectors and variable component numbers. */
kernel void compiler_vector_casts(global uchar *dst, global const uchar *src)
{
  int i = get_global_id(0);
  long16 v = vload16(i, (global const long *)src);
  /* every type may also be cast to itself */
  long16 w = as_long16(v).s0f1e2d3c4b5a6978;
  vstore16(as_long16(as_ulong16(w)), 0, (global long *)(dst + i * 176));
  short8 s = as_short8(v.s56);
  dst[i * 176 + 128] = as_char16(v.s9a)[i & 15];
  s[i & 7] = 1234;
  vstore8(s, 0, (global short *)(dst + i * 176 + 144));
  dst[i * 176 + 129] = as_uchar16(as_short8(v.s34)).s5;
  dst[i * 176 + 130] = as_uchar4(as_int2(v.s2).s1).s3;
}

/* So many live values that registers go to memory, results of a select too. */
kernel void compiler_spilled_select(global long *dst, global const long *src)
{
  int i = get_global_id(0);
  long3 a = vload3(8 + i, src);
  long16 b = vload16(1 + i, src), c = vload16(i, src);
  bool q = a.s2 > c.sf, r = a.s1 > c.se;
  long16 d = q ? c + b : c ^ b, e = r ? c - b : c | b, f = q ? b - 76 : c & b;
  d = r ? d - f : d + e;
  e = q ? e ^ d : e - f;
  f = r ? f + e : f ^ d;
  vstore16(d ^ b, 2 * i, dst);
  vstore16(e - f, 2 * i + 1, dst);
}
