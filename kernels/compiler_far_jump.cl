/* Every 64-bit division is a long piece of code, so the loop is longer than
 * the 16 bits of a jump, IF or WHILE can reach. */
#define D(k) v = v / ((w & 63) + ((k) & 7) + 1) + (v ^ w);
#define D8(k) D(k) D(k + 1) D(k + 2) D(k + 3) D(k + 4) D(k + 5) D(k + 6) D(k + 7)
#define D64(k) D8(k) D8(k + 8) D8(k + 16) D8(k + 24) D8(k + 32) D8(k + 40) D8(k + 48) D8(k + 56)
kernel void compiler_far_jump(global ulong *dst, global const ulong *src)
{
  int i = get_global_id(0);
  ulong v = src[i * 2], w = src[i * 2 + 1];
  uint n = 0;
  for (int j = 0; j < (int)(w >> 60); j++) {
    if (v & 1) {
      if (w & 2) { v += 3; continue; }
      if (v & 4) break;
      dst[i * 2 + 1] = 5;
    }
    D64(1) D64(65) D64(129) D64(193) D64(257) D64(321)
    if (v & 2) continue;
    n++;
    if (v & 8) break;
    v ^= n;
  }
  dst[i * 2] = v + n;
}

kernel void compiler_far_if(global ulong *dst, global const ulong *src)
{
  int i = get_global_id(0);
  ulong v = src[i * 2], w = src[i * 2 + 1];
  if (w & 1) {
    D64(1) D64(65) D64(129) D64(193) D64(257) D64(321)
  }
  if (v & 2)
    v += 3;
  else
    v ^= 5;
  dst[i] = v;
}

/* The channels outside of the branch keep their own value. */
kernel void compiler_long_to_float_branch(global float *dst, global const long *src)
{
  int i = get_global_id(0);
  long v = src[i];
  float f = (float)(i + 1);
  if (v & 1) {
    f = convert_float(v);
    if (v & 2)
      f += convert_float(v >> 2);
  }
  dst[i] = f;
}
