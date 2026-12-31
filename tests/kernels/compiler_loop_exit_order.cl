kernel void compiler_loop_exit_order(global uint *restrict o, global const uint *x, global const uint *y, uint z) {
  uint i = get_global_id(0), p[16];
  for (int j = 0; j < 16; j++) p[j] = j * z;
  uint a = x[i], b = y[i], c = z, d = i * z, u = z, w = 1;
  for (int j = 0; j < 4; j++) o[i * 4 + j] = j;
  if (max(y[a & 255], 1u) == a)
    u ^= a;
  else {
    for (uint t = 0; t < 7; t++) {
      a += o[i * 4 + 1];
      for (uint n = 0, m = 0;;) {
        if (n++ < (d & 15)) {
          b = (a - clz(b)) < a;
          continue;
        }
        d ^= p[b & 15];
        if (++m > 3) break;
      }
    }
    if (1u > (u | x[1]))
      w = a;
    else
      for (uint n = 0, e = b & 15; n < e; n++) c ^= p[b & 15];
  }
  o[i * 4] ^= a + u;
  o[i * 4 + 2] ^= c;
}

kernel void compiler_loop_exit_jump(global uint *restrict o, global const uint *x, global const uint *y, uint z) {
  uint i = get_global_id(0), p[16];
  for (int j = 0; j < 16; j++) p[j] = j * z;
  uint a = x[i], b = y[i], c = z, d = i * z, u = z;
  for (int j = 0; j < 4; j++) o[i * 4 + j] = j;
  for (uint n = 0, m = 0;;) {
    if (n++ < i) {
      c *= (uint)(char)hadd(c, a);
      continue;
    }
    c ^= p[d & 15];
    u += x[1] * 338817553u;
    if (++m > 1) break;
    c *= 0u;
  }
  if (a) {
  } else
    c ^= p[b & 15];
  o[i * 4] ^= a + u;
  o[i * 4 + 2] ^= c;
  o[i * 4 + 3] += d ^ p[a & 15];
}

kernel void compiler_loop_exit_goto(global uint *restrict o, global const uint *x, global const uint *y, uint z) {
  uint i = get_global_id(0), p[16];
  for (int j = 0; j < 16; j++) p[j] = j * z;
  uint a = x[i], b = y[i], c = z;
  for (uint n = 0; n < 14; n++) {
    if ((a ? x[i] : z) & 1) goto out;
    a = (uint)(uchar)a * (uchar)a;
    b ^= p[a & 15];
    c ^= (uint)((int)i / (int)((c & 1023u) | 1u)) >> 26;
  }
  p[i & 15] = a;
  c ^= p[a & 15];
out:
  o[i * 4] = a;
  o[i * 4 + 1] = b;
  o[i * 4 + 2] = c;
}

kernel void compiler_loop_exit_uniform(global uint *restrict o, global const uint *x, global const uint *y, uint z) {
  uint i = get_global_id(0), b = y[i], c = z, u = z;
  for (uint n = 0, m = 0;;) {
    if (n++ < 1) {
      b++;
      continue;
    }
    u++;
    if (++m > 1) break;
    c ^= popcount(x[i]);
  }
  o[i * 4] = u;
  o[i * 4 + 1] = x[(u - 1) & 255];
  o[i * 4 + 2] = c;
  o[i * 4 + 3] = b;
}
