/* Counters that start alike for all items of a thread. Some items start to count anew or leave earlier than the others */
#define RESULT(a, b) out[2 * id] = a; out[2 * id + 1] = b

kernel void compiler_uniform_loops_restart(global const uint *in, global uint *out) {
  const uint id = get_global_id(0), x = in[id];
  uint a = id, b = 0;
  for (uint n = 0, m = 0;;) {
    if (n++ < (x & 15)) {
      a = a * 3 + n;
      continue;
    }
    b += a;
    n = 0;
    if (++m >= 3) break;
  }
  RESULT(a, b);
}

kernel void compiler_uniform_loops_leave(global const uint *in, global uint *out) {
  const uint id = get_global_id(0), x = in[id];
  uint a = id, b = 0;
  for (uint n = 0; n < 20; n++) {
    a = a * 5 + n;
    if (n == (x & 31)) break;
    if ((x + n) % 3 == 0) continue;
    for (uint m = 0; m < n; m += 2) b += a ^ m;
  }
  RESULT(a, b);
}

kernel void compiler_uniform_loops_way(global const uint *in, global uint *out) {
  const uint id = get_global_id(0), x = in[id];
  uint a = id, b = 0, last = 7;
  for (uint n = 0; n < 9; n++) {
    if ((x >> n) & 1) {
      uint sum = 0;
      for (uint m = 0; m <= n; m++) sum += m * m;
      last = n;
      a += sum;
    } else
      b += last;
  }
  RESULT(a, b + last);
}
