kernel void compiler_loop_copysign(global float *out, global const float *in, int n) {
  int id = get_global_id(0);
  float plus = 0, minus = 0;
  for (int i = 0; i < n; i++) {
    plus = copysign(in[id + i], 3.25f);
    minus = copysign(in[id + i], -1.0f);
  }
  out[id * 2] = trunc(-0.125f * plus);
  out[id * 2 + 1] = trunc(-0.125f * minus);
}
