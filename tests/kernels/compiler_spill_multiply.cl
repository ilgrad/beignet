kernel void compiler_spill_multiply(global const uint16 *in, global uint16 *out) {
  size_t id = get_global_id(0);
  uint16 v[12];
  for (int i = 0; i < 12; i++) v[i] = in[id] * (in[id + 1] + i);
  uint16 sum = 0;
  for (int i = 0; i < 12; i++) sum = (sum ^ v[(i * 5 + 3) % 12]) * v[i];
  out[id] = sum;
}
