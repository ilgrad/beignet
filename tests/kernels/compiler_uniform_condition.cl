/* All items get the same numbers, but the compiler cannot know it */
kernel void compiler_uniform_condition(global const float *in, global int *out, int n, float end, float m) {
  size_t item = get_global_id(0);
  int one = 1 + (item >> 31), count = 0;
  float sum = 0;
  for (int i = 0; i < n; i++) {
    float q = (in[i] + (item >> 31)) / m, w = 1;
    for (int j = 0; j < end; j++) { /* the division is not ready yet when this compares */
      w *= q;
      count += one;
    }
    if ((float)(i & 7) < end)
      count += one * 16;
    else
      sum += q * q;
    sum += w;
  }
  out[item] = sum > 0 ? count : -1;
}
