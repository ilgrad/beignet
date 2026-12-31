/* The shorts are parts of the long that the loop changes */
kernel void compiler_type_aliasing(global long *data, global int *sum)
{
  size_t i = get_global_id(0);
  global short *parts = (global short *)&data[i];
  int n = 0;
  for (int k = 0; k < 3; k++) {
    n += parts[sum[i]];
    data[i] = n + k + 1;
  }
  sum[i] = n;
}
