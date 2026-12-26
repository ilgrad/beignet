/* "a" and "b" may be the same buffer: the stores must keep their order. */
kernel void compiler_store_order(global uint *a, global uint *b)
{
  uint i = get_global_id(0) * 4;
  a[i] = 1;
  b[i] = 2;
  a[i + 1] = 3;
  b[i + 1] = 4;
  a[i + 2] = 5;
  b[i + 2] = 6;
  b[i + 3] = 8;
  a[i + 3] = 7;
}
