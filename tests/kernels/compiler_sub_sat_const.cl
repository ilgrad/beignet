/* The second value arrives from another block, so the constants reach the
 * subtraction in two different ways. */
kernel void compiler_sub_sat_const(global uint *dst, global const uint *src, uint n)
{
  uint i = get_global_id(0), x = src[i], sum = 0;
  dst[i * 2] = sub_sat(x, 1793296366u);
  for (uint j = 0; j < n; j++)
    sum ^= sub_sat(x + j, 252044008u);
  dst[i * 2 + 1] = sum;
}
