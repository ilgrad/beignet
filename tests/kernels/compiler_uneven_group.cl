__kernel void compiler_uneven_group(__global uint4 *dst)
{
  uint i = get_global_id(0);
  dst[i] = (uint4)(i, get_group_id(0), get_local_id(0), get_local_size(0));
}
