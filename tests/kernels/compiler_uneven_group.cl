__kernel void compiler_uneven_group(__global uint4 *dst)
{
  uint i = get_global_id(0);
  dst[i] = (uint4)(i, get_group_id(0), get_local_id(0), get_local_size(0));
}

/* How often each work item runs, and its group */
__kernel void compiler_uneven_group_3d(__global uint *count, __global uint4 *group)
{
  uint i = ((get_global_id(2) - get_global_offset(2)) * get_global_size(1) + get_global_id(1) - get_global_offset(1)) *
           get_global_size(0) + get_global_id(0) - get_global_offset(0);
  atomic_inc(&count[i]);
  group[i] = (uint4)(get_group_id(0), get_group_id(1), get_group_id(2), 0);
}
