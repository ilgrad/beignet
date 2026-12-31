int block_start(void) { return get_sub_group_id() * get_max_sub_group_size(); }

kernel void compiler_subgroup_block_write_computed(write_only image2d_t dst, global uint4 *src, uint factor)
{
  uint4 value = src[get_global_id(0)] * factor + (uint4)(1, 2, 3, 4);
  intel_sub_group_block_write4(dst, (int2)(block_start() * sizeof(uint), 0), value);
}

kernel void compiler_subgroup_block_read_again(global uint *data, global uint *dst)
{
  int i = get_global_id(0);
  global uint *block = data + block_start();
  uint before = intel_sub_group_block_read(block);
  data[i] = before + 1;
  barrier(CLK_GLOBAL_MEM_FENCE);
  dst[i] = intel_sub_group_block_read(block) * 1000 + before;
}
