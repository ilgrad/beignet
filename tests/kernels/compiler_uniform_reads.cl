#pragma OPENCL EXTENSION cl_intel_subgroups : enable

/* Reads of one number by all items: in front of a write they may use another cache than behind it */
kernel void compiler_uniform_reads(global int *data, global volatile int *flag, global int *out, int n) {
  int sum = 0;
  for (int i = 0; i < n; i++) sum += data[i] * (i + 1);
  const int old = data[n] + *flag;
  barrier(CLK_GLOBAL_MEM_FENCE);
  if (get_local_id(0) == 0) data[0] = 1000, *flag = 50;
  barrier(CLK_GLOBAL_MEM_FENCE);
  out[get_global_id(0)] = sum + old + data[0] + *flag;
}

/* data and out are the same buffer */
kernel void compiler_uniform_reads_alias(global int *data, global int *out, int n) {
  int sum = 0;
  for (int i = 0; i < n; i++) {
    sum += data[i];
    if (get_local_id(0) == 0) out[i + 1] = data[i] + 1;
    barrier(CLK_GLOBAL_MEM_FENCE);
  }
  out[64 + get_global_id(0)] = sum;
}

kernel void compiler_large_buffers(global uint *data, constant uint *table, constant uint *table2, global uint *out,
                                   uint last) {
  const uint id = get_global_id(0);
  out[id] = data[last] + data[last - 1] + table[last] + table2[last - id];
}

kernel void compiler_large_buffers_block(global uint *data, global uint *out, uint at) {
  out[get_global_id(0)] = intel_sub_group_block_read(data + at);
  intel_sub_group_block_write(data + at, (uint)get_global_id(0));
}
