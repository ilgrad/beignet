/* All 64 KB of the local memory in variables */
kernel void compiler_local_memory_all(global uint *out) {
  local uint a[8192], b[8192];
  const uint id = get_local_id(0), n = get_local_size(0), group = get_group_id(0);
  for (uint i = id; i < 8192; i += n) {
    a[i] = i * 3 + group;
    b[i] = i ^ 0x5a5a;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  uint sum = 0;
  for (uint i = (id + 1) % n; i < 8192; i += n) sum = sum * 5 + (a[i] ^ b[8191 - i]);
  out[get_global_id(0)] = sum;
}
