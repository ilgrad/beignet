/* Neighbours in the last dimension read the same numbers, so they should share a thread.
   Every item gives its number to the one with the opposite place in the group */
void check(global uint *out, global uint *runs, global const uint *a, uint row, uint first, uint x, local uint *seen) {
  const uint n = get_local_size(0) * get_local_size(1) * get_local_size(2), i = first + x;
  const uint place = (get_local_id(2) * get_local_size(1) + get_local_id(1)) * get_local_size(0) + get_local_id(0);
  uint sum = 0;
  seen[place] = i;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint k = 0; k < row; k++) sum += a[first + k];
  atomic_inc(&runs[i]);
  out[i * 4] = sum;
  out[i * 4 + 1] = seen[n - 1 - place];
  out[i * 4 + 2] = get_local_id(0) | get_local_id(1) << 8 | get_local_id(2) << 16;
  out[i * 4 + 3] = get_enqueued_local_size(0) | get_enqueued_local_size(1) << 10 | get_enqueued_local_size(2) << 20;
}

kernel void rows(global uint *out, global uint *runs, global const uint *a, uint row, uint rows) {
  local uint seen[256];
  check(out, runs, a, row, get_global_id(0) * row, get_global_id(1), seen);
}

kernel void cube(global uint *out, global uint *runs, global const uint *a, uint row, uint rows) {
  local uint seen[256];
  check(out, runs, a, row, (get_global_id(0) * rows + get_global_id(1)) * row, get_global_id(2), seen);
}
