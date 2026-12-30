/* Every number must be 1 */
global int in_global = 1;

kernel void compare(global int *out) {
  local int in_local;
  int in_private = 3, *null = 0, *ptr;
  local int *l = &in_local;
  global int *g = &in_global;
  private int *p = &in_private;
  const uint i = get_global_id(0);
  global int *o = out + i * 12;
  in_local = 2;
  o[0] = null != l;
  o[1] = l != null;
  o[2] = null != g;
  o[3] = null != p;
  o[4] = !(null == l);
  if (i % 2) ptr = g; else ptr = l;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (i % 2) {
    o[5] = to_global(ptr) && *ptr == 1;
    o[6] = !to_local(ptr) && !to_private(ptr);
    o[7] = get_fence(ptr) == CLK_GLOBAL_MEM_FENCE;
  } else {
    o[5] = to_local(ptr) && *ptr == 2;
    o[6] = !to_global(ptr) && !to_private(ptr);
    o[7] = get_fence(ptr) == CLK_LOCAL_MEM_FENCE;
  }
  ptr = i % 3 == 0 ? (int *)g : i % 3 == 1 ? (int *)l : (int *)p;
  o[8] = *ptr == i % 3 + 1;
  o[9] = (to_global(ptr) != 0) == (i % 3 == 0);
  o[10] = (to_local(ptr) != 0) == (i % 3 == 1);
  o[11] = (to_private(ptr) != 0) == (i % 3 == 2);
}
