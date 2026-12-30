/* Addresses of other memory are the values that go into "out" */
struct parts { char3 first; char2 second; };

kernel void compiler_store_address(global uint *out, local int *memory) {
  struct parts s;
  const uint i = get_global_id(0);
  out[i * 4] = (uint)&s.first;
  out[i * 4 + 1] = (uint)&s.second;
  out[i * 4 + 2] = (uint)(memory + get_local_id(0));
  atomic_xchg(out + i * 4 + 3, (uint)&s.second);
}
