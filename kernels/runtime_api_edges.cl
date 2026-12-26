kernel void runtime_api_edges(global uint *o)
{
  uint i = get_global_id(0), v = i;
  for (int j = 0; j < 20000; j++)
    v = v * 3 + 1;
  o[i] = v ? i + 1 : 1;
}
