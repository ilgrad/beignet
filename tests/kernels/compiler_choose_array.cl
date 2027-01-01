constant int squares[8] = {0, 1, 4, 9, 16, 25, 36, 49}, primes[8] = {2, 3, 5, 7, 11, 13, 17, 19};

/* The pointers change from one turn of the loop to the next: in the machine code they are copies of addresses */
kernel void compiler_choose_array(global int *out, int n) {
  local int a[16], b[16];
  const int id = get_local_id(0);
  a[id] = id * 3 + 1;
  b[id] = id * 5 + 2;
  barrier(CLK_LOCAL_MEM_FENCE);
  local int *p = a;
  constant int *q = squares;
  int sum = 0;
  for (int i = 0; i < n; i++) {
    sum = sum * 3 + p[(id + i) & 15] + q[i & 7];
    p = (i + id) & 1 ? a : b;
    q = (i ^ id) & 2 ? squares : primes;
  }
  out[get_global_id(0)] = sum;
}
