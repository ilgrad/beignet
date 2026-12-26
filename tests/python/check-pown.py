import pyopencl as cl, numpy as np, sys
c=cl.create_some_context(False); q=cl.CommandQueue(c)
x=np.array([80,2,3,-2,.5,1.5,-3,10],np.float32); n=np.array([5,3,-2,3,4,-1,2,0],np.int32); r=np.zeros(8,np.float32); m=cl.mem_flags
p=cl.Program(c,"kernel void f(global float*r,global float*x,global int*n){int i=get_global_id(0); r[i]=pown(x[i],n[i]);}").build()
R=cl.Buffer(c,m.WRITE_ONLY,32); p.f(q,(8,),None,R,cl.Buffer(c,m.COPY_HOST_PTR,hostbuf=x),cl.Buffer(c,m.COPY_HOST_PTR,hostbuf=n)); cl.enqueue_copy(q,r,R); print(r); print(np.float_power(x,n).astype(np.float32))
