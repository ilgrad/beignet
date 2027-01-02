import numpy as np, pyopencl as cl, sys
dev=[d for p in cl.get_platforms() for d in p.get_devices()][0]; ctx=cl.Context([dev]); q=cl.CommandQueue(ctx)
n=1<<16; rng=np.random.default_rng(3); x=rng.integers(0,2**32,n,dtype='u4'); y=rng.integers(0,2**32,n,dtype='u4'); C=2654435761
def go(body, args=(x,y)):
    src="__kernel void f(__global uint*o,__global const uint*X,__global const uint*Y){size_t i=get_global_id(0);uint x=X[i],y=Y[i];"+body+"o[i]=x;}"
    p=cl.Program(ctx,src).build(); o=cl.Buffer(ctx,cl.mem_flags.READ_WRITE,4*n); b=[cl.Buffer(ctx,cl.mem_flags.READ_ONLY|cl.mem_flags.COPY_HOST_PTR,hostbuf=a) for a in args]
    p.f(q,(n,),None,o,*b); r=np.empty(n,'u4'); cl.enqueue_copy(q,r,o); return r
U=np.uint32; u8='u8'
def mix(x,k):
    x=x.copy()
    for _ in range(k): x^=x<<U(13); x^=x>>U(17); x^=x<<U(5); x*=U(C)
    return x
M="x^=x<<13;x^=x>>17;x^=x<<5;x*=2654435761u;"
T=[("x*y","x=x*y;",x*y),("x*const","x*=2654435761u;",x*U(C)),("x*7","x*=7u;",x*U(7)),("x*65537","x*=65537u;",x*U(65537)),("x*40000 (16 bit)","x*=40000u;",x*U(40000)),
("mul_hi","x=mul_hi(x,y);",((x.astype(u8)*y)>>np.uint64(32)).astype('u4')),("x<<13","x=x<<13;",x<<U(13)),("x>>17","x=x>>17;",x>>U(17)),("xor","x^=y;",x^y),("x^=x<<13","x^=x<<13;",x^(x<<U(13))),
("x+y","x+=y;",x+y),("x/y","x=x/y;",x//y),("x%1000","x%=1000;",x%U(1000)),("mad","x=x*y+7;",x*y+U(7)),("rotate","x=rotate(x,7u);",(x<<U(7))|(x>>U(25))),("ulong mul","x=(uint)(((ulong)x*y)>>17);",((x.astype(u8)*y)>>np.uint64(17)).astype('u4')),
("mix x1",M,mix(x,1)),("mix x2",M*2,mix(x,2)),("mix loop 2","for(int k=0;k<2;k++){"+M+"}",mix(x,2)),("mix loop 256","for(int k=0;k<256;k++){"+M+"}",mix(x,256)),("xorshift loop 256","for(int k=0;k<256;k++){x^=x<<13;x^=x>>17;x^=x<<5;}",None),("mul loop 256","for(int k=0;k<256;k++)x*=2654435761u;",x*U(pow(C,256,2**32)))]
worse=0
for name,b,w in T:
    if w is None:
        w=x.copy()
        for _ in range(256): w^=w<<U(13); w^=w>>U(17); w^=w<<U(5)
    r=go(b); bad=np.flatnonzero(r!=w); worse+=len(bad)>0; print(f"{name:18} {'ok' if not len(bad) else f'WRONG {len(bad)}/{n}: got {r[bad[0]]:08x} want {w[bad[0]]:08x}'}")
sys.exit(worse>0)
