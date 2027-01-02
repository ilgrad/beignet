"""Every integer operation of fuzz.py alone, also with constants, on edge and random values against gcc."""
import ctypes,os,subprocess,sys,tempfile,itertools,numpy as np,pyopencl as cl
src=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),'fuzz.py')).read()
g={'__name__':'f'};exec(src.split('def expr')[0].split('gpu =')[0],g);i=src.index('SHIM = ');exec(src[i:src.index('tmp = ')],g);SHIM=g['SHIM']
c=cl.Context([next(d for p in cl.get_platforms() for d in p.get_devices() if 'Intel(R) HD' in d.name)]);q=cl.CommandQueue(c)
A='a','b','z'
T=[]
for t in ('char','short','uchar','ushort'):
    T+=[f'(uint)({t})(a)',f'(uint)(({t})(a)*({t})(b))',f'(uint)(({t})(a)<({t})(b))',f'(uint)(({t})(a)/(({t})(b)|1))',f'(uint)(({t})(a)>>3)',f'(uint)(({t})(a+b)>>3)',f'(uint)({t})(({t})(a)<<3)']
T+=['a%(b|1u)','a/(b|1u)','(uint)((int)a/(int)((b&1023u)|1u))','(uint)((int)a%(int)((b&1023u)|1u))','(uint)((int)a<(int)b)','clz(a)','popcount(a)','bitselect(a,b,z)']
T+=[f'{f}(a,b)' for f in ('min','max','add_sat','sub_sat','hadd','abs_diff','mul_hi')]
L='(((ulong)a<<32)|b)'
for n in (1,5,31,32,33,40,59,63):
    T+=[f'(uint)({L}>>{n})',f'(uint)((long){L}>>{n})',f'(uint)(({L}<<{n})>>32)',f'(uint)((((ulong)a<<{min(n,39)})+b)>>{min(n,59)})',f'(uint)(((ulong)a<<{n})>>7)']
    T+=[f'(uint)((((ulong)a<<{min(n,31)})|b)/(((ulong)z<<{min(n,19)})|1u))',f'(uint)((((ulong)a<<{min(n,31)})|b)%(((ulong)z<<{min(n,19)})|1u))']
T+=[f'(uint)((((ulong)a<<32)-b){o}(((ulong)z<<32)|b))' for o in ('<','>','==','!=','<=')]+[f'(uint)((long)(((ulong)a<<32)-b){o}(long)(((ulong)z<<32)|b))' for o in ('<','>','<=')]
T+=[f'(uint)(({L}*(((ulong)z<<32)|a))>>{n})' for n in (0,17,32,50)]
for k in (1,2,5,127,128,255,256,1000,32767,32768,65535,65536,0x7fffffff,0x80000000,0x80000001,1793296366,0xffffffff):
    T+=[f'{f}(a,{k}u)' for f in ('add_sat','sub_sat','min','max','hadd','abs_diff','mul_hi')]+[f'sub_sat({k}u,a)',f'add_sat({k}u,a)',f'(uint)((int)a<(int){k}u)',f'a%{k}u',f'a/{k}u',f'(uint)((int)a/(int){k}u)' if k!=0xffffffff else 'a-1u',f'(uint)((ushort)a<{k&65535})',f'(uint)((short)a>(short){k&65535})',f'(uint)(({L}+{k}u)>>32)',f'(uint)(({L}*{k}u)>>32)',f'(uint)({L}<{k}ul)',f'a*{k}u',f'(a>{k}u?b:z)']
e=[0,1,2,3,7,8,127,128,255,256,32767,32768,65535,65536,0x7fffffff,0x80000000,0x80000001,0xffffffff,0xfffffffe,12345678]
a,b,z=[np.array(v,'u4') for v in zip(*itertools.product(e,e,e[::3]+[0xffffffff]))]
r=np.random.default_rng(3).integers(0,2**32,(3,4000),dtype='u4');a,b,z=[np.concatenate(v) for v in ((a,r[0]),(b,r[1]),(z,r[2]))];n=len(a)
K='\n'.join(f'__kernel void t{i}(__global uint*o,__global const uint*x,__global const uint*y,__global const uint*w){{uint i=get_global_id(0);uint a=x[i],b=y[i],z=w[i];o[i]={t};}}' for i,t in enumerate(T))
d=tempfile.mkdtemp();open(d+'/a.c','w').write(SHIM+K+'\n'+f'void run(int k,uint*o,uint*x,uint*y,uint*w){{for(item=0;item<{n};item++)switch(k){{'+''.join(f'case {i}:t{i}(o,x,y,w);break;' for i in range(len(T)))+'}}')
subprocess.run(['gcc','-w','-O1','-fwrapv','-shared','-fPIC','-o',d+'/a.so',d+'/a.c'],check=True);lib=ctypes.CDLL(d+'/a.so')
p=cl.Program(c,K).build();B=[cl.Buffer(c,cl.mem_flags.COPY_HOST_PTR,hostbuf=v) for v in (a,b,z)];o=cl.Buffer(c,cl.mem_flags.READ_WRITE,4*n);bad=0
for i,t in enumerate(T):
    w=np.zeros(n,'u4');lib.run(i,*[v.ctypes.data_as(ctypes.c_void_p) for v in (w,a,b,z)])
    getattr(p,f't{i}')(q,(n,),None,o,*B);h=np.empty(n,'u4');cl.enqueue_copy(q,h,o)
    m=np.flatnonzero(h!=w)
    if len(m): bad+=1;j=m[0];print(f'{t}: {len(m)} wrong, a={a[j]:#x} b={b[j]:#x} z={z[j]:#x} gpu {h[j]:#x} right {w[j]:#x}')
print(len(T),'operations',bad,'bad'); sys.exit(bad>0)
