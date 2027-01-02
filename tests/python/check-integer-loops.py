import sys; src=open(__file__.replace('integer-loops','integer-ops')).read().split("T=[")[0]; exec(src)
L="uint m=(uint)get_global_size(0)>>%d;for(uint k=0;k<m;k++){%s}"
worse=[]
def t(name,b,w): r=go(b); bad=(r!=w).sum(); worse.extend([name]*bool(bad)); print(f"{name:34} {'ok' if not bad else f'WRONG {bad} got {r[0]:08x} {r[1]:08x} want {w[0]:08x} {w[1]:08x}'}",flush=True)
s13=lambda v:v^(v<<U(13)); s17=lambda v:v^(v>>U(17)); s5=lambda v:v^(v<<U(5)); m=lambda v:v*U(C)
def it(fs,k):
    v=x.copy()
    for _ in range(k):
        for f in fs: v=f(v)
    return v
if len(sys.argv)>1: go(L%(16,sys.argv[1])); sys.exit()
A="x^=x<<13;";B="x^=x>>17;";D="x^=x<<5;";E="x*=2654435761u;"
for sh,k in ((16,1),(15,2),(8,256)):
    for nn,bb,ff in (("mul",E,[m]),("s13+mul",A+E,[s13,m]),("s17+mul",B+E,[s17,m]),("s13 s17 mul",A+B+E,[s13,s17,m]),("s17 s5 mul",B+D+E,[s17,s5,m]),("all",A+B+D+E,[s13,s17,s5,m]),("mul first",E+A+B+D,[m,s13,s17,s5]),("all, mul by y",A+B+D+"x*=y;",[s13,s17,s5,lambda v:v*y])): t(f"real loop {k:3} {nn}",L%(sh,bb),it(ff,k))
sys.exit(bool(worse))
