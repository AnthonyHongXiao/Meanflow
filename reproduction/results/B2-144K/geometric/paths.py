"""B/2 geometric rollout calibration. No access to confirmation scores during search."""
from math import sqrt, isfinite
COARSE=(.12,.20,.25,.35,.50,.68)
NODES=(.055,)+COARSE+(.83,)
MULTI=((.25,.45),(.36,.55),(.60,.62))
def midpoint(a,b):
    z=sqrt((a*b)/((1-a)*(1-b)))
    return round(z/(1+z),6)
def grid(n,h=.36,q=.55):
    assert n in (1,2,4,6) and 0<h<1 and 0<q<1
    return [1.]+[h*q**i for i in range(n-1)]+[0.]
def refine(h):
    i=NODES.index(h)
    return (midpoint(NODES[i-1],h),midpoint(h,NODES[i+1]))
def search(n,metric):
    assert n in (2,4,6)
    screens=[]
    def add(path):
        rec=metric(path,19,8192)
        assert rec['seed']==19 and rec['samples']==8192 and rec['grid']==path
        assert isfinite(rec['fid']) and 0<rec['fid']<100
        screens.append(rec)
    def pick():
        return min(screens,key=lambda z:(z['fid'],z['grid']))
    if n==2:
        for h in COARSE:add(grid(n,h))
        h=pick()['grid'][1]
        for h2 in refine(h):add(grid(n,h2))
        add(grid(2))
    else:
        for h,q in MULTI:add(grid(n,h,q))
        paths=[grid(n,h,q) for h,q in MULTI]
        i=paths.index(pick()['grid'])
        brackets=((.14,.32),)+MULTI+((.79,.74),)
        h,q=MULTI[i]
        for a,b in (brackets[i],brackets[i+2]):
            add(grid(n,midpoint(a,h),midpoint(b,q)))
    assert len({tuple(r['grid']) for r in screens})==len(screens)
    return dict(nfe=n,screen=screens,grid=pick()['grid'])
def verify(v):
    rows=iter(v['screen'])
    answer=search(v['nfe'],lambda *args:next(rows))
    assert answer['grid']==v['grid'] and answer['screen']==v['screen']
    return answer['grid']
if __name__=='__main__':
    for n in [2,4,6]:
        for i in range(9 if n==2 else 5):
            it=iter(range(9))
            def metric(path,seed,count):
                k=next(it)
                return dict(grid=path,seed=seed,samples=count,fid=1+abs(k-i))
            a=search(n,metric)
            assert verify(a)==a['screen'][i]['grid']
    print('All candidate decisions replayed successfully.')
