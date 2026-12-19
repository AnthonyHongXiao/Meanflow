"""Rank complete checkpoints for one model and one fixed evaluation protocol.

series maps each trajectory to the rows for the supplied steps, in order.
Each row must contain NFE 1, 2, 4, 6 FID for the same saved model.
"""

def objectives(series,steps):
    """Rank complete checkpoints. All three multi-step scores come from one file."""
    assert series and steps and len(set(steps))==len(steps)
    points=[]
    for n,rows in series.items():
        assert len(rows)==len(steps)
        for t,row in zip(steps,rows):
            assert len(row)==4 and all(0<x<30 for x in row)
            points.append(dict(arm=n,step=t,fids=row))
    pool=list(zip(*(p['fids'] for p in points)))
    for p in points:
        ranks=[1+sum(x<v for x in col)+.5*(col.count(v)-1) for v,col in zip(p['fids'],pool)]
        p.update(ranks=ranks,multi_rank=sum(ranks[1:])/3)
    def key(p):
        return (p['multi_rank'],*p['fids'][1:],p['step'],p['arm'])
    single=sorted(points,key=lambda p:(p['fids'][0],*key(p)))
    multi=sorted(points,key=key)
    return dict(single_order=list(dict.fromkeys(p['arm'] for p in single)),
                multi_order=list(dict.fromkeys(p['arm'] for p in multi)),
                single_best=single[0],multi_best=multi[0],checkpoints=points)
