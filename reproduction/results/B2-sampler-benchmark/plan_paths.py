"""Frozen reference policies. The planning model is the official, pre-training B/2 EMA."""
import json, time, math
import torch
from readout_plan import P,save,read
import mechanism as m
from dataset import LMDBLatentsDataset
from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
from meanflow_cotj_sampler import calibrate_meanflow_dna,plan_meanflow_cotj,shortest_path_fixed_steps
from marginal_cotj_sampler import calibrate_marginal_edges,plan_marginal_cotj

def guided(nodes,w,n):
    # Normalize costs per edge by the uniform path. Regularize intermediate ratios only.
    idx=[min(range(len(nodes)),key=lambda j:abs(nodes[j]-(1-i/n))) for i in range(n+1)]
    scale=sum(w[i][j] for i,j in zip(idx,idx[1:]))/n
    costs=[row.copy() for row in w]
    for i,t in enumerate(nodes[:-1]):
        target=.36 if i==0 else .55
        for j in range(i+1,len(nodes)-1):
            costs[i][j] += scale*((nodes[j]/t-target)/.25)**2
    path=shortest_path_fixed_steps(nodes,costs,n)
    return [nodes[i] for i in path]

def endpoint_weights(dna):
    nodes=dna['times'][::-1]+[0.]
    w=[[0.]*len(nodes) for _ in nodes]
    for i,(t,c) in enumerate(zip(nodes,dna['dna'][::-1])):
        for j in range(i+1,len(nodes)):w[i][j]=c*((t-nodes[j])/t)**2
    return nodes,w

@torch.inference_mode()
def run():
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    net,_=m.load('official')
    ds=LMDBLatentsDataset(read(m.R/'imagenet-l-xl-20261216'/'protocol.json')['data'],flip_prob=.5)
    torch.manual_seed(314159)
    items=[ds[i] for i in torch.randperm(len(ds))[:512].tolist()]
    x=DiagonalGaussianDistribution(torch.stack([p[0] for p in items]).cuda()).sample()*.18215
    y=torch.tensor([int(p[1]) for p in items],dtype=torch.long,device='cuda')
    batches=[(x[i:i+64],y[i:i+64]) for i in range(0,len(x),64)]
    start=time.time()
    with torch.autocast('cuda',dtype=torch.bfloat16):
        dna=calibrate_meanflow_dna(net,batches,max_samples=512)
    save(P/'plans/dna.json',dna)
    print('endpoint ready',round(time.time()-start,1))
    # Keep sliced projections in FP32. Only network forwards use BF16.
    class Wrapped(torch.nn.Module):
        def forward(self,*args,**kwargs):
            with torch.autocast('cuda',dtype=torch.bfloat16):return net(*args,**kwargs)
    edges=calibrate_marginal_edges(Wrapped().eval(),x,y=y,budgets=(2,4,6),grid_size=24,num_projections=128,batch_size=64)
    save(P/'plans/marginal.json',edges)
    out={}
    for n in [2,4,6]:
        out[str(n)]=dict(cotj=plan_meanflow_cotj(dna,n)['full_times'],
            marginal=plan_marginal_cotj(edges,n)['full_times'],
            cotj_geo=guided(*endpoint_weights(dna),n),
            marginal_geo=guided(edges['times'],edges['weights'],n))
        for g in out[str(n)].values():assert len(g)==n+1 and g[0]==1 and g[-1]==0 and all(a>b for a,b in zip(g,g[1:]))
        print(n,out[str(n)])
    save(P/'plans/frozen.json',out)
    print('frozen reference',round(time.time()-start,1))
if __name__=='__main__':run()
