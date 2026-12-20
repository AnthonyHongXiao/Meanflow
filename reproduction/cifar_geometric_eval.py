"""CIFAR-10 Geometric Rollout, one parameterization per worker.
Use --selection with the archived model spec, --six with the frozen six-step results.
"""
from pathlib import Path
from itertools import product
from dataclasses import replace
from types import SimpleNamespace
import argparse
import sys
import json
import time
import math
import statistics

from geometric_rollout import (Schedule, geometric_grid, rollout, HEADS, RATIOS,
                               SCREEN, RERANK, HOLDOUT, INITIAL_STD)
from common import ASSETS, UPSTREAM, ROOT, write_json, sha256
import cifar10

EPOCHS = {"velocity": {1:4, 2:8, 4:13, 6:8}, "x_t": {1:4, 2:8, 4:10, 6:9}}


def refine_for_nfe(path, nfe):
    h = path.times[1]
    q = path.times[2] / h if nfe > 2 else RATIOS[0]
    for offset in (-0.023, 0.023):
        yield geometric_grid(h + offset, q, nfe)
    if nfe > 2:
        for offset in (-0.045, 0.045):
            yield geometric_grid(h, q + offset, nfe)
    for std in (1.010, 1.018):
        yield replace(path, initial_std=std)
    for i in range(2, nfe, 2):
        for direction in (-1, 1):
            times = list(path.times)
            times[i] += 0.24 * (times[i + direction] - times[i])
            yield Schedule(tuple(times), INITIAL_STD)


def calibrate(nfe, score):
    coarse = list(dict.fromkeys(geometric_grid(h,q,nfe) for h,q in product(HEADS,RATIOS)))
    screen = {p: score(p,*SCREEN) for p in coarse}
    centers = sorted(screen, key=screen.get)[:2]
    fine = dict.fromkeys(p for c in centers for p in refine_for_nfe(c,nfe) if p not in screen)
    screen.update((p,score(p,*SCREEN)) for p in fine)
    finalists = sorted(screen,key=screen.get)[:3]
    return min(finalists,key=lambda p:score(p,*RERANK)), len(screen)


def fixed_six(archive,arm):
    [v] = [v for v in archive['rows'] if v['arm']==arm and v['method']=='compact']
    assert v['epoch']==EPOCHS[arm][6]
    p=v['sampler']
    assert not p['gamma'] and not p['history'] and p['span_scale']==1
    return Schedule(tuple(p['times']),p['initial_std'])


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--arm',choices=EPOCHS,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--selection',type=Path,required=True)
    ap.add_argument('--six',type=Path,required=True)
    args=ap.parse_args()
    arm=args.arm
    out=args.out/arm
    models=json.loads(args.selection.read_bytes())['models']
    six=fixed_six(json.loads(args.six.read_bytes()),arm)
    assert HOLDOUT==(2237,2621) and SCREEN==(1319,4096) and RERANK==(1601,16384)
    for ep in set(EPOCHS[arm].values()):
        v=models[f'{arm}-e{ep:02d}']
        assert v['arm']==arm and v['epoch']==ep and sha256(v['checkpoint'])==v['sha256']
    print('checked EMA identities',arm,flush=True)
    import torch
    from torchmetrics.image.fid import FrechetInceptionDistance
    cfg=SimpleNamespace(assets=ASSETS,upstream=UPSTREAM,data=ROOT/'data/cifar10',workers=2,device='cuda:0')
    model,native,device,base_epoch=cifar10.runtime(cfg)
    from models import rng
    from train import get_data_loader
    net=model.net_ema1.eval()
    native.batch_size=128
    loader=get_data_loader(native,is_for_fid=True)
    assert len(loader.dataset)==50000 and not loader.drop_last
    metric=FrechetInceptionDistance(normalize=True,reset_real_features=False).to(device)
    gen=torch.Generator(device=device)
    rows=[]
    with torch.inference_mode():
        for images,_ in loader:
            metric.update(images.to(device),real=True)
        print('reference ready',arm,base_epoch,flush=True)
        for nfe in (2,4,6,1):
            ep=EPOCHS[arm][nfe]
            spec=models[f'{arm}-e{ep:02d}']
            payload=torch.load(spec['checkpoint'],map_location='cpu',weights_only=True,mmap=True)
            assert payload['epoch']==ep
            net.load_state_dict(payload['ema'],strict=True)
            del payload
            db=out/f'scores-{nfe}.json'
            cache=json.loads(db.read_bytes()) if db.exists() else []
            def score(path,seed,count):
                key=dict(arm=arm,epoch=ep,sha256=spec['sha256'],nfe=nfe,seed=seed,
                         samples=count,times=list(path.times),initial_std=path.initial_std)
                assert len(path.times)==nfe+1
                for row in cache:
                    if row['key']==key:
                        return row['fid']
                start=time.monotonic()
                metric.reset()
                for offset in range(0,count,128):
                    gen.manual_seed(rng.fold_in(seed,0,offset//128,base_epoch))
                    noise=torch.randn((min(128,count-offset),3,32,32),device=device,generator=gen)
                    pixels=((rollout(net,noise,path)*.5+.5).clamp(0,1)*255).floor()/255
                    metric.update(pixels,real=False)
                fid=float(metric.compute())
                assert math.isfinite(fid) and fid>0
                row=dict(key=key,fid=fid,seconds=time.monotonic()-start)
                cache.append(row)
                write_json(db,cache)
                print(arm,nfe,len(cache),seed,count,round(fid,6),round(row['seconds'],2),flush=True)
                return fid
            if nfe in (2,4):
                path,k=calibrate(nfe,score)
            else:
                path,k=(six,0) if nfe==6 else (Schedule((1.,0.)),0)
            frozen=dict(arm=arm,nfe=nfe,epoch=ep,sha256=spec['sha256'],times=list(path.times),
                        initial_std=path.initial_std,screened_now=k)
            lock=out/f'frozen-{nfe}.json'
            if lock.exists():
                assert json.loads(lock.read_bytes())==frozen
            else:
                write_json(lock,frozen)
            print('frozen',frozen,flush=True)
            values={str(s):score(path,s,50000) for s in HOLDOUT}
            rows.append(dict(**frozen,samples=50000,fid=values,mean=statistics.mean(values.values()),
                             sd=statistics.stdev(values.values())))
            write_json(out/'results.json',sorted(rows,key=lambda r:r['nfe']))
    write_json(out/'complete.json',dict(arm=arm,nfe=[1,2,4,6],seeds=HOLDOUT,samples=50000))

if __name__=='__main__':
    main()
