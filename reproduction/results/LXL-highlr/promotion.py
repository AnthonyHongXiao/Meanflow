"""Release a new time grid separately at each model size and NFE after a paired transfer check."""
from pathlib import Path
import json, math
BASE=Path(__file__).resolve().parent
BENCH=BASE.parent/'imagenet-b2-sampler-benchmark-20261217'
def eligible(item,size,n,sha):
    pairs=item['pairs']
    expected={(f'{size}_{mode}_lr1e-5_w0p3',step) for mode in ('xt','vt') for step in (3000,6000)}
    if len(pairs)!=4 or {(x['arm'],x['step']) for x in pairs}!=expected:return False
    g=item['grid']
    if len(g)!=n+1 or g[0]!=1 or g[-1]!=0 or any(a<=b for a,b in zip(g,g[1:])):return False
    for p in pairs:
        if (p['sha256']!=sha or p['grid']!=g or p['samples']!=50176 or p['seed']!=0 or
            not (0<p['fid']<p['base']<math.inf)):return False
    return sum(p['base']-p['fid'] for p in pairs)/4>=.01
def approved(size,n,sha):
    file=BENCH/f'approved-{size}-{n}.json'
    if not file.is_file():return None
    q=json.loads(file.read_text())
    if eligible(q,size,n,sha):return q
    return None
