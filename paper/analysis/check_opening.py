"""Validate paired model outputs, metric provenance, and figure inputs without loading weights."""
from pathlib import Path
import csv, json, hashlib
from PIL import Image
import numpy as np
root=Path(__file__).resolve().parents[1]
p=root/'figures'/'opening'
plans=list(csv.DictReader((root/'figures/samples/manifest.csv').open()))
ref=[r for r in plans if r['filename'].startswith('xl-09k-n1-')][:8]
assert len(ref)==8 and [int(r['class_id_0based']) for r in ref]==[196,281,293,101,120,584,313,621]
draws={}
images=set()
for row in ('mf','imf','alpha','beta'):
    if row=='beta' and not (p/'beta.json').exists():
        assert not list(p.glob('beta*.png')), 'Unverified beta images'
        print('No beta EMA outputs. Placeholders expected.')
        continue
    rec=json.loads((p/(row+'.json')).read_text())
    assert rec['model']==row and len(rec['samples'])==16
    for entry in rec['samples']:
        i=entry['seed']-314159
        n=entry['nfe']
        assert n in (1,2) and 0<=i<8 and int(ref[i]['class_id_0based'])==entry['label']
        assert entry['file']==f'{row}-n{n}-{i+1:02d}.png'
        assert entry['h']==(None if n==1 else .297585 if row=='beta' else .55 if row=='alpha' else .5)
        assert entry.get('sampling','trajectory')==('consistency' if row=='alpha' and n==2 else 'trajectory')
        assert entry['noise_sha256']==draws.setdefault(i,entry['noise_sha256'])
        file=p/entry['file']
        with Image.open(file) as im:
            assert im.size==(256,256) and im.mode=='RGB'
            assert np.asarray(im).std()>1
        assert hashlib.sha256(file.read_bytes()).hexdigest()==entry['png_sha256']
        assert entry['png_sha256'] not in images
        images.add(entry['png_sha256'])
assert len(draws)==len(set(draws.values()))==8
print(len(images),'unique RGB 256x256 renders. Eight noise hashes aligned across all available rows and budgets.')
cross=np.array([float(r['fid']) for r in csv.DictReader((root/'data/xl_cross.csv').open())]).reshape(2,2)
a,b,c,d=cross.ravel()
first=(c-a+d-b)/2
second=(b-a+d-c)/2
print('First, second, interaction, first share',first,second,d-c-b+a,first/(d-a))
assert abs(first+second-(d-a))<1e-8 and abs(first/(d-a)-.673)<.0005
# Check the signed trends. Use exactly the fixed-grid segment used in the paper.
seq=sorted((r for r in csv.DictReader((root/'data/imagenet.csv').open()) if r['base']=='iMF' and r['model']=='XL' and float(r['p'])==.5 and float(r['beta'])==.1 and 9000<=int(r['step'])<=33000),key=lambda r:int(r['step']))
assert len(seq)==9 and all(float(r['h'])==.68 for r in seq)
assert all(float(x['fid1'])<float(y['fid1']) and float(x['fid2'])>float(y['fid2']) for x,y in zip(seq,seq[1:]))
for n in [1,2]: print('9k to 24k change at NFE',n,float(seq[5]['fid'+str(n)])-float(seq[0]['fid'+str(n)]))
# Evaluate the population semi-gradient signs and the extra effect at the same SGD learning rate.
tau=np.linspace(0.,1.,1001)
assert np.max(-8+12*tau-8*tau**2)<=-3.5
assert np.all(-1-2*tau<0)
w=np.linspace(0,.04,1001)
for pol,sign in [(2-2*w+25*w*w,-1),(4+4*w+17*w*w,1),(2-4*w+4*w*w,-1)]: assert np.all(sign*np.diff(pol)>0)
print('Sign checks passed.')
