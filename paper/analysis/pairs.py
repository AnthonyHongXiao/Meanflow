"""Write Tables 1 and 2, keeping reported, release and post-training results distinct."""
from pathlib import Path
from decimal import Decimal as D, ROUND_DOWN
import csv, json
from io import StringIO
from argparse import ArgumentParser

ROOT=Path(__file__).resolve().parents[1]
def trunc(v):
    return str(D(str(v)).quantize(D('0.01'), rounding=ROUND_DOWN))
def read(key):
    with (ROOT/'data'/f'{key}.csv').open() as f: return list(csv.DictReader(f))
def one(rows):
    out,=rows
    return out
def image(size,base,p,step,b):
    if p==75:
        rows=[one([r for r in read('b2_72k') if r['step']==str(step) and D(r['lr'])==D('3e-6')
                    and D(r['beta'])==D(b) and D(r['p'])==D('.75') and r['nfe']==str(n)]) for n in (1,2)]
        a,c=rows
        assert json.loads(c['grid'])==[1,.36,0] and a['samples']==c['samples']=='50000'
        assert a['arm']==c['arm'] and a['eval_seed']==c['eval_seed']=='0'
        return (a['fid'],c['fid'],'0.36',a['samples'],'b2_72k.csv',a['arm'])
    rows=[r for r in read('imagenet') if r['model']==size and r['base']==base and r['step']==str(step)
          and D(r['lr'])==D('3e-6') and D(r['beta'])==D(b) and D(r['p'])*100==p]
    if not rows: return None
    r=one(rows)
    return (r['fid1'],r['fixed_h036_fid2'] or r['fid2'],'0.36' if r['fixed_h036_fid2'] else r['h'],
            r['samples'],'imagenet.csv',r['run']+'/'+r['arm'])
def cifar(base,p,ep,b):
    r=one([r for r in read('cifar') if r['base']==base and r['space']=='XT' and r['batch']=='64'
           and r['epoch']==str(ep) and D(r['lr'])==D('3e-6') and D(r['beta'])==D(b) and D(r['p'])*100==p])
    assert r['eval_seed']=='67' and r['samples']=='50000' and r['h']=='0.32'
    assert D(r['sigma'])==D('1.01' if base=='MF' else '1.014')
    return (r['fid1'],r['fid2'],r['h'],r['samples'],'cifar.csv',r['run'])

def cifar_matched():
    """Verify the epoch-eight continuations against their original two-budget records."""
    rows=read('cifar_matched')
    assert len(rows)==8 and len({r['source_sha256'] for r in rows})==1
    assert len({r['ema_file_sha256'] for r in rows})==2
    scores={}
    for b,side in [('0','original'),('0.1','plus_bellman')]:
        arm=[r for r in rows if r['side']==side]
        assert len({r['ema_file_sha256'] for r in arm})==1
        f1,f2,h,samples,_,run=cifar('MF',0,8,b)
        for n in (1,2,4,6):
            r=one([x for x in arm if int(x['nfe'])==n])
            assert r['status']=='measured' and r['arm_or_source']==run and r['beta']==b
            assert r['p_percent']=='0' and D(r['lr'])==D('3e-6') and r['updates']=='6248'
            assert r['effective_batch']=='64' and r['train_seed']=='11'
            assert r['eval_seed']=='67' and r['samples']==samples
            grid=json.loads(r['grid'])
            assert len(grid)==n+1 and grid[0]==1 and grid[-1]==0
            assert all(a>c for a,c in zip(grid,grid[1:]))
            if n==2: assert grid[1]==float(h) and D(r['initial_std'])==D('1.01')
            if b=='0.1':
                ref=scores['0',n]
                assert r['grid']==ref['grid'] and r['initial_std']==ref['initial_std']
            assert trunc(r['fid'])==r['display_fid']
            scores[b,n]=r
        assert (scores[b,1]['fid'],scores[b,2]['fid'])==(f1,f2)
    return {key:r['fid'] for key,r in scores.items()}

# Published unconditional CIFAR-10 baselines at NFE 1 and 2.
CIFAR_REFERENCES = {
    'IMM': ('3.20', '1.98', 'https://arxiv.org/pdf/2503.07565#page=7'),
    'CTM': ('1.98', '1.87', 'https://arxiv.org/pdf/2310.02279#page=8'),
}

# iMF Table 3 lists NFE 2 only for XL/2. One guided IMM step costs two NFEs.
IMAGENET_REFERENCES = {
    ('iMF','B/2'): ('3.39','','https://arxiv.org/pdf/2512.02012v2#page=8','Table 3, 640 epochs'),
    ('iMF','M/2'): ('2.27','','https://arxiv.org/pdf/2512.02012v2#page=8','Table 3, 640 epochs'),
    ('iMF','L/2'): ('1.86','','https://arxiv.org/pdf/2512.02012v2#page=8','Table 3, 640 epochs'),
    ('iMF','XL/2'): ('1.72','1.54','https://arxiv.org/pdf/2512.02012v2#page=8','Table 3, 800 epochs'),
    ('IMM','DiT-XL/2'): ('','7.77','https://arxiv.org/pdf/2503.07565#page=7','Table 2, w=1.25, one step, two CFG branches'),
}

def generate():
    artifacts={}
    records=StringIO()
    w=csv.writer(records,lineterminator='\n')
    matched=cifar_matched()
    w.writerow(['Dataset','Method','Backbone','P_percent','Budget','beta','status','FID1','FID2','shown1','shown2','h','samples','file','run','FID4','FID6','shown4','shown6'])
    def write_record(row,extra=None):
        assert len(row)==15
        w.writerow(row+(extra or ['']*4))
    for key,dataset,configs in [
        ('imagenet','ImageNet-256',[
        ('B','MF',0,24000),('B','MF',75,24000),('B','MF',75,72000),('B','MF',0,200160),
        ('XL','MF',0,6000),
        ('Snap','MF',0,6000),('Snap','MF',50,12000),
        ('B/2','iMF',None,None),('M/2','iMF',None,None),('L/2','iMF',None,None),('XL/2','iMF',None,None),
        ('DiT-XL/2','IMM',None,None),('U-Net','CTM',None,None)]),
        ('cifar','CIFAR-10',[('SongUNet','MF',0,8),
                             ('SongUNet','IMM',None,None),('U-Net','CTM',None,None)])]:
        out=[r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lllcc@{}}',r'\toprule',
             r'\textbf{Dataset} & \textbf{Method} & \textbf{Backbone} & \textbf{Original training loss} & \textbf{+ Bellman}\\',r'\midrule']
        for i,(source,base,p,step) in enumerate(configs):
            if (key=='imagenet' and i in (4,7,11)) or (key=='cifar' and i==1): out.append(r'\pairsep')
            net={'B':'SiT-B/2','L':'SiT-L/2','XL':'SiT-XL/2','Snap':'DiT-XL/2'}.get(source,source)
            method={'MF':'MeanFlow'}.get(base,base)
            budget='' if not step else (str(step//1000)+'k' if key=='imagenet' else str(step)+' ep.')
            if step==200160: budget='40 ep.'
            meta='' if not step else r'\,\pairmeta{'+str(p)+r'\%, '+budget+'}'
            url=None
            if base=='iMF':
                url='https://huggingface.co/Lyy0725/iMF/blob/main/iMF-'+net.replace('/','-')+'-full.zip'
                net='iMF-DiT '+net
            elif base=='IMM':
                conf='im256' if key=='imagenet' else 'cifar10'
                url=f'https://github.com/lumalabs/imm/blob/main/configs/{conf}.yaml'
            elif base=='CTM':
                url='https://arxiv.org/abs/2310.02279'
            label=method
            if url: label=r'\href{'+url+'}{'+label+'}'
            cols=[dataset if i==0 else '',label+meta,net]
            left=None
            for b in ['0','0.1']:
                r=None if step is None else (image(source,base,p,step,b) if key=='imagenet' else cifar(base,p,step,b))
                info=[dataset,method,net,p,budget,b]
                if key=='imagenet' and base=='CTM':
                    cols.append(r'\textit{N/A}')
                    write_record(info+['unavailable']+['']*7+['No matching ImageNet-256 release'])
                elif b=='0' and key=='imagenet' and base=='MF' and source in ('XL','Snap'):
                    ref=one([entry for entry in read('starts') if entry['id']==source])
                    a,c=ref['fid1'],ref['fid2']
                    cols.append(r'\origmark{W}\fidpair{'+trunc(a)+'}{'+trunc(c)+'}')
                    write_record([dataset,method,net,'','release','','release',a,c,trunc(a),trunc(c),
                                ref['h'],ref['samples'],'starts.csv',source])
                elif b=='0' and key=='imagenet' and (base,source) in IMAGENET_REFERENCES:
                    a,c,source_url,details=IMAGENET_REFERENCES[base,source]
                    cols.append(r'\origmark{R}\fidpair{'+(a or '-')+'}{'+(c or '-')+'}')
                    write_record([dataset,method,net,'','','','published',a,c,a,c,'','',source_url,details])
                elif b=='0' and key=='cifar' and base in CIFAR_REFERENCES:
                    a,c,source_url=CIFAR_REFERENCES[base]
                    cols.append(r'\origmark{R}\fourfid{'+a+'}{'+c+'}{-}{-}')
                    write_record([dataset,method,net,'','','','published',a,c,a,c,'','',source_url,'Table 1 unconditional'])
                elif r is None:
                    assert not step or (b=='0' and step==200160)
                    cols.append(r'\fourfid{-}{-}{-}{-}' if key=='cifar' else r'\pairpending')
                    write_record(info+['pending']+['']*8)
                else:
                    a,c,h,n,file,run=r
                    if b=='0': left=(h,n)
                    elif left: assert left==(h,n)
                    prefix=r'\origmark{M}' if b=='0' else ''
                    extra=None
                    if key=='cifar':
                        f4,f6=matched[b,4],matched[b,6]
                        file='cifar_matched.csv'
                        extra=[f4,f6,trunc(f4),trunc(f6)]
                        cols.append(prefix+r'\fourfid{'+ '}{'.join(map(trunc,(a,c,f4,f6)))+'}')
                    else:
                        cols.append(prefix+r'\fidpair{'+trunc(a)+'}{'+trunc(c)+'}')
                    write_record(info+['measured',a,c,trunc(a),trunc(c),h,n,file,run],extra)
            out.append(' & '.join(cols)+r' \\')
        out+= [r'\bottomrule',r'\end{tabular*}']
        artifacts[f'tables/paired-{key}.tex']='\n'.join(out)+'\n'
    artifacts['data/paired.csv']=records.getvalue()
    return artifacts

if __name__=='__main__':
    parser=ArgumentParser()
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    assert trunc('5.9985')=='5.99' and trunc('3.059955662851621')=='3.05' and trunc('6.00999')=='6.00'
    for name,data in generate().items():
        if args.check: assert (ROOT/name).read_text()==data,name
        else: (ROOT/name).write_text(data)
        print(name,'OK')
