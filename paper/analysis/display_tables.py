"""Render all absolute FIDs with decimal truncation. Do not rescale signed changes or midpoints."""
import re,csv
from io import StringIO
from decimal import Decimal, ROUND_DOWN
from pathlib import Path
from pairs import ROOT,trunc,generate,transfer_records,read

def render(key,columns):
    result=[]
    for row in (ROOT/'tables'/f'{key}.tex').read_text().splitlines():
        if '&' in row and not row.startswith('%'):
            cells=row.split('&')
            for i in columns:
                if len(cells)<=abs(i) and i>=0: continue
                def format_score(m):
                    x=Decimal(m.group())
                    # A five-decimal transcription that sits on a cent boundary
                    # needs the full source measurement before truncation.
                    if x>=1 and x*100==int(x*100) and len(m.group().split('.')[1])>=4:
                        if key=='b2_beta':
                            fields=cells
                            step=int(fields[1].strip().rstrip('K'))*1000
                            match=[r for r in csv.DictReader((ROOT/'data/imagenet.csv').open()) if r['model']=='B'
                              and r['base']==fields[0].strip() and int(r['step'])==step and float(r['lr'])==3e-6
                              and float(r['beta'])==(0 if i in (2,5) else .1) and float(r['p'])==(.5 if fields[0].strip()=='iMF' else 0)]
                            r,=match
                            x=Decimal(r['fid1'] if i in (2,3) else (r['fixed_h036_fid2'] or r['fid2']))
                        elif key=='cifar' and x==Decimal('2.06800'):
                            a=[Decimal(r['fid']) for r in csv.DictReader((ROOT/'data/cifar_long.csv').open()) if r['space']=='XT' and r['route']=='geometric' and r['nfe']=='4' and r['eval_seed'] in ('2237','2621')]
                            assert len(a)==2
                            x=sum(a)/2
                        else: raise ValueError((key,row,m.group()))
                    return trunc(x)
                cells[i]=re.sub(r'(?<![\d.])\d+\.\d{3,}(?!\d)',format_score,cells[i])
            row='&'.join(cells)
            if key in ('b2_sampler','b2_beta') and row.startswith('iMF &'):
                row=row.replace('iMF &',r'iMF$_{\rm sb}$ &')
        result.append(row)
    return '\n'.join(result)+'\n'
def gain_cells():
    """Filter only continuation scores in the external comparison (Table 7)."""
    rows = list(csv.DictReader(StringIO(generate()['data/paired.csv'])))
    output = {}
    for a,b in zip(rows[::2],rows[1::2]):
        if a['dataset']!='ImageNet-256' or a['method'] not in ('MeanFlow','iMF_sb'):
            continue
        assert (a['side'],b['side'])==('start','post')
        source='Snap' if a['backbone'].startswith('DiT-') else 'ZhuYu'
        model=a['backbone'].split('-',1)[1]
        method=r'\mf{}' if a['method']=='MeanFlow' else r'\imf{}'
        identity=(method,model,source+' + ours',a['added_updates'],a['p_percent'])
        assert identity not in output
        values=[]
        for key in ('fid1','fid2'):
            assert a[key] and b[key]
            values.append('('+trunc(b[key])+')' if Decimal(b[key])<Decimal(a[key]) else r'$\circ$')
        output[identity]=values
    return output

def provenance(key,content):
    """Align literature and local FIDs only for the corresponding public release."""
    result=[]
    if key=='imagenet':
        rel=transfer_records()
        gains=gain_cells()
        z=next(x for x in read('starts') if x['id']=='Snap')
        snap=(z['fid1'],z['fid2'])
    def local(v):
        return '('+trunc(v)+')'
    def join_scores(before,values):
        return [(b+' ' if b!='---' else '')+local(v) for b,v in zip(before,values)]
    for line in content.splitlines():
        if key=='imagenet':
            line=line.replace('published ablations and full models','published models and release evaluations')
        if ' & ' in line and line.endswith(r'\\'):
            cells=line[:-2].strip().split(' & ')
            if key=='imagenet':
                method,model,src=cells[:3]
                if src.startswith('Reprod.') and model=='XL/2':
                    assert cells[-2:]==['3.47','2.46']
                    snap_published=cells[-2:]
                    continue
                if src=='Snap release':
                    assert cells[-2:]==list(map(trunc,snap))
                    cells[2]=r'Snap~\citep{zhang2026alphaflow}'
                    cells[-2:]=join_scores(snap_published,snap)
                elif method=='iMF' and src.startswith('Main,') and model in ('B/2','XL/2'):
                    rec=rel['iMF',model]['release']
                    cells[-3]='0.50'
                    cells[-2:]=join_scores(cells[-2:],rec[:2])
                elif ' + ours' in src:
                    identity=(method,model,src,cells[4].replace(',',''),cells[5].replace(r'\%',''))
                    cells[-2:]=gains.pop(identity)
                elif src=='ZhuYu release':
                    cells[-2:]=[local(x) for x in cells[-2:]]
            elif key=='cifar' and (cells[1]=='Released EMA' or cells[0].startswith(r'\mf{}')):
                cells[-4:]=[re.sub(r'^(\d+\.\d\d)',r'(\1)',v) for v in cells[-4:]]
            line=' & '.join(cells)+r' \\'
        result.append(line)
    if key=='imagenet':
        assert not gains
    return '\n'.join(result)+'\n'

def cifar_grid():
    """The CIFAR ablation table alone displays six decimals, read from the original unrounded runs."""
    with (ROOT / 'data/cifar.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['base']=='MF' and r['batch']=='64'
                and 1 <= int(r['epoch']) <= 10]
    assert len(rows)==220
    keys = ('fid1','fid2')
    best = {k:min(Decimal(r[k]) for r in rows) for k in keys}
    def six(v):
        return str(v.quantize(Decimal('0.000001'),rounding=ROUND_DOWN))
    result=[]
    used=set()
    for template in (ROOT / 'tables/cifar_grid.tex').read_text().splitlines():
        if '&' not in template:
            result.append(template)
            continue
        space,rate,p,b=template.split(' & ')[:4]
        group=[r for r in rows if r['space']==space and Decimal(r['lr'])*10**6==Decimal(rate)
               and Decimal(r['p'])*100==Decimal(p) and Decimal(r['beta'])==Decimal(b)]
        group.sort(key=lambda r:int(r['epoch']))
        assert [int(r['epoch']) for r in group]==list(range(1,11))
        run,={r['run'] for r in group}
        assert run not in used
        used.add(run)
        cells=[space,rate,p,b]+[six(Decimal(group[-1][k])) for k in keys]
        for k in keys:
            win=min(group,key=lambda r:Decimal(r[k]))
            v=Decimal(win[k])
            shown=six(v)
            if v==best[k]:
                shown=r'\topscore{'+shown+'}'
            cells.extend([shown,win['epoch']])
        result.append(' & '.join(cells)+r' \\')
    assert len(used)==22
    return '\n'.join(result)+'\n'

def fixed():
    rows=[]
    records=list(csv.DictReader((ROOT/'data/aligned.csv').open()))
    for line in (ROOT/'tables/je_fixed.tex').read_text().splitlines():
        cells=line.split(' & ')
        if len(cells)>1:
            r,=[x for x in records if x['model']==cells[0].split('/')[0] and int(x['step'])==int(cells[1][:-1])*1000]
            cells[2:4]=[trunc(r['fid1']),trunc(r['fid2'])]
        rows.append(' & '.join(cells))
    (ROOT/'tables/je_fixed-display.tex').write_text('\n'.join(rows)+'\n')

if __name__=='__main__':
    from cifar_ablation import run as cifar_short
    cifar_short(False)
    fixed()
    for k,cols in {'imagenet':[-2,-1],'cifar':[-4,-3,-2,-1],'b2_beta':[2,3,5,6],
        'b2_sampler':[2,3],'batches':[2,3,4,6],'heldout':[5,6]}.items():
        data=render(k,cols)
        if k in ('cifar','imagenet'): data=provenance(k,data)
        if k.startswith('cifar'): assert 'imf' not in data.lower()
        (ROOT/'tables'/f'{k}-display.tex').write_text(data)
    (ROOT/'tables/cifar_grid-display.tex').write_text(cifar_grid())
    for path,data in generate().items(): (ROOT/path).write_text(data)
