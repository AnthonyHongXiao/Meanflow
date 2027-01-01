"""Build before/after tables from measured releases. Keep equal-budget controls in the figures."""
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
def mf_l2(step):
    """The fixed-grid L/2 study has its own matched zero-step measurement."""
    x,y=sorted((r for r in read('l2_mf') if r['step']==str(step)),key=lambda r:int(r['nfe']))
    assert [x['nfe'],y['nfe']]==['1','2']
    assert [json.loads(r['grid']) for r in (x,y)]==[[1.,0.],[1.,.2,0.]]
    arm='l_xt_official_r50_w0p1' if step else 'l_source'
    for r in (x,y):
        assert r['arm']==arm and r['size']=='L' and r['route']=='fixed'
        assert r['samples']=='50176' and r['eval_seed']=='0'
    return x['fid'],y['fid'],'0.2',x['samples'],'l2_mf.csv',arm

def image(size,base,p,step,b):
    if (size,base,p,D(b))==('L','MF',50,D('0.1')):
        return mf_l2(step)
    if p==75:
        rows=[one([r for r in read('b2_72k') if r['step']==str(step) and D(r['lr'])==D('3e-6')
                    and D(r['beta'])==D(b) and D(r['p'])==D('.75') and r['nfe']==str(n)]) for n in (1,2)]
        a,c=rows
        assert json.loads(c['grid'])==[1,.36,0] and a['samples']==c['samples']=='50000'
        assert a['arm']==c['arm'] and a['eval_seed']==c['eval_seed']=='0'
        return (a['fid'],c['fid'],'0.36',a['samples'],'b2_72k.csv',a['arm'])
    source='imagenet_late' if (size=='Snap' and step>=18000) or (size=='L' and step>51000) else 'imagenet'
    rows=[r for r in read(source) if r['model']==size and r['base']==base and r['step']==str(step)
          and D(r['lr'])==D('3e-6') and D(r['beta'])==D(b) and D(r['p'])*100==p]
    if not rows: return None
    r=one(rows)
    return (r['fid1'],r['fixed_h036_fid2'] or r['fid2'],'0.36' if r['fixed_h036_fid2'] else r['h'],
            r['samples'],source+'.csv',r['run']+'/'+r['arm'])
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

def transfer_records():
    """Release measurements and first-epoch results, never matched beta-zero arms."""
    src=ROOT/'data'
    bfile='posttrain/I-B/epoch-01-bs256.json'
    xfile='posttrain/I-XL/epoch-00.json'
    ifile='posttrain/IN-IMM/epoch-01.json'
    b=json.loads((src/bfile).read_text())
    old=json.loads((src/'posttrain/I-B/epoch-01.json').read_text())
    xl=json.loads((src/xfile).read_text())
    imm=json.loads((src/ifile).read_text())

    def native(rows,model,epoch,step,filename,arm,guidance):
        first,second=rows
        assert first['ema_sha256']==second['ema_sha256']
        for n,r in enumerate(rows,1):
            assert (r['model'],r['epoch'],r['step'],r['nfe'])==(model,epoch,step,n)
            assert (r['seed'],r['batch'],r['samples'])==(99,80,50000)
            assert (r['omega'],r['interval'])==guidance[n-1]
            assert r['grid']==([1,0] if n==1 else [1,.5,0])
            assert r['reference']=='imagenet_256_fid_stats.npz'
            assert r['evaluator']=='official JAX Inception, 2048 pooled features'
        return (first['fid'],second['fid'],'0.5',first['samples'],filename,arm)

    scores=b['scores']
    assert b['source_sha256']==old['source_sha256']
    assert old['training']==b['training']['batch1024']
    assert old['scores']==scores['release'][1:]+scores['batch1024']
    assert len({r[0]['ema_sha256'] for r in scores.values()})==3
    imf={}
    for arm,batch,updates in [('release',0,0),('batch256',256,5004),('batch1024',1024,1251)]:
        if batch:
            t=b['training'][arm]
            assert (t['effective_batch'],t['updates'],t['seed'])==(batch,updates,42)
            assert (t['beta'],t['p_equal'],t['lr'])==(.1,.5,3e-6)
        imf[arm]=native(scores[arm],'iMF-B/2',int(batch>0),800640+updates,bfile,arm,[(8,[.4,.65])]*2)
    assert list(imf['release'][:2])==b['review']['release_fid']
    assert list(imf['batch256'][:2])==b['review']['fid']
    assert list(imf['batch1024'][:2])==b['review']['reference_bs1024']

    # IMM uses both CFG branches for a single step. No NFE 1 or midpoint exists.
    assert (imm['model'],imm['temb'],imm['epoch'],imm['step'])==('IMM DiT-XL/2','identity',1,312)
    assert (imm['grid'],imm['step_count'],imm['nfe'],imm['cfg_scale'])==([.994,0],1,2,1.25)
    assert (imm['eval_seed'],imm['generated_samples'])==(0,50000)
    assert abs(imm['fid']-imm['release_fid']-imm['delta'])<1e-12
    return {
        ('iMF','B/2'):{'release':imf['release'],'interim':imf['batch256']},
        ('iMF','XL/2'):{'release':native(xl,'iMF-XL/2',0,1000800,xfile,'release',
                                         [(8,[.42,.62]),(4,[.36,.64])])},
        ('IMM','DiT-XL/2'):{'release':('',imm['release_fid'],'',50000,ifile,'release_fid'),
                            'interim':('',imm['fid'],'',50000,ifile,'fid')},
    }

def transfer_table():
    """Report each one-epoch arm against its own release before truncating FID."""
    base=ROOT/'data/posttrain'
    b=json.loads((base/'I-B/epoch-01-bs256.json').read_text())
    imm=json.loads((base/'IN-IMM/epoch-01.json').read_text())
    rows=[]
    def row(label,batch,updates,start,finish):
        def fidpair(values):
            return r'\fidpair{'+ '}{'.join('-' if v is None else trunc(v) for v in values)+'}'
        delta=['-' if a is None else f'$' + format(z-a,'+.5f')+'$' for a,z in zip(start,finish)]
        rows.append(' & '.join([label,f'{batch:,}',f'{updates:,}',fidpair(start),fidpair(finish),*delta])+r' \\')
    for key in ['batch256','batch1024']:
        t=b['training'][key]
        assert t['effective_batch']*t['updates']==1281024
        row('iMF B/2',t['effective_batch'],t['updates'],b['review']['release_fid'],
             [item['fid'] for item in b['scores'][key]])
    row('IMM XL/2',4096,imm['step'],[None,imm['release_fid']],[None,imm['fid']])
    return '\n'.join(rows)+'\n'

def longer_budgets(size,kind,p,step,entry):
    """Accept an additional score only for the recorded checkpoint and generation protocol."""
    if size not in ('B','L','XL'):
        return ('','')
    if not step:
        arm={'B':'official','L':'l_source','XL':'xl_source'}[size]
    elif kind=='MF' and size=='B' and (p,step) in ((0,24000),(0,72000),(75,24000),(75,72000)):
        arm='lr3e-6_w0p1_official_state' if p else 'b2_xt_r0_lr3e-6_w0p1'+('_to144' if step==72000 else '')
        # The long-run archive names the P=0 arm differently. Verify both reference scores.
        for n in (1,2):
            match=one([a for a in read('b2_72k') if (a['arm'],int(a['step']),int(a['nfe']))==(arm,step,n)])
            assert (D(match['fid']),D(match['beta']),D(match['lr']),D(match['p'])*100)==(D(entry[n-1]),D('.1'),D('3e-6'),p)
    elif (size,kind,p,step)==('L','MF',50,3000):
        arm=entry[-1]
    else:
        return ('','')
    out=[]
    for n in (4,6):
        a=one([a for a in read('imagenet_nfe46') if (a['size'],a['arm'],int(a['step']),int(a['nfe']))==(size,arm,step,n)])
        assert int(a['samples'])==int(entry[3]) and a['eval_seed']=='0'
        h,q=((.36,.55) if step else (.6,.62)) if size=='B' else (.25,.45)
        grid=json.loads(a['grid'])
        assert len(grid)==n+1 and grid[0]==1 and grid[-1]==0
        assert all(abs(grid[j+1]-h*q**j)<1e-12 for j in range(n-1))
        out.append(a['fid'])
    return out

def headings(image):
    first=(r'Base loss & Backbone & $P$ & Updates & $h_0\to h_1$'
           if image else r'Base loss & Backbone & $P$ & $\beta$ & Seed')
    widths=(45,45,16,32,44) if image else (61,42,18,18,40)
    first=' & '.join(r'\makebox['+str(w)+'pt]['+pos+']{'+v+'}' for w,pos,v in zip(widths,'llccc',first.split(' & ')))
    budget=' & '.join(r'\nfehead{'+str(n)+'}' for n in (1,2,4,6))
    return [r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}llccc*{4}{c}*{4}{c}r@{\hspace{3pt}}}',r'\toprule',
            r'\multicolumn{5}{@{}l}{\textbf{Training setup}} & \multicolumn{4}{c}{\textbf{Starting FID} $\downarrow$} & \multicolumn{5}{c@{}}{\textcolor{teal}{\textbf{Post-training FID} $\downarrow$}}\\',
            r'\cmidrule(r{5pt}){1-5}\cmidrule(lr{4pt}){6-9}\cmidrule(l{4pt}){10-14}',
            first+' & '+budget+' & '+budget+r' & $\Delta_2$ \\',r'\midrule']

def percent(a,b):
    v=100*(D(b)/D(a)-1)
    t=format(v,'+.1f' if abs(v)>=D('0.1') else '+.2f')
    body='$'+t+r'\%$'
    return r'\textcolor{teal}{'+body+'}' if v<0 else body

def selected_step(size,kind,p):
    if (size,kind)==('L','MF'):
        steps=sorted({int(r['step']) for r in read('l2_mf') if int(r['step'])>0})
    else:
        steps=[int(r['step']) for r in read('imagenet')+read('imagenet_late')
               if r['model']==size and r['base']==kind and D(r['p'])*100==p and
               D(r['lr'])==D('3e-6') and D(r['beta'])==D('0.1') and r['fid1'] and r['fid2']]
    assert steps and len(steps)==len(set(steps))
    return min(steps,key=lambda t:(D(image(size,kind,p,t,'0.1')[1]),t))

def ablation_rows():
    """Matched budgets for B/2, training horizons for the other comparisons."""
    groups=[
        [('B','MF',p,t) for t in (24000,72000) for p in (0,75)],
        [('B','iMF',50,t) for t in (120000,144000,200160)],
        [('Snap','MF',p,t) for p in (0,50) for t in (6000,12000,18000,48000)],
        [('XL','iMF',50,120000)]]
    rows=[]
    buffer=StringIO()
    writer=csv.writer(buffer,lineterminator='\n')
    writer.writerow('model base p_percent step h samples eval_seed fid1 fid2 fid4 fid6 file run'.split())
    for group in groups:
        if rows: rows.append(r'\pairsep')
        for size,kind,p,t in group:
            rec=image(size,kind,p,t,'0.1')
            f1,f2,h,n,file,arm=rec
            f4,f6=longer_budgets(size,kind,p,t,rec)
            writer.writerow([size,kind,p,t,h,n,0,f1,f2,f4,f6,file,arm])
            name={'B':'SiT-B/2','XL':'SiT-XL/2','Snap':'DiT-XL/2'}[size]
            display=[trunc(x) if x else r'\missfid{}' for x in (f1,f2,f4,f6)]
            if size=='B' and kind=='MF' and p==0:
                other=image(size,kind,75,t,'0.1')
                other_scores=[*other[:2],*longer_budgets(size,kind,75,t,other)]
                assert all(D(x)<D(y) for x,y in zip([f1,f2,f4,f6],other_scores))
                display=[r'\textbf{'+x+'}' for x in display]
            loss='MF' if kind=='MF' else r'iMF$_{\rm sb}$'
            row=[name,loss,str(p)+r'\%',f'{t:,}',f'{float(h):.3f}',*display]
            rows.append(' & '.join(row)+r' \\')
    return '\n'.join(rows)+'\n',buffer.getvalue()

def generate():
    """Both numeric columns are local measurements. Each row follows one initialization."""
    artifacts={}
    records=StringIO()
    w=csv.writer(records,lineterminator='\n')
    matched=cifar_matched()
    transfers=transfer_records()
    releases={r['id']:r for r in read('starts')}
    w.writerow(['dataset','method','backbone','p_percent','aux','post_beta','added_updates','eval_seed','side','fid1','fid2','fid4','fid6',
                'shown1','shown2','shown4','shown6','h','samples','file','run'])
    starts={}
    def scores(row,side,entry,extra=()):
        a,c,h,n,file,run=entry
        full=[a,c,*extra]
        shown=[trunc(v) if v!='' else '' for v in full]
        pad=['']*(4-len(full))
        w.writerow([*row,side,*full,*pad,*shown,*pad,h,n,file,run])
        assert len(full)==4
        if side=='start':
            starts[tuple(row)]=shown
        else:
            before=starts[tuple(row)]
            shown=[r'\textbf{'+v+'}' if v and a and D(v)<D(a) else v for a,v in zip(before,shown)]
        return ' & '.join(v or r'\missfid{}' for v in shown)
    def format_h(h):
        if h=='':return '-'
        return f'{float(h):.3f}'.rstrip('0').rstrip('.')
    im=headings(True)
    # Distinct starting models and base objectives define different configurations.
    # Use full-precision two-call FID under the original evaluation protocol.
    runs=[('B','MF',0), ('L','MF',50), ('L','iMF',50), ('XL','MF',0),
          ('XL','iMF',50), ('Snap','MF',0), ('Snap','MF',50)]
    assert len(set(runs))==len(runs)
    selected=[(size,loss,p,selected_step(size,loss,p)) for size,loss,p in runs]
    assert selected[0]==('B','MF',0,200160)
    selected.append(('DiT-XL/2','IMM',None,312))
    for source,kind,p,step in selected:
        native=(kind,source) in transfers
        if native:
            pair=transfers[kind,source]
            start,end=pair['release'],pair['interim']
            method=label=kind
            net='iMF-DiT B/2' if kind=='iMF' else source
            im.append(r'\pairsep')
        else:
            ref=releases[source]
            start=(ref['fid1'],ref['fid2'],ref['h'],ref['samples'],'starts.csv',source)
            end=image(source,kind,p,step,'0.1')
            net={'B':'SiT-B/2','L':'SiT-L/2','XL':'SiT-XL/2','Snap':'DiT-XL/2'}[source]
            method='MeanFlow' if kind=='MF' else 'iMF_sb'
            label='MeanFlow' if kind=='MF' else r'iMF$_{\rm sb}$'
            if (source,kind)==('L','MF'):
                start=mf_l2(0)
                label+=r'$^\dagger$'
            if (source,kind,p) in [('L','MF',50),('XL','MF',0),('Snap','MF',0)]:
                im.append(r'\pairsep')
        assert end and int(start[3])==int(end[3])
        row=['ImageNet-256',method,net,p,'XT','0.1',step,99 if native and kind=='iMF' else 0]
        grid=(r'$'+format_h(start[2])+r'\to '+format_h(end[2])+'$') if start[2]!='' else r'\missfid{}'
        im.append(' & '.join([label,net,str(p)+r'\%' if p is not None else r'\missfid{}',f'{step:,}',grid,
                              scores(row,'start',start,longer_budgets(source,kind,p,0,start)),
                              scores(row,'post',end,longer_budgets(source,kind,p,step,end)),percent(start[1],end[1])+(r'\rlap{\textsuperscript{*}}' if start[2] and D(start[2])!=D(end[2]) else '')])+r' \\')
    im+=[r'\bottomrule',r'\end{tabular*}']
    artifacts['tables/paired-imagenet.tex']='\n'.join(im)+'\n'

    ci=headings(False)
    release=one([r for r in read('cifar') if r['epoch']=='0'])
    assert (release['run'],release['eval_seed'],release['samples'])==('official','67','50000')
    for aux,p,b,seed in [('XT',0,'0.1',67),('XT',25,'0.5',0),('VT',25,'0.5',0)]:
        row=['CIFAR-10','MeanFlow','SongUNet',p,aux,b,6248,seed]
        if seed==67:
            start=tuple(release[k] for k in ('fid1','fid2','h','samples'))+('cifar.csv',release['run'])
            f1,f2,h,n,_,run=cifar('MF',0,8,b)
            left=scores(row,'start',start,('',''))
            right=scores(row,'post',(f1,f2,h,n,'cifar_matched.csv',run),(matched[b,4],matched[b,6]))
        else:
            track=read(aux.lower())
            def entry(epoch):
                r=one([x for x in track if int(x['epoch'])==epoch])
                assert int(r['step'])==epoch*781
                f=[r[f'fid_nfe{k}'] for k in (1,2,4,6)]
                return scores(row,'start' if epoch==0 else 'post',
                              (*f[:2],'',50000,aux.lower()+'.csv',f'epoch {epoch}'),f[2:])
            left,right=entry(0),entry(8)
            track_start,track_end=[one([r for r in track if int(r["epoch"])==k])["fid_nfe2"] for k in (0,8)]
        ci.append(' & '.join(['MeanFlow ('+aux+')','SongUNet',str(p)+r'\%',b,str(seed),left,right,percent(release["fid2"] if seed==67 else track_start, f2 if seed==67 else track_end)])+r' \\')
    ci+=[r'\bottomrule',r'\end{tabular*}']
    artifacts['tables/paired-cifar.tex']='\n'.join(ci)+'\n'
    artifacts['data/paired.csv']=records.getvalue()
    artifacts['tables/transfer.tex']=transfer_table()
    artifacts['tables/ablations.tex'],artifacts['data/ablations.csv']=ablation_rows()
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
