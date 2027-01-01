"""Recover paired B/2 FIDs from a local archive of the evaluation repository."""
import csv, json, sys
from pathlib import Path

def extract(results):
    bench = results / 'B2-sampler-benchmark'
    archive = json.loads((bench / 'verified-2-4-20261218.json').read_text())
    plans = json.loads((bench / 'plans/frozen.json').read_text())
    data = Path(__file__).resolve().parents[1]/'data'
    with (data/'b2_nfe2_screen.csv').open() as f:
        common = {(float(r['h']),int(r['seed'])):r for r in csv.DictReader(f)
                  if r['split']=='screen' and int(r['seed'])<3}
    assert len(common)==27
    rows=[]
    for k in (2,4):
        for seed in (0,1,2):
            tab=archive[f'tables/{k}-{seed}.json']
            assert tab['samples']==50000 and tab['complete'] and tab['seed']==seed
            for method,row in tab['methods'].items():
                grid=row['grid']
                assert (row['seed'],row['samples'])==(seed,50000)
                if method in plans[str(k)]: assert grid==plans[str(k)][method]
                if k==2:
                    item=common.pop((grid[1],seed))
                    assert item['source']==method
                    assert (row['mf'],row['bf'])==(float(item['mf']),float(item['beta01']))
                rows.append((k,method,seed,50000,json.dumps(grid,separators=(',',':')),row['mf'],row['bf']))
    assert len(rows)==51 and len(common)==6
    for (h,seed),item in sorted(common.items()):
        assert item['source']=='screen' and h in (.41,.44)
        rows.append((2,'probe_'+str(h),seed,50000,json.dumps([1.,h,0.],separators=(',',':')),item['mf'],item['beta01']))
    with (data/'b2_schedules.csv').open('w',newline='') as fp:
        w=csv.writer(fp,lineterminator='\n')
        w.writerow('nfe,method,seed,samples,grid,mf,beta01'.split(','))
        w.writerows(sorted(rows))
    print('Verified three common seeds for 19 paired schedules.')

if __name__=='__main__':
    extract(Path(sys.argv[1]))
