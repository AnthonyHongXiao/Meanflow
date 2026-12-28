"""Aggregate the measured JSON files. No model, images, or network access required."""
import csv, json, math, statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1]/"reports"/"01-bellman-posttraining"/"data"
SPLIT = {"B": (6,24,36), "L": (6,12,25), "XL": (9,24,68)}

def read(p):
    return json.loads(p.read_bytes())

def rows(p):
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def write(name,items):
    if not items:
        return
    keys = list(dict.fromkeys(k for r in items for k in r))
    with (HERE/(name+".csv")).open("w",newline="",encoding="utf-8") as o:
        w = csv.DictWriter(o,fieldnames=keys,lineterminator="\n")
        w.writeheader()
        w.writerows(items)

def verify(x,y):
    assert math.isclose(x,y,rel_tol=1e-7,abs_tol=1e-7),(x,y)

def prefix(m):
    a,b,h = SPLIT[m]
    return f"{m.lower()}-{a}-{b}-h{h:03}"

def contrasts(m,scores,**info):
    a,b,c,d = (scores[k] for k in ("AA","BA","AB","BB"))
    return dict(model=m,**info,**scores,first=b-a,second=c-a,interaction=d-b-c+a,total=d-a)

def base(data):
    return dict(model=data["model"],early=data["steps"][0],late=data["steps"][1],
                A_sha256=data["sha256"]["A"],B_sha256=data["sha256"]["B"],
                beta=data["recipe"]["beta"],lr=data["recipe"]["lr"],p=data["recipe"]["p"],
                batch=data["recipe"]["batch"],train_seed=data["recipe"]["seed"],
                h=data["h"],seed=data["seed"],samples=data["samples"])

def main():
    records = {p.stem:read(p) for glob in ("*-h*.json","*-confirm.json") for p in sorted(HERE.glob(glob))}
    hashes = {(m["model"],m["step"],m["ema_sha256"]) for m in read(HERE/"ema_checks.json")}
    screens = read(HERE/"A_summary.json")
    cross = []
    for phase in ("screen","formal"):
        rec = screens[phase]
        point = contrasts("XL",rec["fid"],measure="fid2",phase=phase,h=screens["h"],seed=rec["seed"],
                          samples=rec["samples"],stream=rec["paired_stream_sha256"])
        verify(point["total"],rec["delta"])
        cross.append(point)
    fid = {(r["model"],int(r["step"]),float(r["beta"])):r for r in rows(DATA/"imagenet.csv")
           if r["base"]=="iMF" and float(r["p"])==.5 and float(r["lr"])==3e-6}
    starts = {r["id"]:r for r in rows(DATA/"starts.csv")}
    summary, aligned = [],{}
    for key,r in records.items():
        m = r["model"]
        assert max(r["max_abs_closure"].values())<1.e-7
        assert r["space"]=="latent" and r["d_out"]==4096 and r["probes"]==8
        assert r["precision"]=="fp32" and r["samples"] in (256,1024)
        for arm,step in zip("AB",r["steps"]):
            assert (m,step,r["sha256"][arm]) in hashes
            if r["recipe"]["beta"]!=.1 or r["h"]!=SPLIT[m][2]/100 or r["seed"]!=800121:
                continue
            f = starts[m] if step==0 else fid[m,step,.1]
            e = r["arms"][arm*2]
            # Unequal midpoint scores stay missing. No substitution or interpolation.
            f2 = f["fixed_h036_fid2"] if step and m=="B" else (f["fid2"] if float(f["h"])==r["h"] else "")
            row = dict(model=m,step=step,h=r["h"],fid1=f["fid1"],fid2=f2,
                       median1=e["je_one"]["median"],median2=e["je_two"]["median"],
                       mean1=e["je_one"]["mean"],mean2=e["je_two"]["mean"],sha256=r["sha256"][arm])
            if (m,step) in aligned:
                for v in ("mean1","mean2","median1","median2"):
                    verify(row[v],aligned[m,step][v])
            aligned[m,step] = row
        for label,stats in {**r["arms"],**r["paired"]}.items():
            verify(stats["gap"]["mean"],stats["je_residual"]["mean"]+stats["cross"]["mean"])
            verify(stats["je_one"]["mean"]+stats["gap"]["mean"],stats["je_two"]["mean"])
            summary.append(dict(record=key,**base(r),probes=r["probes"],probe_seed=r["probe_seed"],
                                objective="iMF",aux="state",space=r["space"],precision=r["precision"],
                                term=label,**{f"{k}_{p}":v for k,d in stats.items() for p,v in d.items()}))
        if "AB" in r["arms"]:
            point = contrasts(m,{a:t["je_two"]["mean"] for a,t in r["arms"].items()},
                              measure="JE2",phase=key,h=r["h"],seed=r["seed"],samples=r["samples"])
            for field,contrast in zip(("first","second","interaction","total"),
                                      ("BA-AA","AB-AA","BB-BA-AB+AA","BB-AA")):
                verify(point[field],r["paired"][contrast]["je_two"]["mean"])
                point[field+"_se"] = r["paired"][contrast]["je_two"]["se"]
            cross.append(point)
    write("je_summary",summary)
    write("aligned",[aligned[key] for key in sorted(aligned)])
    write("cross_hop",cross)
    control = []
    def add(metric,h,baseline,active,unc0="",unc1=""):
        control.append(dict(model="B",early=6000,late=24000,objective="iMF",lr=3e-6,p=.5,train_seed=137,
                            metric=metric,h=h,delta_beta0=baseline,delta_beta01=active,
                            beta01_minus_beta0=active-baseline,se_beta0=unc0,se_beta01=unc1))
    for metric,col,h in [("fid1","fid1",""),("fid2","fixed_h036_fid2",.36)]:
        add(metric,h,*[float(fid["B",24000,b][col])-float(fid["B",6000,b][col]) for b in (0,.1)])
    for h in (36,50):
        p0,p1 = (records[f"b{tag}-6-24-h{h:03}"] for tag in ("-control",""))
        assert {k:v for k,v in p0["recipe"].items() if k!="beta"}=={k:v for k,v in p1["recipe"].items() if k!="beta"}
        assert p0["recipe"]["beta"]==0 and p1["recipe"]["beta"]==.1
        assert p0["ema_checks"][0]["source_sha256"]==p1["ema_checks"][0]["source_sha256"]
        for key in ("je_one","je_two","gap"):
            add(key,h/100,*(r["paired"]["BB-AA"][key][s] for s in ("mean","se") for r in (p0,p1)))
    write("lambda_control",control)
    for mode in ("direction","propagation"):
        out = []
        for path in sorted(HERE.glob("*-geometry.json")):
            d = read(path)
            out += [dict(**base(d),**r) for r in d[mode]]
        write(mode,out)
    out = []
    for path in sorted(HERE.glob("*-readout.json")):
        d = read(path)
        for space,dim in d["dimensions"].items():
            for k,vals in d[space+"_stats"].items():
                out.append(dict(**base(d),space=space,dimension=dim,scale=d["scale"],precision=d["precision"],
                                probe_seed=d["probe_seed"],probes=d["probes"],arm=k,
                                **{f"{metric}_{stat}":x for metric,data in vals.items() for stat,x in data.items()}))
    write("readout",out)
    if (HERE/"xl-moments.json").exists():
        mdata = read(HERE/"xl-moments.json")
        assert mdata["sha256"]==records["xl-9-24-h068"]["sha256"] and mdata["h"]==.68
        pieces = []
        for seed in mdata["seeds"]+["pooled"]:
            for nfe in (1,2):
                a,b = sorted((r for r in mdata["rows"] if r["seed"]==seed and r["nfe"]==nfe),
                             key=lambda r:r["arm"])
                assert (a["arm"],b["arm"])==("A","B")
                diffs = dict(arm="B-A",seed=seed,nfe=nfe,n=b["n"],
                             **{key:b[key]-a[key] for key in ["mean","scale","shape","fid"]})
                for r in (a,b,diffs):
                    verify(r["fid"],r["mean"]+r["scale"]+r["shape"])
                    pieces.append(r)
        write("fid_moments",pieces)
        if (HERE/"xl-moments-cross.json").exists():
            mixed = read(HERE/"xl-moments-cross.json")
            for k in ["model","steps","h","sha256","n_per_seed","batch","precision","scale","eval","reference"]:
                assert mixed[k]==mdata[k]
            assert mixed["seeds"]==mdata["seeds"][:1]
            seed = mixed["seeds"][0]
            table = {x["arm"]:x for x in mixed["rows"] if x["nfe"]==2 and x["seed"]==seed}
            table.update({x["arm"]*2:x for x in mdata["rows"] if x["nfe"]==2 and x["seed"]==seed})
            assert set(table)==set(("AA","AB","BA","BB"))
            assert {r["n"] for r in table.values()}=={mixed["n_per_seed"]}
            output = [contrasts("XL",{k:r[s] for k,r in table.items()},measure=s,h=.68,seed=seed,n=4096)
                      for s in ("mean","scale","shape","fid")]
            for v in ("AA","AB","BA","BB","first","second","interaction","total"):
                verify(output[-1][v],sum(r[v] for r in output[:-1]))
            write("moment_cross",output)
    spectrum = []
    for path in sorted(HERE.glob("*-spectrum.json")):
        d = read(path)
        assert read(HERE/path.name.replace("spectrum","geometry"))["sha256"]==d["sha256"]
        for key,stats in d["results"].items():
            for m in ("one","two"):
                spectrum.append(dict(model=d["model"],h=d["h"],seed=d["seed"],probes=d["probes"],arm=key,
                                     nfe=1 if m=="one" else 2,samples=d["samples"],
                                     **{k+"_"+s:v for k in ("sigma","stable_rank","relative_gain","je")
                                        for s,v in stats[m+"_"+k].items()}))
    write("spectrum",spectrum)
    recs = []
    for row in rows(HERE.parents[1]/"je_followup"/"pilot"/"paired_fid.csv"):
        if row["checkpoint"]=="bellman_6k" and row["method"] in ("fixed_B","uniform","rollout"):
            for seed in range(3):
                recs.append(dict(model="B",method=row["method"],h=float(row["h"]),seed=seed,
                                 fid=float(row[f"fid_seed{seed}"]),count=int(row["samples_per_seed"]),source="pilot"))
    for path in sorted((HERE/"sampler").glob("*.json")):
        r = read(path)
        if "fid" in r:
            recs.append(dict(**r,source="JE-SPLIT-02"))
    write("sampler",recs)
    print("paired measurements:",len(records),"cross rows:",len(cross),"aligned points:",len(aligned))
    for m,method in sorted({(r["model"],r["method"]) for r in recs}):
        sub = [x["fid"] for x in recs if x["model"]==m and x["method"]==method]
        if len(sub)==3:
            print(m,method,round(statistics.mean(sub),6))

if __name__=="__main__":
    main()
