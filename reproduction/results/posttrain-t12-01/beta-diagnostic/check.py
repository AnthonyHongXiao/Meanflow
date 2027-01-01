"""Small CPU checks for the v14 paper. Never select a checkpoint on a held-out score."""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[3] / "paper" / "data"


def records(name):
    with (DATA / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (HERE / name).open("w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def paired():
    by = defaultdict(dict)

    def add(method, p, t, k, beta, fid):
        case = by[method, p, int(t), int(k)]
        assert beta not in case
        case[beta] = float(fid)

    for row in records("b2_72k"):
        if float(row["p"]) != .75:
            continue
        k = int(row["nfe"])
        assert json.loads(row["grid"]) == [1.] + [.36 * .55**i for i in range(k-1)] + [0.]
        assert int(row["eval_seed"]) == 0 and int(row["samples"]) == 50000
        assert float(row["lr"]) == 3e-6
        add("B2_MF", .75, row["step"], k, float(row["beta"]), row["fid"])
    for r in records("imagenet"):
        if r["arm"] not in {"mf_xt_p0","mf_beta_xt_p0","b_imf_xt_w0_p50","b_imf_xt_w1_p50"}:
            continue
        if not 0 < int(r["step"]) <= 24000:
            continue
        assert r["model"] == "B" and float(r["lr"]) == 3e-6 and int(r["samples"]) == 50000
        for k, col in enumerate(["fid1","fixed_h036_fid2"], 1):
            add("B2_MF" if r["base"] == "MF" else "B2_shared", float(r["p"]),
                r["step"], k, float(r["beta"]), r[col])
    ci = records("cifar_matched")
    for r in ci:
        pair = [x for x in ci if x["nfe"] == r["nfe"]]
        assert len(pair) == 2
        for key in ("source_sha256","grid","updates","initial_std","lr","train_seed","effective_batch",
                    "p_percent","samples","eval_seed"):
            assert pair[0][key] == pair[1][key]
        add("CIFAR_MF",0.,r["updates"],r["nfe"],float(r["beta"]),r["fid"])
    out = []
    grouped = defaultdict(list)
    for (model,p,t,k), vals in sorted(by.items()):
        for beta in sorted(set(vals) - {0.}):
            delta = vals[beta]-vals[0.]
            out.append(dict(model=model,p=p,step=t,nfe=k,beta=beta,zero=vals[0.],
                            regularized=vals[beta],delta=delta))
            grouped[model,p,beta,k].append((t,delta))
    save("matched.csv",out)
    for key, seq in grouped.items():
        win = sum(v < 0 for _,v in seq)
        print(key, win, "/", len(seq), "last", seq[-1][0], round(seq[-1][1],7),
              "average",round(sum(v for _,v in seq)/len(seq),7))
    assert len(out) == 116


def proxy():
    # Sensitivity to the distance between the reference and the unknown endpoint.
    items = defaultdict(dict)
    for r in records("propagation"):
        if r["arm"] not in {"A","B"}:
            continue
        assert (int(r["seed"]),int(r["samples"])) == (800124,32)
        step = int(r["early" if r["arm"] == "A" else "late"])
        key = r["model"],step,float(r["split"]),int(r["grid"])
        assert r["stat"] not in items[key]
        items[key][r["stat"]] = float(r["mean"])
    assert len(items) == 24
    out = []
    for (model,t,h,g), rec in sorted(items.items()):
        a,b = rec["direct"],rec["total"]
        assert math.isclose(b, rec["p2"]+rec["b2"]+rec["cross"], abs_tol=1.e-6)
        margin = a-b
        assert math.isclose(margin, -rec["delta"],abs_tol=1.e-7)
        # The interpolation amount is an illustration, not the optimizer beta.
        rho = .10
        out.append(dict(model=model,step=t,h=h,reference_calls=g,direct_mse=a,two_mse=b,
                        gap=margin,relative_gap=margin/a,rho=rho,
                        rms_radius=math.sqrt(max(0,(1-rho)*margin)),
                        guaranteed_proxy_reduction_if_ref_exact=rho*margin))
    save("reference_sensitivity.csv",out)
    for g in [16,32]:
        block = [x for x in out if x["reference_calls"]==g]
        print("reference",g, "positive",sum(x["gap"]>0 for x in block),"/",len(block))
        for key in ("relative_gap","gap","rms_radius"):
            print(key, min(x[key] for x in block),max(x[key] for x in block))
    # Verify the identity with perturbations on either side of the reference.
    for sign in (1,-1):
        for e in (-.5,0,.1,1.0):
            d,p = .41,sign*.29
            lhs = ((1-rho)*d+rho*p-e)**2-(d-e)**2
            rhs = -rho*(d*d-p*p)+rho*e**2/(1-rho)
            assert math.isclose(rhs-lhs,rho*(1-rho)*(d-p-e/(1-rho))**2,abs_tol=1.e-12)
        e = (1-rho)*(d-p)
        assert math.isclose(((1-rho)*d+rho*p-e)**2-(d-e)**2,
                            -rho*(d*d-p*p)+rho*e**2/(1-rho),abs_tol=1.e-12)


def split_operator():
    # Frozen, additive endpoint errors in a 1D translation. Density is N(0,1).
    # Midpoint quadrature independently verifies the eigenvalues.
    n = 4096
    for k in [1,2,3,4]:
        avg = sum(((i+.5)/n)**k + (1-(i+.5)/n)**k for i in range(n))/n
        assert abs(avg - 2/(1+k)) < 1e-7
    out = []
    for tag, coeff in [("bias",(1,0,0)),("quadratic",(0,1,0)),("cancellation",(.1,1,-1))]:
        for k in (1,2,4,6,8,10):
            # The analytical Fréchet distance is squared mean shift here.
            before = sum(c/k**i for i,c in enumerate(coeff))
            after = sum(c*(1-.1*(1-2/(i+2)))/k**i for i,c in enumerate(coeff))
            out.append(dict(case=tag,nfe=k,before=before**2,after=after**2,
                            delta=after**2-before**2))
    assert out[-6]["delta"]>0 and out[-5]["delta"]<0
    save("translation.csv",out)
    print("translation test",out[-6:-4])


if __name__ == "__main__":
    paired()
    proxy()
    split_operator()
