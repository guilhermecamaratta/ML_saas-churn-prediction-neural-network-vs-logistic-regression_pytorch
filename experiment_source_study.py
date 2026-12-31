"""Audit the original GRU and compare four observable data sources on future months."""
import argparse
import csv
import gzip
import json
import subprocess
import sys
import tempfile
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import torch
from torch import nn

from configuration import MODELS, PLANS, RESULTS, ROOT
from data import ChurnWindows, prepare
from evaluation import calibrate
from models import create_model
from source_study_simulator import GROUPS, simulate


DEST = RESULTS / "source_study"
CAPACITY = 1000
SPLITS = ("train", "validation", "test")


def queue(score, meta):
    """Resolve ties by account ID, independently on each observation date."""
    chosen = np.zeros(len(score), dtype=bool)
    if not np.isfinite(score).all():
        raise ValueError("Non-finite churn scores.")
    for day in np.unique(meta[:,1]):
        ids = np.flatnonzero(meta[:,1] == day)
        rank = np.lexsort((meta[ids,0], -score[ids]))
        chosen[ids[rank[:CAPACITY]]] = True
    return chosen


def point(y, mask):
    n, positives, alerts = len(y), int(y.sum()), int(mask.sum())
    found = int(y[mask].sum())
    return dict(rows=n, cancellations=positives, alerts=alerts, caught=found, false_alerts=alerts-found,
                precision=found/max(1,alerts), recall=found/max(1,positives))


def curve(y, score):
    order = np.argsort(-score, kind="stable")
    p = score[order]
    ends = np.flatnonzero(np.r_[p[:-1] != p[1:], True])
    tp = y[order].cumsum()[ends]
    return tp/(ends+1), tp/max(1,int(y.sum()))


def evaluate(score, meta):
    y = meta[:,2]
    mask = queue(score, meta)
    precision, recall = curve(y, score)
    out = point(y, mask)
    out["average_precision"] = float(np.sum(precision*np.diff(recall, prepend=0)))
    out["any_cutoff_75_75"] = bool(((precision>=.75) & (recall>=.75)).any())
    out["by_date"] = {int(d): point(y[meta[:,1]==d], mask[meta[:,1]==d]) for d in np.unique(meta[:,1])}
    return out


def save_report(path, report):
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


def tabular(python, directory, inputs, labels):
    # Separate Python environments may supply PyTorch and the tabular libraries.
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder)
        for s, x in inputs.items():
            np.save(work / s, x)
        np.save(work / "labels", labels)
        subprocess.run([python, str(ROOT/"source_study_linear.py"), folder, str(directory)], check=True)
        return {"logistic": {s: np.load(work / f"logistic_{s}.npy") for s in SPLITS[1:]}}


def validation_audit(base, prob, cutoff):
    idx = base["split"]["validation"]
    meta = base["examples"][idx].numpy()
    customer = torch.tensor(meta[:,0])
    profile = base["profile"][customer]
    strata = (profile[:,:len(PLANS)].argmax(1)*4 + profile[:,len(PLANS):len(PLANS)+4].argmax(1)).numpy()
    masks = []
    for rows in torch.arange(len(idx)).split(1024):
        ids, day, _ = base["examples"][idx[rows]].T
        history = base["history"][ids[:,None],day[:,None]+torch.arange(-89,1)].expm1().round()
        used = history[:,:,0] > 0
        # A proxy for established cadence: use in several weeks but on few days.
        prior = used[:,:56]
        weekly = (prior.reshape(-1,8,7).any(2).sum(1)>=4) & (prior.sum(1)<=16)
        masks.append(torch.stack([weekly, used[:,-30:].sum(1)>=12, history[:,:,8].sum(1)>0,
                                  history[:,-30:,6].sum(1)>0],1))
    flags = torch.cat(masks).numpy()
    result = {}
    for policy, alert in (("published_threshold",prob>=cutoff), ("queue_1000",queue(prob,meta))):
        y = meta[:,2].astype(bool)
        categories = {"FP":alert & ~y,"TP":alert & y,"FN":~alert & y,"TN":~alert & ~y}
        rows = {}
        for key, comp in (("FP","TP"),("FN","TN")):
            a,b = categories[key], categories[comp]
            rates = []
            for i,name in enumerate(("weekly_cadence_proxy","frequent_recent_use","prior_payment_failure","recent_ticket")):
                # Standardize the comparison group to the plan/segment mix of the errors.
                comparable = [(a & (strata==s), b & (strata==s)) for s in np.unique(strata[a])
                              if np.any(b & (strata==s))]
                matched = sum(int(u.sum())*flags[v,i].mean() for u,v in comparable)/sum(int(u.sum()) for u,v in comparable)
                rates.append(dict(signal=name,error_count=int(flags[a,i].sum()), error_share=float(flags[a,i].mean()),
                                  comparison=comp,comparison_raw=float(flags[b,i].mean()),comparison_matched=float(matched)))
            rows[key] = rates
        result[policy] = {"counts":{k:int(v.sum()) for k,v in categories.items()}, "signals":rows}
    return result


def original():
    folder = DEST/"original"
    folder.mkdir(parents=True,exist_ok=True)
    base = prepare()
    split = base["split"]
    meta = {s:base["examples"][split[s]].numpy() for s in SPLITS}
    scores = {}
    audit = None
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for name in ("logistic","gru"):
        ck = torch.load(MODELS/f"{name}.pt",weights_only=True,map_location="cpu")
        if ck["preprocessing"]["signature"] != base["signature"]:
            raise ValueError("Original model and data signatures differ.")
        model = create_model(name,**ck["configuration"]).to(device)
        model.load_state_dict(ck["state"])
        model.eval()
        scores[name] = {}
        with torch.no_grad():
            for s in SPLITS[1:]:
                ds = ChurnWindows(base,split[s])
                parts = []
                for ids in torch.arange(len(ds)).split(2048):
                    x,c,_ = ds.__getitems__(ids)
                    parts.append(calibrate(model(x.to(device),c.to(device)),ck["calibration"]).cpu())
                scores[name][s] = torch.cat(parts).numpy()
        if name=="gru":
            audit=validation_audit(base,scores[name]["validation"],ck["threshold"])
    finish(folder,scores,meta,{"validation_error_audit":audit,"source_signature":base["signature"]})


def fit_gru(inputs, meta, path):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)
    tr = inputs["train"]
    mean, sd = tr.mean((0,1)), tr.std((0,1)).clip(.01)
    x = {s: torch.from_numpy((v-mean)/sd).to(device) for s,v in inputs.items()}
    y = torch.tensor(meta["train"][:,2],device=device,dtype=torch.float32)
    net = nn.GRU(tr.shape[2],32,batch_first=True).to(device)
    head = nn.Linear(32+tr.shape[2],1).to(device)
    params = [*net.parameters(), *head.parameters()]
    opt = torch.optim.AdamW(params,lr=.002)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=(1-y).sum()/y.sum())
    def forward(batch):
        _,state = net(batch)
        return head(torch.cat([state[-1],batch[:,-1]-batch.mean(1)],1)).flatten()
    @torch.no_grad()
    def predict(s):
        return torch.cat([forward(batch) for batch in x[s].split(2048)]).cpu().numpy()
    rng = torch.Generator(device=device).manual_seed(42)
    best = -1
    for epoch in range(1,13):
        for ids in torch.randperm(len(y),device=device,generator=rng).split(2048):
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(forward(x["train"][ids]),y[ids])
            loss.backward()
            nn.utils.clip_grad_norm_(params,1.)
            opt.step()
        found = int(meta["validation"][queue(predict("validation"),meta["validation"]),2].sum())
        if found > best:
            best,best_epoch=found,epoch
            state = [{k:v.detach().cpu().clone() for k,v in m.state_dict().items()} for m in (net,head)]
        if epoch-best_epoch>=3:
            break
    net.load_state_dict(state[0])
    head.load_state_dict(state[1])
    torch.save(dict(state=state,mean=torch.from_numpy(mean),sd=torch.from_numpy(sd),epoch=best_epoch),path)
    return {s:predict(s) for s in SPLITS[1:]}


def finish(folder,scores,meta,info):
    valid = {k:evaluate(v["validation"],meta["validation"]) for k,v in scores.items()}
    winner = max(valid,key=lambda k:valid[k]["caught"])
    test = {k:evaluate(v["test"],meta["test"]) for k,v in scores.items()}
    info.update(validation=valid,selected_on_validation=winner,test=test)
    if "gru_base" in scores:
        changes = {}
        m = meta["test"]
        pos = m[:,2].astype(bool)
        assert np.unique(m[pos,0]).size == pos.sum()
        for k, v in scores.items():
            baseline = scores[k.split("_")[0]+"_base"]["test"]
            diff = queue(v["test"],m)[pos].astype(int)-queue(baseline,m)[pos].astype(int)
            margin = 1.96*diff.std(ddof=1)/np.sqrt(len(diff))
            changes[k] = dict(extra_caught=int(diff.sum()), recall_delta=float(diff.mean()),
                              paired_95pct=[float(diff.mean()-margin),float(diff.mean()+margin)])
        info["changes_vs_same_model_base"] = changes
    save_report(folder/"metrics.json",info)
    curves = {}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,5))
    for k,v in scores.items():
        p,r=curve(meta["test"][:,2],v["test"])
        curves[k+"_precision"],curves[k+"_recall"]=p,r
        if "_" not in k or k.endswith(("_base","_all")):
            ax.step(r,p,where="pre",label=k.replace("_"," "),linewidth=1.15)
    ax.axhline(meta["test"][:,2].mean(),color="gray",linestyle=":",label="Churn prevalence")
    ax.set(xlabel="Recall",ylabel="Precision",title="Precision and recall on later dates",xlim=(0,1),ylim=(0,1))
    ax.legend()
    fig.tight_layout()
    fig.savefig(folder/"precision_recall.png",dpi=150)
    plt.close(fig)
    np.savez_compressed(folder/"precision_recall.npz",**curves)
    print(folder, "validation choice",winner,"test",test[winner]["caught"],flush=True)


def scenario(python):
    folder=DEST/"scenario"
    folder.mkdir(parents=True,exist_ok=True)
    raw,accounts,months,y=simulate()
    indices={s:np.flatnonzero(mask) for s,mask in zip(SPLITS,
                (months<=14,(months>=16)&(months<=18),months>=20))}
    metadata=np.column_stack((accounts,months,y))
    meta={s:metadata[ids] for s,ids in indices.items()}
    columns=sum(GROUPS.values(),[])
    date_for=lambda m:(date(2025,1,1)+timedelta(days=30*(int(m)+1)-1)).isoformat()
    np.savez_compressed(folder/"observations.npz",weekly_observations=raw,account_id=accounts,
                        period=months,churn_next_30d=y,columns=np.array(columns))
    with gzip.open(folder/"account_snapshots.csv.gz","wt",encoding="utf-8",newline="") as f:
        w=csv.writer(f)
        w.writerow(["account_id","reference_date","split","churn_next_30d",*columns])
        labels=np.full(len(months),"gap",dtype="<U10")
        for s,ids in indices.items():
            labels[ids]=s
        dates={m:date_for(m) for m in np.unique(months)}
        for i,last in enumerate(raw[:,-1]):
            w.writerow([accounts[i],dates[months[i]],labels[i],y[i],*last.tolist()])
    scores={}
    features={}
    for variant in ("base","workflow","adoption","billing","support","all"):
        groups=list(GROUPS) if variant=="all" else ["base"]+([] if variant=="base" else [variant])
        names=sum((GROUPS[g] for g in groups),[])
        chosen=[columns.index(n) for n in names]
        features[variant]=names
        dest=folder/variant
        dest.mkdir(exist_ok=True)
        inputs={s:np.ascontiguousarray(np.log1p(raw[ids][:,:,chosen])) for s,ids in indices.items()}
        # All three families receive the same weekly observations. Tabular models
        # also receive the same recent-minus-average contrast as the GRU head.
        flat={s:np.concatenate((v.reshape(len(v),-1),v[:,-1]-v.mean(1)),1) for s,v in inputs.items()}
        pred=tabular(python,dest,flat,meta["train"][:,2])
        del flat
        pred["gru"]=fit_gru(inputs,meta,dest/"gru.pt")
        scores.update({f"{k}_{variant}":v for k,v in pred.items()})
        print("Finished source group",variant,flush=True)
    finish(folder,scores,meta,{"scenario_seed":202701,"initial_accounts":32000,"groups":features,
           "dates":{s:[date_for(m) for m in np.unique(v[:,1])] for s,v in meta.items()}})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tabular-python",default=sys.executable)
    parser.add_argument("--phase",choices=["original","scenario","all"],default="all")
    args=parser.parse_args()
    torch.set_num_threads(6)
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
    if args.phase in ("original","all"):
        original()
    if args.phase in ("scenario","all"):
        scenario(args.tabular_python)
