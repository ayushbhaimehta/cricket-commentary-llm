"""Fit small visual classifiers on frozen clip features. Evaluation is leave-one-match-out.

The default requires human reviews. --weak is an exploratory comparison with noisy text
references and must never be used as a production release gate.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
import re

import numpy as np

DEFAULT = Path(__file__).resolve().parents[1] / "data/broadcast/stroke_v1"
TASKS = {
    "shot": ("drive","cut","pull","sweep","flick","defend","slog","scoop","leave"),
    "length": ("full","good","short"),
    "side": ("leg","off","straight","behind"),
    "contact": ("hit","left","edged","missed","body"),
}


def selected(row, reviews, task, weak):
    uid = row["delivery_id"]
    review = reviews.get(uid, {})
    status = review.get("status")
    if status == "reject" or (status == "unclear" and (weak or task == "shot")):
        return None
    if weak:
        if "check_board_gap" in row["flags"]:
            return None
        value = row["weak_" + task]
    else:
        value = review.get(task) if status in {"verified","unclear"} else None
    if value and value not in TASKS[task]:
        raise ValueError(f"unknown {task} for {uid}: {value}")
    return value or None


def load_data(folder, model):
    with (folder/"deliveries.csv").open(encoding="utf-8-sig",newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or len({r["delivery_id"] for r in rows}) != len(rows):
        raise ValueError("queue is empty or contains duplicate IDs")
    times, vectors, signatures = [], [], []
    for r in rows:
        uid=r["delivery_id"]
        if not re.fullmatch(r"[0-9]+(?:-[0-9]+){3}", uid):
            raise ValueError(uid)
        window=folder/"frames"/uid
        raw=(window/"window.json").read_bytes()
        meta=json.loads(raw)
        if meta["delivery_id"]!=uid or meta["shot"]!=float(r["verified_time_s"] or r["shot_seconds"]):
            raise ValueError(f"wrong window for {uid}")
        images=b"".join((window/f"{k:02d}.jpg").read_bytes() for k in range(16))
        signature=hashlib.sha256(raw+images).hexdigest()
        signatures.append(hashlib.sha256(images).hexdigest())
        with np.load(folder/"features"/model/(uid+".npz"),allow_pickle=False) as z:
            if str(z["name"])!=model or str(z["signature"])!=signature:
                raise ValueError(f"refresh embeddings for {uid}")
            vectors.append(z["x"])
            times.append(float(z["ms"]))
    if len(set(signatures))!=len(signatures):
        raise ValueError("duplicate window detected. Confirm timestamps before comparing matches")
    x=np.stack(vectors).astype(float)
    if x.ndim!=2 or not np.isfinite(x).all():
        raise ValueError("invalid embeddings")
    return rows,x,times


def unit(x):
    return x / np.maximum(1e-9, np.linalg.norm(x,axis=1,keepdims=True))


def fit(x,y):
    """Closed-form ridge readout on normalized features. No tuning on the held-out match."""
    mean=x.mean(axis=0)
    a=unit(x-mean)
    labels,enc=np.unique(y,return_inverse=True)
    if len(labels)<2:
        raise ValueError("at least two training classes required")
    targets=np.eye(len(labels))[enc]
    bias=targets.mean(axis=0)
    # Dual for small pilots and primal once the dataset grows.
    if len(a) < a.shape[1]:
        w=a.T @ np.linalg.solve(a@a.T+np.eye(len(a)), targets-bias)
    else:
        w=np.linalg.solve(a.T@a+np.eye(a.shape[1]),a.T@(targets-bias))
    return {"mean":mean,"labels":labels,"w":w,"bias":bias}


def predict(x, head):
    scores=unit(x-head["mean"])@head["w"]+head["bias"]
    return head["labels"][scores.argmax(axis=1)]


def metric(y, pred):
    y,pred=np.asarray(y),np.asarray(pred)
    summary={}
    for label in np.unique(y):
        tp=int(((y==label)&(pred==label)).sum())
        n,p=int((y==label).sum()),int((pred==label).sum())
        summary[str(label)]={"support":n,"predicted":p,"right":tp,"f1":2*tp/(n+p)}
    return {"n":len(y),"right":int((y==pred).sum()),"accuracy":float((y==pred).mean()),
            "macro_f1":float(np.mean([d["f1"] for d in summary.values()])),
            "classes":summary,"predictions":dict(Counter(map(str,pred)))}


def evaluate(x, labels, matches):
    y=np.asarray(labels)
    matches=np.asarray(matches)
    groups=sorted(set(matches))
    if len(groups)<2:
        raise ValueError("need labelled examples from at least two distinct matches")
    preds=np.empty(len(y),dtype=object)
    majority=np.empty(len(y),dtype=object)
    out={}
    expected=0
    for group in groups:
        held=matches==group
        train=~held
        head=fit(x[train],y[train])
        preds[held]=predict(x[held],head)
        majority[held]=Counter(y[train]).most_common(1)[0][0]
        # Exact expected hits if the clips within this test match were randomly permuted.
        expected+=sum(n*Counter(preds[held])[c] for c,n in Counter(y[held]).items())/held.sum()
        out[str(group)]={"training_matches":[str(g) for g in groups if g!=group],
                         "training_count":int(train.sum()),"held":metric(y[held],preds[held]),
                         "constant":metric(y[held],majority[held])}
    return {"folds":out,"visual":metric(y,preds),"constant":metric(y,majority),
            "randomly_reassigned_expected_accuracy":float(expected/len(y))},preds


def run(folder,model,weak):
    saved=folder/"reviews.json"
    reviews=json.loads(saved.read_text(encoding="utf8")) if saved.exists() else {}
    if not weak and not reviews:
        raise ValueError("No verified examples. Review at least two matches or use --weak for diagnostics.")
    rows,vectors,ms=load_data(folder,model)
    mode="weak" if weak else "verified"
    destination=folder/"experiments"/model/mode
    destination.mkdir(exist_ok=True,parents=True)
    report=dict(encoder=model,mode=mode,windows=len(rows),
                note="Development only. Includes two-way match holdout for the pilot. Timings include cached image reads, preprocessing and feature extraction only.",
                median_feature_ms=round(float(np.median(ms)),1),p90_feature_ms=round(float(np.quantile(ms,.9)),1),tasks={})
    detail=[]
    skipped = {}
    for task in TASKS:
        targets=[selected(r,reviews,task,weak) for r in rows]
        mask=[i for i,t in enumerate(targets) if t]
        uids=[rows[i]["delivery_id"] for i in mask]
        x=vectors[mask]
        y=np.array([targets[i] for i in mask])
        matches=[u.split("-")[0] for u in uids]
        if not weak and (len(set(matches)) < 2 or any(
                len(set(y[np.asarray(matches) != match])) < 2 for match in set(matches))):
            skipped[task] = f"{len(y)} labels. Each training fold needs at least two classes, across at least two matches overall."
            continue
        scores,preds=evaluate(x,y,matches)
        report["tasks"][task]=scores
        detail.extend(dict(delivery_id=u,task=task,label=a,predicted=b) for u,a,b in zip(uids,y,preds))
        # This research-only head uses all matches, strictly after computing out-of-fold scores.
        np.savez(destination/(task+"-research.npz"), **fit(x,y),model=model,mode=mode,training_ids=uids)
        print(task,scores["visual"]["n"],"agreement",round(scores["visual"]["accuracy"],3),
              "constant",round(scores["constant"]["accuracy"],3),"macro F1",round(scores["visual"]["macro_f1"],3))
    if not detail:
        raise ValueError(f"No evaluable fields yet. {skipped}")
    report["skipped"] = skipped
    (destination/"metrics.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    with (destination/"holdout.csv").open("w",newline="",encoding="utf8") as f:
        w=csv.DictWriter(f,fieldnames=list(detail[0]))
        w.writeheader()
        w.writerows(detail)
    print(destination)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data",type=Path,default=DEFAULT)
    ap.add_argument("--model",choices=["s3d","r3d_18"],default="s3d")
    ap.add_argument("--weak",action="store_true",help="Explore text-derived labels without claiming human accuracy")
    a=ap.parse_args()
    run(a.data,a.model,a.weak)
