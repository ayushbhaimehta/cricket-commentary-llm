"""A local, visual-only shot probe. No commentary, player or outcome goes into the encoder."""
import argparse
import csv
import hashlib
import json
import re
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torchvision.models import video

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT/"data/broadcast/stroke_v1"
MODELS = {"s3d": (video.s3d, video.S3D_Weights.KINETICS400_V1),
          "r3d_18": (video.r3d_18, video.R3D_18_Weights.KINETICS400_V1)}


def encoder(name):
    factory, weights = MODELS[name]
    torch.hub.set_dir(str(ROOT/"models/torch/hub"))
    network = factory(weights=weights, progress=False).eval()
    if name == "s3d":
        network = torch.nn.Sequential(network.features, torch.nn.AdaptiveAvgPool3d(1), torch.nn.Flatten())
    else:
        network.fc = torch.nn.Identity()
    return network.eval(), weights.transforms()


def inputs(folder, uid, shot):
    if not re.fullmatch(r"[0-9]+(?:-[0-9]+){3}", uid):
        raise ValueError("invalid delivery ID")
    d = folder/"frames"/uid
    meta = (d/"window.json").read_bytes()
    spec = json.loads(meta)
    if spec["delivery_id"] != uid or spec["shot"] != shot or len(spec["pts"]) != 16:
        raise ValueError(f"window has changed for {uid}, re-extract")
    raw = [(d/f"{k:02d}.jpg").read_bytes() for k in range(16)]
    signature = hashlib.sha256(meta+b"".join(raw)).hexdigest()
    return raw, signature


def decode(raw):
    frames = []
    for buf in raw:
        frame = cv2.imdecode(np.frombuffer(buf,dtype=np.uint8),cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("invalid JPEG")
        frames.append(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
    return torch.from_numpy(np.stack(frames)).permute(0,3,1,2)


@torch.inference_mode()
def embed(folder, name, wait, threads):
    cv2.setNumThreads(1)
    torch.set_num_threads(threads)
    network, preprocess = encoder(name)
    target = folder/"features"/name
    target.mkdir(parents=True,exist_ok=True)
    with (folder/"deliveries.csv").open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    measured=[]
    for i,r in enumerate(rows,1):
        uid=r["delivery_id"]
        if not re.fullmatch(r"[0-9]+(?:-[0-9]+){3}",uid):
            raise ValueError(uid)
        deadline=time.monotonic()+wait
        while not (folder/"frames"/uid/"window.json").exists() and time.monotonic()<deadline:
            time.sleep(.4)
        start=time.monotonic()
        raw,sig=inputs(folder,uid,float(r["verified_time_s"] or r["shot_seconds"]))
        path=target/(uid+".npz")
        if path.is_file():
            with np.load(path,allow_pickle=False) as z:
                if str(z["signature"])==sig and str(z["name"])==name:
                    continue
        tensor=preprocess(decode(raw)).unsqueeze(0)
        vec=network(tensor).squeeze(0).numpy()
        ms=1000*(time.monotonic()-start)
        if vec.ndim!=1 or not np.isfinite(vec).all():
            raise RuntimeError(f"invalid feature vector for {uid}")
        measured.append(ms)
        tmp=target/(uid+".tmp.npz")
        np.savez(tmp,x=vec,signature=sig,ms=ms,name=name)
        tmp.replace(path)
        if i==1 or i%50==0:
            print(name,i,uid,"median ms",round(np.median(measured),1),flush=True)
    print(name,"completed",len(rows),"new",len(measured),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model",choices=MODELS,default="s3d")
    ap.add_argument("--data",type=Path,default=DEFAULT)
    ap.add_argument("--wait",type=int,default=0,help="Seconds to wait per missing window during extraction")
    ap.add_argument("--threads",type=int,default=4)
    args=ap.parse_args()
    embed(args.data,args.model,args.wait,args.threads)
