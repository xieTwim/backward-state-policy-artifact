import argparse
import json
import math
import os

import torch

def read_state(path):
    sd = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    model, it = sd["model"], int(sd["iter"])
    n_layer = max(int(k.split(".")[1]) for k in model if k.startswith("blocks.")) + 1
    out = {"iter": it, "layers": {}}
    for L in range(n_layer):
        g = model[f"blocks.{L}.n2.weight"].float()
        W = model[f"blocks.{L}.mlp.fc1.weight"].float()
        col = torch.linalg.vector_norm(W, dim=0)
        assert col.shape == g.shape, (col.shape, g.shape)
        prod = g * col
        out["layers"][str(L)] = {"gamma_rms": float(g.pow(2).mean().sqrt()),
                                 "col_rms": float(col.pow(2).mean().sqrt()),
                                 "prod_rms": float(prod.pow(2).mean().sqrt()),
                                 "gamma_mean": float(g.mean()), "gamma_min": float(g.min()), "gamma_max": float(g.max())}
    out["gamma_rms_mean16"] = sum(v["gamma_rms"] for v in out["layers"].values()) / n_layer
    out["prod_rms_mean16"] = sum(v["prod_rms"] for v in out["layers"].values()) / n_layer
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--states", nargs="+", required=True, help="<run>:<iter> tokens")
    a = ap.parse_args()
    res = {}
    if os.path.exists(a.out):
        with open(a.out) as f:
            res = json.load(f)
    for tok in a.states:
        run, it = tok.rsplit(":", 1)
        key = f"{run}:{it}"
        if key in res:
            print(f"skip {key} (present)")
            continue
        p = os.path.join(a.runs, run, f"ckpt_{it}.pt")
        if not os.path.exists(p):
            print(f"MISSING {p}")
            continue
        r = read_state(p)
        assert r["iter"] == int(it), (key, r["iter"])
        res[key] = r
        print(f"{key}: gamma_rms mean16 {r['gamma_rms_mean16']:.4f}  prod_rms mean16 {r['prod_rms_mean16']:.4f}")
        with open(a.out + ".tmp", "w") as f:
            json.dump(res, f, indent=1, sort_keys=True)
        os.replace(a.out + ".tmp", a.out)
    print(f"wrote {a.out}: {len(res)} states")

if __name__ == "__main__":
    main()
