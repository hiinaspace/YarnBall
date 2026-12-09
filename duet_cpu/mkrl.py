"""usage: mkrl.py SRC DST RIB [--first K] [--pre]   copy swatch SRC to DST (under roundD5/) with a rest-length scale file:
RIB on rib rows (all of them, or the first K rib rows next to the stockinette); --pre also scales the last stockinette row
(TechKnitting: work one more body row with the rib needle). Edge threads and other rows stay 1."""
import sys, os, json, shutil, argparse, numpy as np
K = "/home/claude/agentic-avatar-clothing/tools/knit"; sys.path[:0] = [K, K + "/ribstudy"]; os.chdir(K)
import roundD5_relax as X, roundD as R, knitloop as kl
ap = argparse.ArgumentParser(); ap.add_argument("src"); ap.add_argument("dst"); ap.add_argument("rib", type=float); ap.add_argument("--first", type=int, default=0); ap.add_argument("--pre", action="store_true"); a = ap.parse_args()
s, d = os.path.join(X.D5, a.src), os.path.join(X.D5, a.dst); os.makedirs(d, exist_ok=True)
for f in ("config.json", "meta.pkl", "radscale.f32", "pins.json", "gen.json", "gauge.json"):
    if os.path.exists(s + "/" + f): shutil.copy(s + "/" + f, d + "/" + f)
if not os.path.exists(d + "/yarn.bcc"): os.symlink(s + "/yarn.bcc", d + "/yarn.bcc")
meta = kl.load_meta(d + "/meta.pkl"); cs = R.read_bcc(s + "/yarn.bcc", True)[0]; C = meta["courses"]
real = [k for k, c in enumerate(C) if not c.get("strand")]; rib = [k for k in real if C[k].get("rib")]
pick = rib[:a.first] if a.first else rib
if a.pre: pick = [real[real.index(rib[0]) - 1]] + pick
out = [np.full(len(c), a.rib if k in pick else 1.0, np.float32) for k, c in enumerate(cs)]
sc = np.concatenate(out); sc.tofile(d + "/restlen.f32")
print("%s: %d courses, rib courses %s, scaled %s at %.3f, %d of %d verts" % (a.dst, len(C), rib[:3] + ["..."] if len(rib) > 3 else rib, pick if len(pick) < 6 else pick[:3] + ["..", pick[-1]], a.rib, int((sc != 1).sum()), len(sc)))
