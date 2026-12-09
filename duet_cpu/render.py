import sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

prefix, out = sys.argv[1], sys.argv[2]
frames = [int(x) for x in sys.argv[3].split(",")]
cs = np.fromfile(prefix + "_curves.bin", dtype=np.int32)[1:]
fig, axes = plt.subplots(2, len(frames), figsize=(4 * len(frames), 8))
for k, fr in enumerate(frames):
    P = np.fromfile(f"{prefix}_f{fr:04d}.bin", dtype=np.float32).reshape(-1, 3)
    for row, (a, b, lab) in enumerate([(0, 1, "front (x,y)"), (2, 1, "side (z,y)")]):
        ax = axes[row, k]
        segs = []
        for i in range(len(cs) - 1):
            c = P[cs[i]:cs[i + 1]]
            segs.append(c[:, [a, b]])
        ax.add_collection(LineCollection(segs, linewidths=0.3, colors="k"))
        ax.autoscale(); ax.set_aspect("equal")
        ax.set_title(f"frame {fr} {lab}", fontsize=9)
plt.tight_layout(); plt.savefig(out, dpi=110)
