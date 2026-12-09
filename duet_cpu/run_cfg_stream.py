"""Run a YarnBall config.json (knit swatch) through the CPU port.  usage: run_cfg.py DIR FRAMES [EVERY]  -> DIR/last_<f>.bcc, DIR/log_<FRAMES>.txt"""
import json, os, sys, subprocess, numpy as np, time
d, frames = sys.argv[1], int(sys.argv[2]); every = sys.argv[3] if len(sys.argv) > 3 else "0"
c = json.load(open(d + "/config.json")); S = c["simulation"]
np.asarray(c.get("fixVertex", []), "<f4").reshape(-1, 4).tofile(d + "/pins.f32")
env = dict(os.environ, YB_H=str(S["maxTimeStep"]), YB_ITR=str(S["numIterations"]), YB_DET=str(S["detectionPeriod"]), YB_DS=str(S["detectionScaler"]),
           YB_DRAG=str(S["drag"]), YB_KS=str(S["kStretch"]), YB_KB=str(S["kBend"]), YB_KC=str(S["kCollision"]), YB_DAMP=str(S["damping"]),
           YB_DENS=str(S["density"]), YB_MU=str(S["frictionCoeff"]), YB_KF=str(S["kFriction"]), YB_PINS=d + "/pins.f32", YB_OUTBCC=d + "/last_%d.bcc")
if every != "0": env["YB_BCCEVERY"] = every
if c.get("radiusScale"): env["YB_RADSCALE"] = c["radiusScale"]
if os.path.exists(d + "/restlen.f32"): env["YB_RESTLEN"] = d + "/restlen.f32"
assert S["gravity"] == [0, -9.8, 0] and "collider" not in c, "only hung swatches"
exe = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.environ.get("YB_EXE", "yb_cpu3"))
t = time.time()
lf = open(d + "/log_%d.txt" % frames, "w"); r = subprocess.run([exe, c["curveFile"], str(frames), "1", "0", str(c["curveRadius"]), "-1"], env=env, stdout=lf, stderr=subprocess.STDOUT, text=True); lf.close(); r.stdout = open(d + "/log_%d.txt" % frames).read(); r.stderr = ""

print(r.stdout.splitlines()[-1]); print("rc", r.returncode, "wall %.0fs" % (time.time() - t))
