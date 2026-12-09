"""usage: report.py NAME f1,f2,...  -> relief / checker / draw-in for gen and each CPU frame (uses roundD5_relax.state_report)"""
import sys, os
K = "/home/claude/agentic-avatar-clothing/tools/knit"; sys.path[:0] = [K, K + "/ribstudy"]; os.chdir(K)
import roundD5_relax as X, roundD as R, knitloop as kl
d = os.path.join(X.D5, sys.argv[1]); meta = kl.load_meta(d + "/meta.pkl")
for lab in ["gen"] + sys.argv[2].split(","):
    cs = R.read_bcc(d + "/yarn.bcc", True)[0] if lab == "gen" else R.read_state(d + "/last_%s.bcc" % lab)
    o = X.state_report(d, cs, meta, lab)
    print("%-5s chk %s cast %s fin %s | relief col %.2f outer %.2f | draw-in %.3f | pitch rib %.2f" % (lab, o["checker"], o["caston"][-14:], (o["finish"] or "-")[-14:], o["relief_col"], o["relief_outer"], o["drawin_rib"] or 0, o["pitch_rib"] or 0))
