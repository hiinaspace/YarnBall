# YarnBall CPU port (feasibility spike, 2026-12-02)

GPL-3.0, derived from YarnBall (github.com/jerry060599/YarnBall). Upstream solver only, none of the sayu fixes.
Needs YarnBall's KittenEngine headers and glm 1.0.1 alongside.

Build (native, OpenMP):
  K=YarnBall/KittenEngine
  g++ -O3 -march=native -ffast-math -fopenmp -std=c++17 -I. -Iglm -I$K -I$K/KittenEngine/includes/modules yb_cpu.cpp -o yb_cpu

Build (WASM, single thread, wasi-sysroot 24):
  clang++ --target=wasm32-wasi --sysroot=wasi-sysroot-24.0 -O3 -msimd128 -ffast-math -fno-exceptions -std=c++17 ... -o yb.wasm
  node runwasi.mjs yb.wasm <args>

Run: yb_cpu file.bcc frames [scale segLen curveRadius pinTopFrac outPrefix sphereR]
Env: YB_H YB_ITR YB_DET YB_DRAG YB_KS YB_KB YB_KC YB_DAMP YB_DS YB_CROP YB_TOPROWS
Output: <prefix>_curves.bin, <prefix>_fNNNN.bin every 10 frames; render.py prefix out.png 0,30,150

Reference drape (ow.png): openwork_trellis_pattern.bcc 150 0.01 2e-3 6e-4 0.01 with
YB_H=2e-4 YB_ITR=4 YB_DET=2 YB_DRAG=0.2 YB_KS=2e-2 YB_KB=5e-8 YB_KC=1e-4 YB_DAMP=1e-6 YB_DS=1.1
-> 13,484 verts, 703 ms/frame on 4 cores, shape settled by frame 30.

## Knit swatches from the coat repo (added 2026-12-02)
yb_cpu.cpp now wraps closed BCC rings as true rods (like S's YarnBall fix c81ed05; YB_LEGACY_CLOSED=1 gives the old glue),
reads per-vertex radius scale (YB_RADSCALE), fixVertex spheres (YB_PINS, float32 x y z r), skips resampling when segLen <= 0,
and writes PL BCC checkpoints (YB_OUTBCC=pattern with %d, YB_BCCEVERY=N).
  python3 run_cfg.py ~/code/knit-data/roundD5/f_cuff11 30 10      # reads that dir's config.json, writes last_<f>.bcc
  python3 report.py f_cuff11 10,30                                 # checker, thread oracles, relief, draw-in via roundD5_relax.state_report
Needs ~/code/knit-data/roundD/templates.json; {"a": {}} (TDEF defaults) reproduces the D5 generated numbers exactly.

## Faster contact search (2026-12-02, later)
Default broadphase (YB_BP=3) keeps a per-segment candidate list built from a hashed grid with AABBs inflated by a skin
(YB_SKIN, default 0.5 x detection radius) and rebuilds it only once any vertex has moved, or any padding grown, by half the skin.
Between rebuilds each step only filters the list, so it finds exactly the contacts a full search would (same contacts/segment, same D5 metrics).
YB_BP=2 is the hashed grid every step, YB_BP=1 (or YB_BP1) the original sort-based search. YB_PROF=1 prints broadphase counters.
  f_cuff11 (4k verts): 563 -> about 310-370 ms/frame; f_live48p (25.5k verts): 3.1 -> 2.4 s/frame. The solver iterations are now ~70% of the time.
  run_cfg.py picks the binary with YB_EXE (default yb_cpu3; use the name you built).
YB_RESTLEN: float32 per vertex, scales the rest length of the segment starting there (applied after configure, so mass and frames keep the
generated length). mkrl.py SRC DST RIB [--first K] [--pre] writes one for the rib rows of a swatch (the "smaller rib needle" experiment);
joinrep.py NAME frames prints the first-rib-row bar (d4metrics.first_vs_fourth) and join pitch/stick-out (d3metrics.join_metrics).

## Rib transition round (2026-12-03)
Shorter rib loops (mkrl.py 0.95/0.90, all rib rows, first 2 rows, or with the last stockinette row) all made the purl-face join bar stand out MORE
than baseline. A slip-stitch first rib row (TechKnitting: on the first rib row slip the stitches whose rib type matches the row below) took it down.
  slipjoin.py     goes in the coat repo's tools/knit (needs roundD5/roundD4/roundD_edges/knitloop and docs/knit/scripts/bccio). Not pushed.
                  python3 slipjoin.py gen s_live48p live48p [--opt '{"fside":-1}']   # fside +1 floats outside (sinker side), -1 inside
                  python3 run_cfg.py ~/code/knit-data/roundD5/s_live48p 60 20        # sims yarn_sim.bcc (floats thinned to 3 verts/stitch)
                  python3 slipjoin.py expand s_live48p 20,40,60                      # back to the full layout so report/joinrep2/joinpic work
  joinrep2.py     NAME 60: joinrep numbers plus purl-outer (first-rib-row purl stitches' outermost yarn minus the 4th rib row's, mm; works on slip
                  variants), pitch over unslipped columns, relief, draw-in, checker.
  joinpic.py      NAME 60 out.png [--view trans|whole|side] [--hl]: Pillow sphere-splat render (no Blender), camera on the outside, centred on the join.
  queue.sh        runs run_cfg.py 60 frames for each name in turn.
  pics/           frame-60 join pictures; join_sheet_60.png puts baseline, shorter rib 0.95, slip outside and slip inside side by side.

## In this fork (2026-12-09)
These files sit in duet_cpu/ on branch duet/cpu-port. KittenEngine is the fork's own copy one level up:
  cd duet_cpu && git clone --depth 1 -b 1.0.1 https://github.com/g-truc/glm glm
  K=../KittenEngine; g++ -O3 -march=native -ffast-math -fopenmp -std=c++17 -I. -Iglm -I$K -I$K/KittenEngine/includes/modules yb_cpu.cpp -o yb_cpu3
The Python drivers expect the coat repo's tools/knit (they name it as /home/claude/agentic-avatar-clothing/tools/knit; a symlink to your checkout works).
Round E (cable swatch, coat branch knit/cables) ran on this build: 1.9-2.2 s/frame for the 48-stitch, 40-round swatch on 4 cores.

Round E3 (relax before hanging): `YB_RELAX=N` runs the first N frames with gravity off and drag `YB_RELAX_DRAG` (default 30 /s), then
restores the config's gravity and drag. Off unless set. Rest lengths stay those of the generated yarn (times YB_RESTLEN).

Round E8 (rest-length ramp): `YB_RESTLEN_RAMP=F` moves every segment's rest length linearly, frame by frame, from the scale in
`YB_RESTLEN_FROM` (float32 per vertex, default 1) to the scale in `YB_RESTLEN` over the first F frames of one run, so the yarn
tightens without restarts (a restart makes the current shape the rest shape and resets the bends). Mass, stretch stiffness and
bend stiffness keep the generated lengths, as with a fixed `YB_RESTLEN`. Off unless set.

Round E9 (rest-bend ramp, experimental): `YB_BEND_RAMP=F` moves every segment's rest bend (its rest rotor) toward straight and
untwisted (the identity rotor) by normalized lerp over F frames, starting after frame `YB_BEND_START` (default 0), and going a
fraction `YB_BEND_TO` of the way (default 1, fully straight). `YB_BEND_MASK` (float32 per vertex, default 1) scales the weight per
segment, e.g. 1 on cable columns and 0 elsewhere. Bend stiffness keeps its generated scale. Off unless set. With D5 constants this
broke the fabric: plain fabric fully straightened came apart from frame ~100, and a 2/2 rope with only its cable columns
straightened came apart from frame ~100 as well (loops slid through one another). Partial straightening, or straightening only
after the loops have tightened, are untried.
