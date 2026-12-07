source /data/psyche/riley-latency-20261207/env.sh
cd $W
python3 gs_dist.py evidence/gs-cpu.json $W/bin/riley-cand3 $M05 18430 "$SHORT_ARGS" > evidence/gs.log 2>&1
python3 gs_dist.py evidence/gs-gpu.json $W/bin/riley-cand4 $M05 18430 "$SHORT_ARGS" RILEY_GPU_SAMPLING=1 >> evidence/gs.log 2>&1
python3 gs_dist.py evidence/gs-cpu2.json $W/bin/riley-cand3 $M05 18430 "$SHORT_ARGS" >> evidence/gs.log 2>&1
python3 gs_compare.py evidence/gs-cpu.json evidence/gs-gpu.json > evidence/gs.summary 2>&1
echo "--- cpu vs cpu2 (seed-identical, should be TVD 0)" >> evidence/gs.summary
python3 gs_compare.py evidence/gs-cpu.json evidence/gs-cpu2.json >> evidence/gs.summary 2>&1
touch evidence/gs.finished
