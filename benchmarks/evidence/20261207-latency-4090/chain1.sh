W=/data/psyche/riley-latency-20261207
cd $W
until [ -e evidence/ab2-short.finished ]; do sleep 10; done
mkdir -p src-cand3 && tar xzf cand3.tgz -C src-cand3 2>/dev/null
./build.sh $W/src-cand3 cand3 || { echo build-failed > chain1.status; exit 1; }
bash ab4.sh
bash ab3.sh
echo done > chain1.status
