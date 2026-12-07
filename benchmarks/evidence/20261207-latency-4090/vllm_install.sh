W=/data/psyche/riley-latency-20261207
cd $W
until [ -e chain1.status ]; do sleep 15; done
python3 -m venv vllm-venv
vllm-venv/bin/pip install -q --upgrade pip > vllm-install.log 2>&1
vllm-venv/bin/pip install vllm==0.27.1 >> vllm-install.log 2>&1
echo $? > vllm-install.status
vllm-venv/bin/python -c "import vllm, torch; print(vllm.__version__, torch.__version__, torch.cuda.is_available())" >> vllm-install.status 2>&1
