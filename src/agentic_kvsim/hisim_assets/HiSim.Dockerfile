# syntax=docker/dockerfile:1
#
# Official SGLang v1.0.0 CPU/HiSim image plus the simulator Python package.
# The base image already contains SGLang, the simulator source tree, and the
# example model/tokenizer/test assets.
FROM lmsysorg/sglang:v1.0.0-xeon@sha256:6ff47a1a68073ab1c999099519e80d63ad776fe1b0ed4a08745152501ed33722

RUN uv pip install --python /opt/.venv/bin/python \
    -e "/sgl-workspace/sglang/tools/sglang-simulator[aisimulate]"
