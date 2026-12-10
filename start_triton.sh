#!/bin/bash

docker run --rm --gpus all \
  -p 8000:8000 -p 8001:8001 -p 8002:8002 \
  -v "$(pwd)/model-repository:/models" \
  -v "$(pwd):/app" \
  triton:26.11-slim \
  tritonserver --model-repository=/models
