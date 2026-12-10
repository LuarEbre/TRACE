FROM nvcr.io/nvidia/tritonserver:26.11-pyt-python-py3

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app

RUN pip install --break-system-packages torch torch_geometric \
    && rm -rf /root/.cache/pip /tmp/* /var/tmp/*

WORKDIR /app
