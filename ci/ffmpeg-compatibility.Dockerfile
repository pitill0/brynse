ARG BASE_IMAGE
FROM ${BASE_IMAGE}
ARG CONSTRAINTS
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends ffmpeg python3 python3-venv ca-certificates && rm -rf /var/lib/apt/lists/*
WORKDIR /candidate
COPY . /candidate/
RUN python3 -m venv /opt/brynse-matrix && /opt/brynse-matrix/bin/python -m pip install --no-cache-dir -c "ci/constraints-${CONSTRAINTS}.txt" numpy pytest && /opt/brynse-matrix/bin/python -m pip check && mkdir -p /home/tester && chown -R 10001:10001 /candidate /home/tester
ENV PATH=/opt/brynse-matrix/bin:$PATH PYTHONPATH=/candidate/src HOME=/home/tester PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
USER 10001:10001
CMD ["sh", "ci/ffmpeg-compatibility.sh"]
