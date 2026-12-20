FROM ubuntu:24.04

ARG DEBIAN_FRONTEND=noninteractive

# Ubuntu packages are allowed to receive normal distro security updates;
# the application wheels and Blender binary below are version-pinned.
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.12 python3.12-venv ca-certificates ffmpeg gcc libc6-dev \
    fonts-dejavu-core libfontconfig1 libfreetype6 libgomp1 \
    libegl1 libegl-mesa0 libgl1 libgl1-mesa-dri libglx-mesa0 \
    libx11-6 libxext6 libxi6 libxrender1 libxfixes3 libxrandr2 libxcursor1 \
    libxxf86vm1 libxkbcommon0 libsm6 libice6 libglib2.0-0t64 \
    libwayland-client0 libwayland-cursor0 libwayland-egl1 libdecor-0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN python3.12 -m venv /opt/tinyswarm-venv
ENV PATH="/opt/tinyswarm-venv/bin:/opt/blender:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    LIBGL_ALWAYS_SOFTWARE=1 \
    EGL_PLATFORM=surfaceless

WORKDIR /workspace
COPY requirements.txt /tmp/requirements.txt
COPY environment/constraints.txt /tmp/constraints.txt
RUN python -m pip install --no-cache-dir --only-binary=:all: \
    -r /tmp/requirements.txt -c /tmp/constraints.txt

COPY environment/install_blender.py /tmp/install_blender.py
RUN python /tmp/install_blender.py --destination /opt/blender \
    && ln -s /opt/blender/blender /usr/local/bin/blender \
    && blender --version

COPY . /workspace
RUN mkdir -p /workspace/outputs

ENTRYPOINT ["python", "run.py"]
CMD ["doctor"]
