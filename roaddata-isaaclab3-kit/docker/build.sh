# Build Isaac Lab's official base image (docker/Dockerfile.base at tag v3.0.0, on nvcr.io/nvidia/isaac-sim:6.2.0), the same build
# `./docker/container.py build base` runs, with the arguments from docker/.env.base. Needs Docker with BuildKit and about 60 GB of disk.
# BUILDKIT_SYNTAX only picks a Dockerfile frontend that understands `COPY --parents` (our Docker 20.10 builder needed it).
set -e
git clone -q --depth 1 --branch v3.0.0 https://github.com/isaac-sim/IsaacLab.git
cd IsaacLab && test "$(git rev-parse HEAD)" = e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4
DOCKER_BUILDKIT=1 docker build -f docker/Dockerfile.base --build-arg BUILDKIT_SYNTAX=docker/dockerfile:1-labs \
  --build-arg ISAACSIM_BASE_IMAGE_ARG=nvcr.io/nvidia/isaac-sim --build-arg ISAACSIM_VERSION_ARG=6.2.0 \
  --build-arg ISAACSIM_ROOT_PATH_ARG=/isaac-sim --build-arg ISAACLAB_PATH_ARG=/workspace/isaaclab --build-arg DOCKER_USER_HOME_ARG=/root \
  -t isaac-lab-base:3.0.0 .
