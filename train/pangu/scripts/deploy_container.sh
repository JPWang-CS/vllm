#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "usage: $0 --project-root DIR --task-root DIR --image IMAGE --container-name NAME" >&2
  exit 2
}
PROJECT_ROOT= TASK_ROOT= IMAGE= CONTAINER_NAME=
while (($#)); do
  case "$1" in
    --project-root) PROJECT_ROOT=${2:?}; shift 2;;
    --task-root) TASK_ROOT=${2:?}; shift 2;;
    --image) IMAGE=${2:?}; shift 2;;
    --container-name) CONTAINER_NAME=${2:?}; shift 2;;
    *) usage;;
  esac
done
[[ -n "$PROJECT_ROOT" && -n "$TASK_ROOT" && -n "$IMAGE" && -n "$CONTAINER_NAME" ]] || usage
[[ -d "$PROJECT_ROOT" && -d "$TASK_ROOT" ]] || { echo "project/task root must exist" >&2; exit 1; }

# The image owns /opt/pangu/master. Host bindings below are read-only runtime
# dependencies; the task directory is the only writable project mount.
exec docker run --runtime=runc -d --name "$CONTAINER_NAME" --label "aiinfra.task=$TASK_ROOT" --label "aiinfra.project=$PROJECT_ROOT" --ipc=host --network=host --pid=host --privileged \
  --shm-size=16g --ulimit memlock=-1 --ulimit stack=67108864 \
  --device=/dev/davinci0 --device=/dev/davinci1 --device=/dev/davinci2 --device=/dev/davinci3 \
  --device=/dev/davinci4 --device=/dev/davinci5 --device=/dev/davinci6 --device=/dev/davinci7 \
  --device=/dev/davinci_manager --device=/dev/devmm_svm --device=/dev/hisi_hdc \
  -v "$PROJECT_ROOT:/work:ro" \
  -v "$TASK_ROOT:/task:rw" \
  -v /sys:/sys:ro \
  -v /usr/local/sbin/npu-smi:/usr/local/bin/npu-smi:ro \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -w /opt/pangu/master "$IMAGE" tail -f /dev/null

