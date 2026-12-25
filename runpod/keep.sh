#!/bin/bash
# Keeps runpod/run.sh going on the pod (a pod has no systemd): runs it again 30 s after a crash, until it finishes.
# runpod\runpod.ps1 -Train starts this in the background; its process id is in runs/keep.pid.
cd "$(dirname "$0")/.."
mkdir -p runs
echo $$ > runs/keep.pid
while :; do
  bash runpod/run.sh >> run.log 2>&1 && break
  echo "[$(date +%H:%M:%S)] run.sh stopped (exit $?), starting it again in 30 s" >> run.log
  sleep 30
done
rm -f runs/keep.pid
