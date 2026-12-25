#!/bin/bash
# Everything the RunPod pod does, start to finish. Started by runpod/keep.sh (see runpod\runpod.ps1 -Train), which runs it again
# after a crash; it resumes from the last checkpoint and is safe to run again at any time.
#   1 Python packages   2 tokenizer   3 world model with coarse tokens (base)   4 the same model grown to fine tokens
#   (sharp) for the last HOURS_B hours   5 evaluation, verified backup, and with AUTOKILL=1 the pod deletes itself
# With tokens in /workspace/secrets.env it also logs to Weights & Biases and backs up to a private Hugging Face repo.
# Everything lives on /workspace, the pod's volume, so a restart of the pod loses nothing.
set -uo pipefail
cd "$(dirname "$0")/.."
[ -f runpod/settings.env ] && . runpod/settings.env
[ -f /workspace/secrets.env ] && . /workspace/secrets.env
START=${START:-$(date +%s)}          # when billing started (pod creation time)
BUDGET_H=${BUDGET_H:-24}             # total rented hours to use
WRAP_H=${WRAP_H:-0.6}                # kept for the final evaluation and backup
VAE_H=${VAE_H:-1.0}
VAE_BATCH=${VAE_BATCH:-128}
VAE_LR=${VAE_LR:-5e-4}
BATCH=${BATCH:-64}                   # clips per step, coarse (halved automatically if it does not fit)
BATCH_B=${BATCH_B:-16}               # fine: 4x more tokens per clip
HOURS_B=${HOURS_B:-19}               # hours kept for the fine model (0 = coarse only)
LR=${LR:-1.5e-4}                     # coarse
LR_B=${LR_B:-1e-4}                   # fine (starts from trained weights)
FOCUS=${FOCUS:-8}
SELF_P=${SELF_P:-0.3}                # share of steps trained on the model's own frames, so errors do not pile up,
SELF_AFTER_A=${SELF_AFTER_A:-7}      # from this many hours into the coarse phase
SELF_AFTER=${SELF_AFTER:-5}          # and into the fine phase
WORKERS=${WORKERS:-$(( $(nproc) > 4 ? $(nproc) - 2 : 2 ))}
FROM_HUB=${FROM_HUB:-0}              # 1: continue the run saved in the Hugging Face backup instead of starting fresh
AUTOKILL=${AUTOKILL:-0}              # 1: delete this pod after a verified final backup (the only thing that stops billing)
RUNPOD_API=${RUNPOD_API:-https://api.runpod.io/v2}
PY=${PY:-python3}
export HOME="${HOME:-/root}" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
say() { echo "[$(date +%H:%M:%S)] $*"; }
left() { awk -v s="$START" -v b="$BUDGET_H" -v w="$WRAP_H" -v n="$(date +%s)" 'BEGIN { printf "%.3f", b - w - (n - s) / 3600 }'; }
more() { awk -v h="$(left)" -v m="$1" 'BEGIN { exit !(h > m) }'; }

mkdir -p runs
# backup [--full] for one run; backed_up: this run's newest checkpoint is verified on Hugging Face
backup() { local r=$1; shift; cp -f run.log runs/run.log 2>/dev/null; [ -n "${HF_TOKEN:-}" ] && flock -w 7200 runs/backup.lock timeout -k 60 5400 "$PY" -m wm.backup --runs runs --run "$r" "$@" >> runs/backup.log 2>&1; }
backed_up() { [ ! -f "runs/$1/latest.pt" ] || [ "runs/$1/FULL_OK" -nt "runs/$1/latest.pt" ]; }
# delete this pod: with the pod's own key (runpodctl), and with the account key if -AutoKill stored one
kill_self() {
  [ "$AUTOKILL" = 1 ] || { say "the pod keeps running (no -AutoKill): delete it with  .\\runpod\\runpod.ps1 -Destroy"; return; }
  local id="${RUNPOD_POD_ID:-}"
  [ -n "$id" ] || { say "no pod id here: delete the pod yourself with  .\\runpod\\runpod.ps1 -Destroy"; return; }
  while :; do                                  # never give up: every hour costs money
    say "deleting this pod ($id)"
    command -v runpodctl >/dev/null 2>&1 && runpodctl pod delete "$id" >> runs/backup.log 2>&1
    [ -n "${RUNPOD_TOKEN:-}" ] && curl -s -m 60 -o /dev/null -w "%{http_code}\n" -X DELETE -H "Authorization: Bearer $RUNPOD_TOKEN" "$RUNPOD_API/pods/$id"
    sleep 120
  done
}
# the final backup must be verified on Hugging Face; past the hard limit a verified backup up to 7 h old is enough
finish() {
  touch runs/DONE
  say "ALL DONE"
  if [ ! -f runs/base/latest.pt ] && [ ! -f runs/sharp/latest.pt ]; then say "there is no checkpoint to save"; kill_self; return; fi
  [ -n "${HF_TOKEN:-}" ] || { say "no Hugging Face token: nothing backed up off the pod; download it with  .\\runpod\\runpod.ps1 -Pull"; kill_self; return; }
  while :; do
    for r in base sharp; do
      if ! backed_up $r; then backup $r --full || say "backup of $r failed: $(tail -n 1 runs/backup.log 2>/dev/null | cut -c1-200)"; fi
    done
    if backed_up base && backed_up sharp; then say "final backup verified"; kill_self; return; fi
    if ! more "-$(awk -v w="$WRAP_H" 'BEGIN { print w + 1.2 }')"; then      # past the hard limit: a backup under 7 h old is enough
      local safe=1
      for r in base sharp; do
        if [ -f runs/$r/latest.pt ] && ! backed_up $r && [ -z "$(find runs/$r/FULL_OK -mmin -420 2>/dev/null)" ]; then safe=0; fi
      done
      if [ $safe = 1 ]; then say "hard limit reached with earlier verified backups"; kill_self; return; fi
    fi
    say "trying the backup again in 5 min"
    sleep 300
  done
}
# over the hard limit, whatever happened: save what there is and stop the billing
if ! more "$(awk -v w="$WRAP_H" 'BEGIN { print -w - 1.5 }')"; then finish; exit 0; fi
if [ "$AUTOKILL" = 1 ] && [ -n "${RUNPOD_TOKEN:-}" ]; then
  say "self-delete check: $(curl -s -m 30 -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $RUNPOD_TOKEN" "$RUNPOD_API/pods/${RUNPOD_POD_ID:-none}") (200 = ready)"
fi
gpu_ok() { "$PY" - <<'EOF'
import sys, torch
print("torch", torch.__version__, "| CUDA", torch.version.cuda, "| GPU", torch.cuda.is_available() and torch.cuda.get_device_name(0))
assert torch.cuda.is_available(), "no GPU visible"
assert tuple(int(x) for x in torch.__version__.split(".")[:2]) >= (2, 3), "PyTorch 2.3 or newer needed"
x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
assert torch.isfinite((x @ x).float().sum()).item()
q = torch.randn(8, 12, 144, 64, device="cuda", dtype=torch.bfloat16)
torch.nn.functional.scaled_dot_product_attention(q, q, q)
EOF
}
if [ ! -f runs/packages.txt ]; then              # the RunPod PyTorch image has torch and CUDA; add the rest once
  say "installing Python packages"
  "$PY" -m pip install -q "numpy>=1.26,<3" "pillow>=10" "wandb>=0.17" "huggingface_hub>=0.30" || exit 1
fi
gpu_ok || { say "GPU check failed, trying again"; exit 1; }
"$PY" -m pip freeze > runs/packages.txt 2>/dev/null

if [ -f runs/DONE ]; then finish; exit 0; fi
# continue a run saved on Hugging Face: tokenizer, coarse and fine checkpoints (the coarse phase then counts as done)
if [ "$FROM_HUB" = 1 ] && [ ! -f runs/FROM_HUB_OK ]; then
  [ -n "${HF_TOKEN:-}" ] || { say "FROM_HUB needs a Hugging Face token"; touch runs/FAILED; exit 0; }
  for r in base sharp; do say "restoring $r from the Hugging Face backup"; "$PY" -m wm.backup --restore --runs runs --run "$r" || exit 1; done
  [ -f runs/vae/vae.pt ] && touch runs/vae/ok
  [ -f runs/sharp/latest.pt ] && mkdir -p runs/base && touch runs/base/PHASE_DONE
  touch runs/FROM_HUB_OK
fi
( while :; do { echo "== $(date -u +%FT%TZ) load $(cut -d" " -f1 /proc/loadavg) $(free -m | awk '/Mem/ {print "ram_mb " $3}')"; nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw --format=csv 2>/dev/null; } >> runs/system.log; sleep 60; done ) &
if [ -n "${HF_TOKEN:-}" ]; then        # weights and logs every 2 h, the full training state after 2 h and then every 6 h
  ( n=0; while [ ! -f runs/DONE ]; do sleep 7200; [ -f runs/DONE ] && break; n=$((n + 1)); r=base; [ -f runs/sharp/latest.pt ] && r=sharp
    if [ $((n % 3)) -eq 1 ]; then backup $r --full; else backup $r; fi; done ) &
fi
if [ ! -f runs/vae/vae.pt ]; then
  say "training the tokenizer for $VAE_H h"
  "$PY" -m wm.train vae --out runs/vae --config "${VAE_CONFIG:-base}" --hours "$VAE_H" --steps 1000000 --batch "$VAE_BATCH" --lr "$VAE_LR" --workers "$WORKERS" || exit 1
fi
# Lumi must come out right before the world model learns from this tokenizer: give it up to two more half hours
hero() { grep -o '"hero_acc": [0-9.]*' runs/vae/log.jsonl 2>/dev/null | tail -n 1 | grep -o '[0-9.]*$'; }
for k in 1 2; do
  [ -f runs/vae/ok ] || [ ! -f runs/vae/log.jsonl ] && break
  if awk -v h="$(hero)" 'BEGIN { exit !(h >= 0.975) }'; then break; fi
  say "tokenizer accuracy on Lumi is $(hero), training it 0.5 h more"
  "$PY" -m wm.train vae --out runs/vae --config "${VAE_CONFIG:-base}" --hours 0.5 --steps 1000000 --batch "$VAE_BATCH" --lr "$VAE_LR" --workers "$WORKERS" || break
done
touch runs/vae/ok
say "tokenizer ready: accuracy on Lumi $(hero)"

# largest batch that fits and eager or compiled, whichever is faster: runs/batch_<config>, runs/mode_<config>
pick_mode() {
  local cfg=$1 batch=$2
  [ -f "runs/mode_$cfg" ] && [ -f "runs/batch_$cfg" ] && return
  while :; do
    say "timing eager training ($cfg, batch $batch)"
    timeout 900 "$PY" -m wm.train probe --vae runs/vae/vae.pt --config "$cfg" --batches "$batch" --workers "$WORKERS" > "runs/probe_${cfg}_eager.log" 2>&1
    if grep -q '"oom": true' "runs/probe_${cfg}_eager.log" && [ "$batch" -gt 2 ]; then batch=$((batch / 2)); say "out of memory, halving the batch"; else break; fi
  done
  say "timing compiled training ($cfg, batch $batch)"
  timeout 900 "$PY" -m wm.train probe --vae runs/vae/vae.pt --config "$cfg" --batches "$batch" --workers "$WORKERS" --compile > "runs/probe_${cfg}_compile.log" 2>&1
  "$PY" - "$cfg" > runs/mode.new <<'EOF'
import re, sys
def sec(p):
    m = re.findall(r'"s_per_step": ([\d.]+)', open(p).read())
    return float(m[-1]) if m else 1e9
c = sys.argv[1]
print("--compile" if sec(f"runs/probe_{c}_compile.log") < 0.97 * sec(f"runs/probe_{c}_eager.log") else "")
EOF
  echo "$batch" > "runs/batch_$cfg"
  mv runs/mode.new "runs/mode_$cfg"
  grep -h -E "s_per_step|oom" "runs/probe_${cfg}_eager.log" "runs/probe_${cfg}_compile.log"
  say "$cfg: batch $batch, mode: $(cat "runs/mode_$cfg") (empty = eager)"
}

# train_run <config and run name> <learning rate> <cool-down hours> <hours that must remain afterwards> [options]
train_run() {
  local cfg=$1 lr=$2 cool=$3 keep=$4 fails=0 h before batch; shift 4
  batch=$(cat "runs/batch_$cfg")
  while more "$(awk -v k="$keep" 'BEGIN { print k + 0.05 }')"; do
    h=$(awk -v l="$(left)" -v k="$keep" 'BEGIN { printf "%.3f", l - k }')
    say "world model $cfg: $h h to go"
    before=$(stat -c %Y "runs/$cfg/latest.pt" 2>/dev/null || echo 0)
    if "$PY" -m wm.train dyn --out "runs/$cfg" --vae runs/vae/vae.pt --config "$cfg" --hours "$h" --batch "$batch" --lr "$lr" --lr-decay-hours "$cool" \
        --focus "$FOCUS" --workers "$WORKERS" --eval-every-min "${EVAL_MIN:-60}" "$@" $(cat "runs/mode_$cfg" 2>/dev/null); then break; fi
    # several failures in a row without a new checkpoint: try without compiling, then smaller, then give up
    if [ "$(stat -c %Y "runs/$cfg/latest.pt" 2>/dev/null || echo 0)" = "$before" ]; then fails=$((fails + 1)); else fails=0; fi
    [ $fails -ge 2 ] && echo "" > "runs/mode_$cfg"
    if [ $fails -ge 3 ] && [ "$batch" -gt 4 ]; then batch=$((batch / 2)); say "trying batch $batch"; fi
    if [ $fails -ge 5 ]; then return 1; fi
    say "training stopped early, resuming in 20 s"; sleep 20
  done
  return 0
}
evaluate() { say "evaluating $1"; timeout 1500 "$PY" -m wm.evaluate --model "runs/$1/ema_fp16.pt" --vae runs/vae/vae.pt --out "runs/$1/eval" || say "evaluation failed (the weights are fine)"; }
give_up() { say "$1 keeps failing: waiting 4 h for help, then backing up and stopping"; touch runs/FAILED; sleep 14400; finish; exit 0; }

if [ ! -f runs/base/PHASE_DONE ]; then pick_mode base "$BATCH"; fi
if awk -v h="$HOURS_B" 'BEGIN { exit !(h > 0) }'; then pick_mode sharp "$BATCH_B"; fi      # now, so a problem shows today and not tonight
if [ ! -f runs/base/PHASE_DONE ]; then
  train_run base "$LR" 0.75 "$HOURS_B" --self-p "$SELF_P" --self-after "$SELF_AFTER_A" || give_up base
  evaluate base
  mkdir -p runs/base; touch runs/base/PHASE_DONE
fi
if awk -v h="$HOURS_B" 'BEGIN { exit !(h > 0) }' && more 0.3; then
  ( backed_up base || backup base --full ) &                  # the coarse model is final: keep it safe while the fine one starts
  fine=1
  if [ ! -f runs/sharp/init.pt ] && [ ! -f runs/sharp/latest.pt ]; then
    "$PY" -m wm.grow --src runs/base/latest.pt --config sharp --out runs/sharp/init.pt || fine=0
  fi
  if [ $fine = 1 ] && train_run sharp "$LR_B" 2 0 --init runs/sharp/init.pt --self-p "$SELF_P" --self-after "$SELF_AFTER"; then
    evaluate sharp
  else
    say "the fine model keeps failing: the coarse one uses the remaining hours instead"
    touch runs/SHARP_FAILED
    train_run base "$LR_B" 1 0 || give_up base
    evaluate base
  fi
fi
finish
