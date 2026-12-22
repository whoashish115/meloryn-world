"""Optional Weights & Biases tracking. Does nothing unless WANDB_API_KEY is set (or WANDB_MODE=offline).

The run id comes from the run name, so every session of one run (after a restart or on a new machine) continues the
same W&B run. Tracking can never stop training: any W&B error is printed once and tracking is switched off.

    WANDB_API_KEY   your key (an environment variable on the training machine; never put it in a file)
    WANDB_PROJECT   default "Meloryn-S-180M" (named like the model)    WANDB_RUN_ID   overrides the automatic run id
"""
import json
import os

MODEL = "Meloryn-S"                     # the model's name without its size; the W&B project is Meloryn-S-180M
# <kind>-<run folder> -> W&B run name and tags, as in the other projects (Colorance-M-s1-256): <model>-<stage>-<token size>;
# stage 1 = 16-px tokens (base), stage 2 = 8-px tokens (sharp)
RUNS = {
    "tokenizer-vae": (f"{MODEL}-tokenizer", ["tokenizer"]),
    "dynamics-base": (f"{MODEL}-s1-16px", ["16px", "stage-1"]),
    "dynamics-sharp": (f"{MODEL}-s2-8px", ["8px", "stage-2", "continues-stage-1"]),
    "eval-base": (f"{MODEL}-s1-eval", ["eval", "stage-1"]),
    "eval-sharp": (f"{MODEL}-s2-eval", ["eval", "stage-2"]),
}


class Tracker:
    """<out>/wandb_run.txt (optional) gives the run its own W&B page: line 1 its name, line 2 the first line of log.jsonl that
    belongs to it, line 3 its id. A new page first gets everything already in log.jsonl from there on. Steps that a restart repeats are
    not drawn twice (log.jsonl keeps all of them)."""
    def __init__(self, out, kind, config):
        self.run, self.seen = None, {}
        offline = os.environ.get("WANDB_MODE") == "offline"
        if not (offline or os.environ.get("WANDB_API_KEY")):
            return
        try:
            import wandb
            label, start, own = f"{kind}-{os.path.basename(os.path.normpath(out))}", 1, os.path.join(out, "wandb_run.txt")
            run_id = f"meloryn-{label}"                                     # ids never change, so restarts resume
            label, tags = RUNS.get(label, (f"{MODEL}-{label}", []))
            split = kind == "dynamics" and os.path.exists(own)
            if split:
                lines = open(own).read().split("\n")
                label, start, run_id = lines[0].strip(), int(lines[1]), lines[2].strip()
            self.wandb = wandb
            self.run = wandb.init(
                project=os.environ.get("WANDB_PROJECT", f"{MODEL}-180M"), name=label, job_type="eval" if kind == "eval" else "train", tags=tags,
                id=os.environ.get("WANDB_RUN_ID", run_id), resume="allow", config=config,
                dir=os.environ.get("WANDB_DIR", out),
                # no source code, git remote or machine details are sent
                settings=wandb.Settings(disable_code=True, disable_git=True, x_disable_meta=True, console="off"))
            # own x-axis: a resumed run may repeat a few steps since the last checkpoint
            self.run.define_metric("step")
            self.run.define_metric("*", step_metric="step")
            have = (self.run.summary.get("step") or 10 ** 12) if self.run.resumed else -1         # what the page already shows
            path = os.path.join(out, "log.jsonl")
            for line in open(path).read().splitlines()[start - 1:] if os.path.exists(path) else ():
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if split and r.get("step", 0) > have:
                    # tests before the complete suite: their acc_* and pictures came from one or two worlds only
                    self.log({k: v for k, v in r.items() if k not in ("acc_1", "acc_8", "acc_last", "image", "gif") or "all_act" in r})
                self.seen[r.get("stage")] = max(self.seen.get(r.get("stage"), -1), r.get("step", 0))
        except Exception as e:
            self._off(e)

    def _off(self, e):
        print(f"[wandb] tracking off: {type(e).__name__}: {e}", flush=True)
        self.run = None

    def log(self, rec):
        if self.run is None:
            return
        try:
            stage = rec.get("stage", "log")
            if rec.get("step", 0) <= self.seen.get(stage, -1):
                return
            row = {f"{stage}/{k}": v for k, v in rec.items()
                   if k not in ("step", "seconds") and not (k == "hours" and "hours_total" in rec) and isinstance(v, (int, float)) and not isinstance(v, bool)}
            if rec.get("gif") and os.path.exists(rec["gif"]):
                row[f"{stage}/real_vs_dream"] = self.wandb.Video(rec["gif"], format="gif")
            if rec.get("image") and os.path.exists(rec["image"]):
                row[f"{stage}/picture"] = self.wandb.Image(rec["image"], caption=f"step {rec.get('step', 0):,}: real game above, model below")
            row["step"] = rec.get("step", 0)
            self.run.log(row)
        except Exception as e:
            self._off(e)

    def finish(self):
        if self.run is not None:
            try:
                self.run.finish()
            except Exception as e:
                self._off(e)
            self.run = None
