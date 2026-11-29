"""Back up a training run to a PRIVATE Hugging Face repo (needs HF_TOKEN), so nothing depends on one machine.

    python -m wm.backup --runs runs --run base            # tokenizer, EMA weights, logs, samples
    python -m wm.backup --runs runs --run base --full     # plus latest.pt, the full training state (~2.9 GB)
    python -m wm.backup --restore --runs runs --run base  # download everything (to continue on another machine)

Old versions are squashed after each full backup, so the repo does not keep growing.
"""
import argparse
import hashlib
import os
import shutil
import time

REPO = os.environ.get("WM_BACKUP_REPO", "Meloryn-Training")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--run", default="base")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--restore", action="store_true")
    a = ap.parse_args()
    from huggingface_hub import HfApi, snapshot_download
    api = HfApi()
    repo = REPO if "/" in REPO else f"{api.whoami()['name']}/{REPO}"
    if a.restore:
        print("restored to", snapshot_download(repo, local_dir=a.runs, allow_patterns=["vae/*", f"{a.run}/*", "*.log"]))
        return
    api.create_repo(repo, private=True, exist_ok=True)
    if not api.repo_info(repo).private:
        raise SystemExit(f"{repo} is public: refusing to upload")
    staged = time.time()
    stage = os.path.join(a.runs, "_backup")                  # hard links: one consistent moment, no copying
    shutil.rmtree(stage, ignore_errors=True)
    names = ["vae/vae.pt", "vae/log.jsonl", f"{a.run}/log.jsonl", f"{a.run}/ema_fp16.pt", f"{a.run}/eval/report.json",
             "probe_eager.log", "probe_compile.log", "mode", "run.log", "system.log"] + ([f"{a.run}/latest.pt"] if a.full else [])
    for d in (f"{a.run}/samples", f"{a.run}/eval"):
        p = os.path.join(a.runs, d)
        if os.path.isdir(p):
            names += [f"{d}/{f}" for f in sorted(os.listdir(p)) if f.endswith(".gif")][-12:] + [f"{d}/{f}" for f in sorted(os.listdir(p)) if f.endswith(".png")][-12:]
    n = 0
    for f in names:
        src, dst = os.path.join(a.runs, f), os.path.join(stage, f)
        if os.path.exists(src):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            os.link(src, dst)
            n += 1
    api.upload_folder(repo_id=repo, folder_path=stage, commit_message="full backup" if a.full else "backup")
    remote = {f.path: f for f in api.list_repo_tree(repo, recursive=True) if hasattr(f, "size")}
    for f in ("vae/vae.pt", f"{a.run}/ema_fp16.pt", f"{a.run}/latest.pt"):          # what is there must be what we have
        p = os.path.join(stage, f)
        if os.path.exists(p):
            with open(p, "rb") as fh:
                h = hashlib.file_digest(fh, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else hashlib.sha256(fh.read()).hexdigest()
            lfs = remote[f].lfs if f in remote else None
            got = (lfs.get("sha256") if isinstance(lfs, dict) else getattr(lfs, "sha256", None)) if lfs else None
            if got != h:
                raise SystemExit(f"verification failed for {f}")
    if a.full:
        if os.path.exists(os.path.join(stage, a.run, "latest.pt")):
            for f in (os.path.join(a.runs, "LAST_FULL"), os.path.join(a.runs, a.run, "FULL_OK")):     # FULL_OK newer than latest.pt: safe
                with open(f, "w") as fh:
                    fh.write("ok")
            os.utime(os.path.join(a.runs, a.run, "FULL_OK"), (staged, staged))
        else:
            raise SystemExit("no latest.pt to back up yet")
        try:                                                  # only tidies old versions; the backup above is already verified
            api.super_squash_history(repo_id=repo)
        except Exception as e:
            print(f"could not squash old versions: {type(e).__name__}", flush=True)
    shutil.rmtree(stage, ignore_errors=True)
    print(f"backed up {n} files to {repo} (private)", flush=True)


if __name__ == "__main__":
    main()
