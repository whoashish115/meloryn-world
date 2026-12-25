"""Live view of the training in a terminal (runs on the RunPod pod; standard library only). Ctrl+C closes it, training goes on.

Default: a scrolling log. --dashboard: one screen that refreshes. --once: print that screen once.
"""
import json
import os
import re
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P, B, D, G, Y, R, X = "\033[95m", "\033[1m", "\033[96m", "\033[92m", "\033[93m", "\033[91m", "\033[0m"     # bright colors only


def rows(path):
    out = []
    try:
        with open(path, errors="replace") as f:
            for line in f:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
    except OSError:
        pass
    return out


def env():
    e = {}
    try:
        for line in open(f"{ROOT}/runpod/settings.env"):
            k, _, v = line.strip().partition("=")
            e[k] = v
    except OSError:
        pass
    return e


def spark(v, n=60):
    v = v[-4000:]
    if len(v) < 2:
        return ""
    k = max(1, len(v) // n)
    v = [sum(v[i:i + k]) / len(v[i:i + k]) for i in range(0, len(v), k)][-n:]
    lo, hi = min(v), max(v)
    return "".join("▁▂▃▄▅▆▇█"[int((x - lo) / (hi - lo + 1e-12) * 7)] for x in v)


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=8).stdout.strip()
    except Exception:
        return ""


def gpu():
    try:
        use, used, total, temp, power = (x.strip() for x in sh("nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,"
                                                               "power.draw --format=csv,noheader,nounits").splitlines()[0].split(","))
        return f"use {use}%   memory {float(used) / float(total):.0%}   {temp} C   {float(power):.0f} W"
    except Exception:
        return "(not available)"


def keeper():
    """Is runpod/keep.sh (the loop that keeps the training going) alive?"""
    try:
        pid = int(open(f"{ROOT}/runs/keep.pid").read())
        os.kill(pid, 0)
        return "running"
    except (OSError, ValueError):
        return "finished" if os.path.exists(f"{ROOT}/runs/DONE") else "NOT RUNNING (start it again: .\\runpod\\runpod.ps1 -Train)"


def screen():
    e, now = env(), time.time()
    start, budget, price = float(e.get("START", now)), float(e.get("BUDGET_H", 24)), float(e.get("PRICE", 0))
    used = (now - start) / 3600
    run = "sharp" if os.path.exists(f"{ROOT}/runs/sharp/log.jsonl") else "base"
    vae, dyn = rows(f"{ROOT}/runs/vae/log.jsonl"), rows(f"{ROOT}/runs/{run}/log.jsonl")
    stage = "finished" if os.path.exists(f"{ROOT}/runs/DONE") else "FAILED, see the log below" if os.path.exists(f"{ROOT}/runs/FAILED") else \
        "world model" if any(r.get("stage") == "dyn" for r in dyn) else "tokenizer" if vae else "setting up"
    o = [f"{P}{B}  MELORYN  180M world model{X}   {D}{time.strftime('%a %d %b %H:%M:%S')}{X}", ""]
    o.append(f"  {B}stage{X}      {Y}{stage}{X}      training loop: {keeper()}")
    end = time.strftime("%a %d %b %H:%M", time.localtime(start + budget * 3600))
    bar = int(40 * min(1, used / budget))
    o.append(f"  {B}time{X}       {P}{'█' * bar}{D}{'░' * (40 - bar)}{X}  {used:.2f} of {budget:g} h   ${used * price:.2f}   ends {end}")
    o.append(f"  {B}GPU{X}        {gpu()}")
    mem = sh("free -g | awk '/Mem/ {print $3 \" of \" $2 \" GB\"}'")
    o.append(f"  {B}computer{X}   load {os.getloadavg()[0]:.1f} of {os.cpu_count()} cores   memory {mem}")
    v = [r for r in vae if r.get("stage") == "vae"]
    if v:
        x, ev = v[-1], [r for r in vae if r.get("stage") == "vae_eval"]
        o += ["", f"  {B}TOKENIZER{X}  step {x['step']:,}   loss {x['loss']:.4f}   lr {x['lr']:.1e}   grad {x['gn']}   {x['hours']:.2f} h"]
        if ev:
            o.append(f"             accuracy: whole picture {ev[-1]['pixel_acc']:.2%}   {G}Lumi {ev[-1]['hero_acc']:.2%}{X}")
    d = [r for r in dyn if r.get("stage") == "dyn"]
    if d:
        x, ev = d[-1], [r for r in dyn if r.get("stage") in ("dyn_eval", "dyn_test")]
        o += ["", f"  {B}WORLD MODEL{X}  step {x['step']:,}   {x.get('frames_per_s', 0):,.0f} frames/s   {x.get('steps_per_s', 0)} steps/s   {x.get('frames_seen_M', 0):.1f}M frames seen   GPU memory {x['mem_gb']} GB"]
        o.append(f"    loss        {G}{x.get('loss_avg', x['loss']):.4f}{X}   {P}{spark([r.get('loss_avg', r['loss']) for r in d])}{X}")
        o.append(f"    lr {x['lr']:.2e}    gradient norm {x['gn']}    weight norm {x.get('weight_norm', '-')}")
        if ev:
            o.append(f"    {B}{'step':>9} {'val loss':>9} {'acc@1':>7} {'acc@8':>7} {'Lumi@1':>7} {'Lumi@4':>7} {'move':>6} {'jump':>6}{X}   {D}(move, jump: 1.0 = reacts like the real game; hourly full tests first, then the 15-minute tests){X}")
            full = [r for r in ev if r["stage"] == "dyn_eval"][-4:]
            for r in full + [r for r in ev if r["stage"] == "dyn_test"][-5:]:
                g = lambda k, p=True: ("-" if r.get(k) is None else f"{r[k]:.1%}" if p else f"{r[k]:.2f}")
                o.append(f"    {r['step']:>9,} {r['val_loss']:>9.4f} {g('next_frame' if 'next_frame' in r else 'acc_1'):>7} {g('all_biome' if 'all_biome' in r else 'acc_8'):>7} {g('hero_acc_1'):>7} {g('hero_acc_4'):>7} {g('control_move', False):>6} {g('control_jump', False):>6}")
    b = sh(f"tail -n 1 {ROOT}/runs/backup.log")
    o += ["", f"  {B}backup{X}     {b[:110] or 'none yet'}", "", f"  {D}--- last log lines ---{X}"]
    o += [f"  {D}{line[:150]}{X}" for line in sh(f"tail -n 6 {ROOT}/run.log").splitlines()]
    return "\n".join(o)


def fmt(r):
    """one readable line for one log entry"""
    st, n = r.get("stage"), r.get("step", 0)
    if st == "vae":
        return f"tokenizer  step {n:>7,}  loss {r['loss']:.4f}  lr {r['lr']:.1e}  grad {r['gn']:<7} {r['hours']:.2f} h"
    if st == "vae_eval":
        return f"{G}{B}TEST       step {n:>7,}  whole picture {r['pixel_acc']:.2%}   Lumi {r['hero_acc']:.2%}{X}"
    if st == "dyn":
        return (f"world      step {n:>7,}  loss {r.get('loss_avg', r['loss']):.4f}{f"  own frames {r['loss_own']:.4f}" if 'loss_own' in r else ''}  lr {r['lr']:.1e}  grad {r['gn']:<6} weights {r.get('weight_norm', '-')}  "
                f"{r.get('frames_per_s', 0):,.0f} frames/s  {r.get('frames_seen_M', 0):.1f}M frames  {r['mem_gb']} GB  {r['hours_total']:.2f} h")
    if st == "dyn_test":
        if "all_act" not in r:
            return f"{G}TEST       step {n:>7,}  held-out loss {r['val_loss']:.4f}   next frame right {r['acc_1']:.1%}   8 frames ahead {r['acc_8']:.1%}{X}"
        worst = sorted((v, k) for k, v in r.items() if k.split("_")[0] in ("biome", "act", "mon", "ev") and not k.startswith("all"))[:5]
        return (f"{G}TEST       step {n:>7,}  held-out loss {r['val_loss']:.4f}  next frame {r['next_frame']:.1%} | 8 ahead: 8 biomes {r['all_biome']:.1%}  12 actions {r['all_act']:.1%}  "
                f"10 monsters {r['all_mon']:.1%}  12 events {r['all_ev']:.1%} | weakest: {', '.join(f'{k} {v:.0%}' for v, k in worst)}{X}")
    if st == "dyn_eval":
        g = lambda k: "-" if r.get(k) is None else f"{r[k]:.1%}"
        return (f"{P}{B}BENCHMARK  step {n:>7,}  held-out loss {r['val_loss']:.4f}   next frame {g('acc_1')}   8 ahead {g('acc_8')}   "
                f"Lumi {g('hero_acc_1')} / 4 ahead {g('hero_acc_4')} (best possible {g('hero_tokenizer_ceiling')})   "
                f"reacts to move {r.get('control_move', '-')} jump {r.get('control_jump', '-')}   "
                f"after 8 s of free play: Lumi there {g('long_lumi')} (real game {g('long_lumi_real')}), picture intact {g('long_ok_160')}   "
                f"rules: mote counted {g('event_mote')}, heart lost {g('event_heart')}{X}")
    if st == "tokenizer_check":
        return f"{G}{B}TOKENIZER  accuracy {r['pixel_acc']:.2%}   Lumi {r['hero_acc']:.2%}{X}"
    return f"{Y}{json.dumps(r)[:200]}{X}"


def spent(e):
    return (time.time() - float(e.get("START", time.time()))) / 3600 * float(e.get("PRICE", 0))


def status(e):
    used = (time.time() - float(e.get("START", time.time()))) / 3600
    budget = float(e.get('BUDGET_H', 24))
    return f"{D}STATUS     {Y}{B}spent ${spent(e):.2f}{X}{D} (will end at ${budget * float(e.get('PRICE', 0)):.2f})   {used:.2f} of {budget:g} h, {max(0, budget - used):.1f} h left   GPU {gpu()}   load {os.getloadavg()[0]:.1f}/{os.cpu_count()}   backup: {sh(f'tail -n 1 {ROOT}/runs/backup.log')[:70] or 'none yet'}{X}"


def follow():
    """Scrolling log: every entry stays on screen. New entries appear as they are written; a status line every minute."""
    e, pos, seen, last = env(), {}, set(), 0
    files = [f"{ROOT}/run.log"]
    back = 60                                              # show the last lines first
    while True:
        for p in files:
            try:
                with open(p, errors="replace") as f:
                    if p not in pos:
                        lines = f.read().splitlines()
                        pos[p] = f.tell()
                        lines = lines[-back:]
                    else:
                        f.seek(0, 2)
                        if f.tell() < pos[p]:
                            pos[p] = 0
                        f.seek(pos[p])
                        lines = f.read().splitlines()
                        pos[p] = f.tell()
            except OSError:
                continue
            old = p not in seen                             # lines from before this view was opened carry no time
            seen.add(p)
            for line in lines:
                if not line.strip():
                    continue
                line = re.sub(r"^\[\d\d:\d\d:\d\d\] ", "", line)       # the server's own UTC time
                try:
                    out = fmt(json.loads(line)) + ("" if old else f"  {Y}${spent(e):.2f}{X}")
                except (ValueError, KeyError, TypeError):
                    out = line[:200]
                print(f"{D}{'earlier ' if old else time.strftime('%H:%M:%S')}{X} {out}", flush=True)
        if time.time() - last > 60:
            print(f"{D}{time.strftime('%H:%M:%S')}{X} {status(e)}", flush=True)
            last = time.time()
        time.sleep(1)


if __name__ == "__main__":
    if "--once" in sys.argv:
        print(screen())
        raise SystemExit
    try:
        if "--dashboard" not in sys.argv:
            follow()
        while True:
            s = screen()
            sys.stdout.write("\033[H\033[2J" + s + f"\n\n  {D}refreshes every 5 s. Ctrl+C closes this view; training goes on.{X}\n")
            sys.stdout.flush()
            time.sleep(5)
    except KeyboardInterrupt:
        pass
