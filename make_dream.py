"""Turn a trained world model into the itch.io game: itch/meloryn-dream.zip (no game engine inside).

    .venv\\Scripts\\python make_dream.py --model ema_fp16.pt --vae vae.pt --report runs\\base\\eval\\report.json
    .venv\\Scripts\\python make_dream.py --test          # untrained weights, to test the page; makes no zip

Needs: pip install onnx onnxscript onnxruntime, and the browser runtime (npm install in dream/, done once).
"""
import argparse
import json
import os
import shutil
import zipfile

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ORT = os.path.join(HERE, "dream", "node_modules", "onnxruntime-web", "dist")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--vae")
    ap.add_argument("--report", help="eval/report.json from wm.evaluate (required for a publishable build)")
    ap.add_argument("--test", action="store_true", help="untrained weights; never produces a zip")
    ap.add_argument("--config", default="game", help="model size for --test")
    ap.add_argument("--steps", type=int, default=4, help="denoising steps built into the game")
    ap.add_argument("--dit", default=None, help="--test only: JSON overrides of the model size, for benchmarks")
    ap.add_argument("--vae-ch", default=None, help="--test only: tokenizer channels, e.g. 16,32,64")
    ap.add_argument("--out", default=os.path.join(HERE, "itch", "build", "dream"))
    a = ap.parse_args()
    from wm.dit import WorldModel, DIT_CONFIGS
    from wm.evaluate import load_model
    from wm.export_web import export
    from wm.vae import FrameVAE, VAE_CONFIGS, vae_from_ckpt
    from dream_media import media
    if a.test:
        torch.manual_seed(0)
        from dataclasses import replace
        cfg, vcfg = DIT_CONFIGS[a.config], VAE_CONFIGS["game"]
        cfg = replace(cfg, **json.loads(a.dit)) if a.dit else cfg
        vcfg = replace(vcfg, ch=tuple(int(c) for c in a.vae_ch.split(","))) if a.vae_ch else vcfg
        model, vae, report = WorldModel(cfg), FrameVAE(vcfg), {}
        with torch.no_grad():                # zero-initialised layers would make the speed test unrealistic
            for p in model.parameters():
                if not p.any():
                    p.normal_(std=0.02)
    else:
        if not (a.model and a.vae and a.report):
            raise SystemExit("needs --model, --vae and --report (evaluate the model first), or --test")
        model = load_model(a.model, "cpu")
        vae = vae_from_ckpt(torch.load(a.vae, map_location="cpu"))
        report = json.load(open(a.report, encoding="utf-8"))
    shutil.rmtree(a.out, ignore_errors=True)
    err = export(model, vae, a.out, steps=a.steps, trained=not a.test, info=report)
    print("PyTorch vs exported:", {k: f"{v:.2e}" for k, v in err.items()})
    if err["latent_err"] > 1e-2 or err["pixel_mismatch"] > 1e-3:
        raise SystemExit("exported model does not match PyTorch; not building")
    media(a.out)
    for f in ("index.html", "player.js", "style.css"):
        shutil.copy(os.path.join(HERE, "dream", f), a.out)
    meta = json.load(open(os.path.join(a.out, "meta.json")))
    meta["sizes"] = {f: os.path.getsize(os.path.join(a.out, f)) for f in ("dream.onnx",)}
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"))
    os.makedirs(os.path.join(a.out, "ort"))
    for f in sorted(os.listdir(ORT)):
        if f == "ort.webgpu.min.mjs" or (f.startswith("ort-wasm-simd-threaded.") and "jspi" not in f and f.endswith((".mjs", ".wasm"))):
            shutil.copy(os.path.join(ORT, f), os.path.join(a.out, "ort", f))
    size = {f: os.path.getsize(os.path.join(a.out, f)) / 2 ** 20 for f in ("dream.onnx", "starts.bin")}
    print("files (MB):", {k: round(v, 1) for k, v in size.items()})
    if a.test:
        print("test page in", a.out, "(no zip: the weights are untrained)")
        return
    out = os.path.join(HERE, "itch", "meloryn-dream.zip")
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for d, _, fs in os.walk(a.out):
            for f in fs:
                p = os.path.join(d, f)
                z.write(p, os.path.relpath(p, a.out).replace(os.sep, "/"))
    print("built", out, f"{os.path.getsize(out) / 2 ** 20:.1f} MB")


if __name__ == "__main__":
    main()
