r"""Frozen CT foundation-model embeddings from the CACHED lung crops (E:\BTP_Cache\lung_crops) and lobe labels (output/lobes_crop) written by lobe_pass.py: no archive decoding.
  ctfm   CT-FM SegResEncoder (project-lighter, Apache-2.0): global mean of the deepest feature map + mean inside each of the 5 lobes. The model card does no resampling
         and gives no voxel size, so the choice is ours: EVERY patient is resampled to 1.5 mm isotropic voxels before the encoder (trilinear CT, nearest labels). That is a
         uniform, label-blind rule, and it keeps scan-specific voxel sizes (which follow body size) out of the features; it also cuts GPU memory about 4x.
  merlin Stanford Merlin image encoder with its own mandatory preprocessing (RAS, 1.5 x 1.5 x 3 mm, HU -1000..1000, 224x224x160) -> global vector.
Usage: python fm_embed_cache.py ctfm|merlin [cohort csv, default cohort_ge1078.csv]     env WAIT=1: keep polling for newly cached patients until output/pass_ge1078_done.txt exists
Order: the 279 dev patients first (so that the dev evaluation can start early), then everyone else as soon as their crop exists. Resumable.
Output: OUTPUT_DIR/fm_<model>_cache/<case>.npz. Weights: E:\AI_Models\HuggingFace (CT-FM), E:\AI_Models\Merlin."""
import os, sys, time, json
import paths; paths.set_model_homes()
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from dotenv import load_dotenv
from fm_embed import build
import splits

import paths                                                          # machine-specific locations (BTP_CACHE, AI_MODELS), see paths.py
CACHE = paths.require_cache()


def to_iso(vol, lob, sp, mm=1.5):
    dz, dy, dx = sp
    shape = (max(int(round(vol.shape[0] * dz / mm)), 16), max(int(round(vol.shape[1] * dy / mm)), 16), max(int(round(vol.shape[2] * dx / mm)), 16))
    v = F.interpolate(torch.from_numpy(vol.astype(np.float32))[None, None], size=shape, mode="trilinear", align_corners=False)[0, 0].round().numpy().astype(np.int16)
    l = F.interpolate(torch.from_numpy(lob)[None, None].float(), size=shape, mode="nearest")[0, 0].numpy().astype(np.uint8)
    return v, l, (mm, mm, mm)


if __name__ == "__main__":
    load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
    name = sys.argv[1]; OUT = os.environ["OUTPUT_DIR"]
    cohort = sys.argv[2] if len(sys.argv) > 2 else "cohort_ge1078.csv"
    os.makedirs(f"{OUT}/fm_{name}_cache", exist_ok=True)
    dev = set(splits.dev().case)
    cases = sorted(pd.read_csv(f"{OUT}/{cohort}").case, key=lambda c: (c not in dev, c))
    out = lambda c: f"{OUT}/fm_{name}_cache/{c}.npz"
    ready = lambda c: os.path.exists(os.path.join(CACHE, f"{c}.npy")) and os.path.exists(f"{OUT}/lobes_crop/{c}.npz") and os.path.exists(f"{OUT}/lobe_feats/{c}.json")
    run = build(name); t0 = time.time(); n = 0
    print(f"{name}: {sum(os.path.exists(out(c)) for c in cases)} of {len(cases)} already done", flush=True)
    while True:
        todo = [c for c in cases if not os.path.exists(out(c)) and ready(c)]
        if not todo:
            if os.environ.get("WAIT") and not os.path.exists(f"{OUT}/pass_ge1078_done.txt"):
                time.sleep(60); continue
            break
        for c in todo[:20]:                                   # re-scan the cache every 20 patients so that dev patients stay ahead
            vol = np.load(os.path.join(CACHE, f"{c}.npy")); lob = np.load(f"{OUT}/lobes_crop/{c}.npz")["lobes"]; sp = tuple(json.load(open(f"{OUT}/lobe_feats/{c}.json"))["spacing"])
            if name == "ctfm":
                vol, lob, sp = to_iso(vol, lob, sp)
            emb = run(vol, sp, lob)
            np.savez(f"{OUT}/fm_{name}_cache/{c}.tmp.npz", **emb); os.replace(f"{OUT}/fm_{name}_cache/{c}.tmp.npz", out(c))
            n += 1; torch.cuda.empty_cache()
            if n % 10 == 0:
                print(f"[{n} done this run] {c} dims {[(k, v.shape[0]) for k, v in emb.items()][:2]} peak GPU {torch.cuda.max_memory_allocated()/1e9:.1f} GB ({(time.time()-t0)/60:.0f} min, {(time.time()-t0)/n:.1f} s per patient)", flush=True)
    print(f"{name}: finished, {n} embedded in this run ({(time.time()-t0)/60:.0f} min)", flush=True)
