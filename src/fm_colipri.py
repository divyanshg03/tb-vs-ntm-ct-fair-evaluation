r"""COLIPRI (Microsoft, MIT; weights in E:\AI_Models\HuggingFace) embeddings from the CACHED lung crops (E:\BTP_Cache\lung_crops) with the lobe labels of lobe_pass.py.
Why patch tokens: an independent benchmark reports that pooled whole-scan embeddings are near chance for subtle focal lesions, so besides the model's pooled vector we pool the 24x24x24 patch-token grid
INSIDE THE LUNG MASK (mean and 90th percentile per channel). The mask is pushed through the very same processor (as a two-valued image) so that it lies exactly on the token grid.
Features per patient (output/fm_colipri_cache/<case>.npz): pooled [768], lung_mean [768], lung_p90 [768], n_lung_tokens.
Usage: python fm_colipri.py [cohort csv, default cohort_ge1078.csv] [max_patients]     env WAIT=1: keep polling for newly cached patients until output/pass_ge1078_done.txt exists
Order: the 671 dev patients first. Resumable. Plan v2 component E2 (docs/PLAN_V2.md)."""
import os, sys, time, json
import paths; paths.set_model_homes()
import numpy as np, pandas as pd, torch, torchio as tio
from dotenv import load_dotenv
from colipri import get_model, get_processor
import splits

import paths                                                          # machine-specific locations (BTP_CACHE, AI_MODELS), see paths.py
CACHE = paths.require_cache()


def to_image(arr_zyx, sp, fill=None):
    """[z,y,x] array in DICOM axes -> torchio ScalarImage in LPS+ (the orientation of the model card's sample), spacing from the DICOM."""
    dz, dy, dx = sp
    t = torch.from_numpy(np.ascontiguousarray(arr_zyx.transpose(2, 1, 0))).float()[None]
    return tio.ScalarImage(tensor=t, affine=np.diag([-dx, -dy, dz, 1.0]))


if __name__ == "__main__":
    load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
    OUT = os.environ["OUTPUT_DIR"]; cohort = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].isdigit() else "cohort_ge1078.csv"
    limit = int(sys.argv[-1]) if sys.argv[-1].isdigit() else 0
    os.makedirs(f"{OUT}/fm_colipri_cache", exist_ok=True)
    dev = set(splits.dev2().case)
    cases = sorted(pd.read_csv(f"{OUT}/{cohort}").case, key=lambda c: (c not in dev, c))
    out = lambda c: f"{OUT}/fm_colipri_cache/{c}.npz"
    ready = lambda c: os.path.exists(os.path.join(CACHE, f"{c}.npy")) and os.path.exists(f"{OUT}/lobes_crop/{c}.npz") and os.path.exists(f"{OUT}/lobe_feats/{c}.json")
    model = get_model().cuda().eval(); processor = get_processor(); t0 = time.time(); n = 0
    print(f"colipri: {sum(os.path.exists(out(c)) for c in cases)} of {len(cases)} already done", flush=True)
    while True:
        todo = [c for c in cases if not os.path.exists(out(c)) and ready(c)]
        if not todo or (limit and n >= limit):
            if not todo and os.environ.get("WAIT") and not os.path.exists(f"{OUT}/pass_ge1078_done.txt") and not limit:
                time.sleep(60); continue
            break
        for c in todo[:20]:
            vol = np.load(os.path.join(CACHE, f"{c}.npy")); lob = np.load(f"{OUT}/lobes_crop/{c}.npz")["lobes"]; sp = tuple(json.load(open(f"{OUT}/lobe_feats/{c}.json"))["spacing"])
            ct = processor.process_images(to_image(vol, sp))                                   # (1,192,192,192) at 2 mm
            m = processor.process_images(to_image(np.where(lob > 0, 100, -1000).astype(np.int16), sp))      # the lung mask as a two-valued image on the same grid
            m = m[0] if isinstance(m, (list, tuple)) else m                                    # process_images returns one tensor per image
            m = (m.data if hasattr(m, "data") else torch.as_tensor(m)).float(); m = m.reshape((1, 1) + tuple(m.shape[-3:]))     # torchio image -> tensor
            thr = (float(m.min()) + float(m.max())) / 2; mask = (m > thr).float()               # [1,1,192,192,192]
            with torch.no_grad(), torch.autocast("cuda", torch.float16):
                batch = processor.to_images_batch(ct)
                pooled = model.encode_image(batch, pool=True, project=True)[0].float().cpu().numpy()
                grid = model.encode_image(batch)[0].float()                                     # [768,24,24,24]
            frac = torch.nn.functional.avg_pool3d(mask.cuda(), 8)[0, 0]                         # lung fraction per token [24,24,24]
            sel = (frac >= 0.5).flatten()
            if int(sel.sum()) < 10:
                sel = (frac > 0).flatten()
            tok = grid.flatten(1)[:, sel]                                                       # [768, n_lung_tokens]
            np.savez(f"{OUT}/fm_colipri_cache/{c}.tmp.npz", pooled=pooled, lung_mean=tok.mean(1).cpu().numpy(), lung_p90=torch.quantile(tok, 0.9, dim=1).cpu().numpy(), n_lung_tokens=np.int32(sel.sum().item()))
            os.replace(f"{OUT}/fm_colipri_cache/{c}.tmp.npz", out(c)); n += 1; torch.cuda.empty_cache()
            if n % 10 == 0 or limit:
                print(f"[{n} done] {c}: {int(sel.sum())} lung tokens of {frac.numel()}, mask threshold {thr:.2f}, grid {tuple(grid.shape)}, peak GPU {torch.cuda.max_memory_allocated()/1e9:.1f} GB ({(time.time()-t0)/60:.1f} min, {(time.time()-t0)/n:.1f} s per patient)", flush=True)
            if limit and n >= limit:
                break
    print(f"colipri finished: {n} embedded in this run", flush=True)
