"""Item 3: frozen CT foundation-model embeddings per patient (inference only, GPU, fp16).
  merlin : Stanford Merlin I3D-ResNet image encoder, its own preprocessing (RAS, 1.5x1.5x3 mm, HU -1000..1000, 224x224x160) -> global vector
  ctfm   : CT-FM SegResEncoder (project-lighter), preprocessing from its model card (SPL, HU -1024..2048), cropped to the lung box
           -> global mean of the deepest feature map + mean inside each lobe (lobe map from TotalSegmentator, output/masks_ts_lobes)
Weights: Merlin -> E:\AI_Models\Merlin (junction), CT-FM -> HF_HOME = E:\AI_Models\HuggingFace.
Usage: python fm_embed.py merlin|ctfm   (env COHORT, default cohort_ge.csv). Output: OUTPUT_DIR/fm_<model>/<case>.npz. Resumable."""
import os, sys, time
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from dotenv import load_dotenv
from monai.data import MetaTensor
from monai.transforms import Orientation, Spacing, ScaleIntensityRange, SpatialPad, CenterSpatialCrop
from zip_load import case_index, load_case_zip

DEV = torch.device("cuda")


def meta(vol, sp):
    """[z,y,x] int16 HU (DICOM LPS axes) -> channel-first MetaTensor [1,x,y,z] with a RAS affine (x,y flipped)."""
    dz, dy, dx = sp
    return MetaTensor(torch.from_numpy(np.ascontiguousarray(vol.transpose(2, 1, 0))).float()[None], affine=torch.diag(torch.tensor([-dx, -dy, dz, 1.0], dtype=torch.float64)))


def build(name):
    if name == "merlin":
        from merlin import Merlin
        m = Merlin(ImageEmbedding=True).eval().to(DEV)
        tf = [Orientation(axcodes="RAS"), Spacing(pixdim=(1.5, 1.5, 3), mode="bilinear"),
              ScaleIntensityRange(a_min=-1000, a_max=1000, b_min=0.0, b_max=1.0, clip=True), SpatialPad([224, 224, 160]), CenterSpatialCrop([224, 224, 160])]

        def run(vol, sp, lobes):
            x = meta(vol, sp)
            for t in tf:
                x = t(x)
            with torch.no_grad(), torch.autocast("cuda", torch.float16):
                out = m(x.as_tensor()[None].to(DEV))
            out = out[0] if isinstance(out, (tuple, list)) else out
            return {"global": out.float().flatten().cpu().numpy()}
        return run
    if name == "ctfm":
        from lighter_zoo import SegResEncoder
        m = SegResEncoder.from_pretrained("project-lighter/ct_fm_feature_extractor").eval().to(DEV)
        scale = ScaleIntensityRange(a_min=-1024, a_max=2048, b_min=0, b_max=1, clip=True)

        def run(vol, sp, lobes):
            z, y, x = np.nonzero(lobes)                                  # crop to the lung box (+8 voxels) to fit in 8 GB
            sl = tuple(slice(max(a.min() - 8, 0), a.max() + 9) for a in (z, y, x))
            v, l = vol[sl], lobes[sl]
            # SPL = axis0 superior, axis1 posterior, axis2 left: our z is feet->head (flip), y is anterior->posterior, x is right->left
            t = scale(torch.from_numpy(np.ascontiguousarray(v[::-1])).float())[None, None].to(DEV)
            with torch.no_grad(), torch.autocast("cuda", torch.float16):
                fmap = m(t)[-1].float()                                  # [1, C, z', y', x']
            lab = torch.from_numpy(np.ascontiguousarray(l[::-1])).to(DEV)[None, None].float()
            lab = F.interpolate(lab, size=fmap.shape[2:], mode="nearest")[0, 0].long()
            out = {"global": fmap.mean((2, 3, 4))[0].cpu().numpy()}
            for i in range(1, 6):
                w = (lab == i)
                out[f"lobe{i}"] = (fmap[0][:, w].mean(1) if w.any() else torch.zeros(fmap.shape[1], device=DEV)).cpu().numpy()
            return out
        return run
    raise SystemExit("model must be merlin or ctfm")


if __name__ == "__main__":
    load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
    name = sys.argv[1]; OUT = os.environ["OUTPUT_DIR"]; ZIP = os.environ.get("ARCHIVE_ZIP") or os.path.join(os.path.dirname(__file__), "..", "..", "archive.zip")
    os.makedirs(f"{OUT}/fm_{name}", exist_ok=True)
    cases = list(pd.read_csv(f"{OUT}/{os.environ.get('COHORT', 'cohort_ge.csv')}").case)
    todo = [c for c in cases if not os.path.exists(f"{OUT}/fm_{name}/{c}.npz")]
    print(f"{name}: {len(todo)} of {len(cases)} cases to do", flush=True)
    run = build(name); idx = case_index(ZIP); t0 = time.time()
    for n, c in enumerate(todo, 1):
        cls, case = c.split("_", 1)
        vol, sp = load_case_zip(ZIP, idx[f"{cls}/{case}"])
        lobes = np.load(f"{OUT}/masks_ts_lobes/{c}.npz")["lobes"]
        emb = run(vol, sp, lobes)
        np.savez(f"{OUT}/fm_{name}/{c}.tmp.npz", **emb); os.replace(f"{OUT}/fm_{name}/{c}.tmp.npz", f"{OUT}/fm_{name}/{c}.npz")
        if n % 20 == 0 or n == len(todo):
            print(f"[{n}/{len(todo)}] {c} dims {[(k, v.shape[0]) for k, v in emb.items()][:2]} peak GPU {torch.cuda.max_memory_allocated()/1e9:.1f} GB ({(time.time()-t0)/60:.0f} min)", flush=True)
        torch.cuda.empty_cache()
