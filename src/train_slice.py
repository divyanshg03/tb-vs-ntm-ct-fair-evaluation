"""Component J of plan v2 (docs/PLAN_V2.md, addendum 2026-11-30): slice-context CNN ('2.5D').
Each stored slice of a patient is put together again from its 64x64 tiles (patches_grid_ts2: tile_rc = grid position; tiles with too little lung were never stored and stay black),
reduced to 256x256 (2x2 mean) and given to an ImageNet ResNet-18 together with its two neighbouring stored slices as the 3 input channels. Unlike the tile CNN the network sees both
lungs at once, so it can use WHERE the disease is. No flips (left/right matters); small shift / scale / rotation and intensity jitter. Month-matched patient weights as in train_v2.
Slice logits of every held-out patient are saved in the same format as the tile logits, so pool_eval.py works unchanged.
  python train_slice.py cv | final | test        (test needs ALLOW_TEST2=1)        env: SEED, PART, EPOCHS (15), PER_CASE (16 slices per patient and epoch), SMOKE=1
Output: output/v2_img/slice25d_r18_month_s<SEED>_p<PART>/"""
import os, sys, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F, torchvision
from dotenv import load_dotenv
import splits
from eval_v2 import month_weights
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
OUT = os.environ["OUTPUT_DIR"]
SEED = int(os.environ.get("SEED", 0)); PART = int(os.environ.get("PART", 0)); SMOKE = bool(os.environ.get("SMOKE"))
EPOCHS = int(os.environ.get("EPOCHS", 1 if SMOKE else 15)); PER_CASE = int(os.environ.get("PER_CASE", 16)); BS = 48
TAG = f"slice25d_r18_month_s{SEED}_p{PART}" + ("_smoke" if SMOKE else "")
WORK = f"{OUT}/v2_img/{TAG}"; os.makedirs(WORK, exist_ok=True)
DEV = torch.device("cuda")


def load_slices(case):
    """uint8 [S,256,256]: the stored slices of one patient in head-to-foot order, rebuilt from the tiles."""
    z = np.load(f"{OUT}/patches_grid_ts2/{case}.npz"); P, zi, rc = z["patches"], z["slice_idx"], z["tile_rc"]
    zs = np.unique(zi); pos = np.searchsorted(zs, zi); n = max(int(rc.max()) + 1, 8)
    canvas = np.zeros((len(zs), n, 64, n, 64), np.uint8)
    canvas[pos, rc[:, 0], :, rc[:, 1], :] = P
    canvas = canvas.reshape(len(zs), n * 64, n * 64)[:, :512, :512]
    return torch.from_numpy(canvas.reshape(len(zs), 256, 2, 256, 2).mean((2, 4)).round().astype(np.uint8))


def stack3(S, idx):
    """3-channel input for the slices idx of one patient: (slice above, slice, slice below), ends repeated."""
    idx = torch.as_tensor(idx); return torch.stack([S[(idx - 1).clamp(0)], S[idx], S[(idx + 1).clamp(max=len(S) - 1)]], 1)


class Net(nn.Module):
    def __init__(s):
        super().__init__()
        s.m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1); s.m.fc = nn.Linear(512, 1)
        s.register_buffer("mu", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)); s.register_buffer("sd", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(s, x):
        return s.m((x - s.mu) / s.sd).squeeze(1)


def prep(x, train):
    x = x.to(DEV, non_blocking=True).float().div(255)
    if train:
        n = len(x); a = (torch.rand(n, device=DEV) - .5) * 2 * np.deg2rad(7); sc = 1 + (torch.rand(n, device=DEV) - .5) * 0.2; t = (torch.rand(n, 2, device=DEV) - .5) * 0.12
        th = torch.stack([torch.stack([sc * a.cos(), -sc * a.sin(), t[:, 0]], 1), torch.stack([sc * a.sin(), sc * a.cos(), t[:, 1]], 1)], 1)
        x = F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), mode="bilinear", padding_mode="zeros", align_corners=False)
        x = (x * (1 + 0.1 * (torch.rand(n, 1, 1, 1, device=DEV) - .5)) + 0.05 * (torch.rand(n, 1, 1, 1, device=DEV) - .5)).clamp(0, 1)
    return x.contiguous(memory_format=torch.channels_last)


@torch.no_grad()
def slice_logits(m, S):
    m.eval(); out = []
    for i in range(0, len(S), 64):
        with torch.autocast("cuda", torch.float16):
            out.append(m(prep(stack3(S, np.arange(i, min(i + 64, len(S)))), False)).float().cpu())
    return torch.cat(out).numpy().astype(np.float16)


def train(T, y, month, seed):
    w = month_weights(y, month); w = torch.tensor((w / w.mean()).astype(np.float32), device=DEV)
    rng = np.random.default_rng(seed); torch.manual_seed(seed); m = Net().to(DEV).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(m.parameters(), 1e-4, weight_decay=1e-2)
    spe = int(np.ceil(len(T) * PER_CASE / BS)); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=EPOCHS * spe, pct_start=.2)
    scaler = torch.amp.GradScaler(); t0 = time.time()
    for ep in range(EPOCHS):
        m.train(); tot = 0
        idx = np.concatenate([np.stack([np.full(PER_CASE, i), rng.integers(0, len(T[i]), PER_CASE)], 1) for i in range(len(T))]); rng.shuffle(idx)
        for s in range(spe):
            b = idx[s * BS:(s + 1) * BS]
            if len(b) == 0: break
            x = prep(torch.cat([stack3(T[c], [k]) for c, k in b]), True); yy = torch.tensor(y[b[:, 0]], dtype=torch.float32, device=DEV); wb = w[torch.from_numpy(b[:, 0]).to(DEV)]
            with torch.autocast("cuda", torch.float16):
                loss = (F.binary_cross_entropy_with_logits(m(x).float(), yy, reduction="none") * wb).mean()
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step(); tot += loss.item()
        print(f"   ep {ep+1}/{EPOCHS} loss {tot/spe:.3f} ({time.time()-t0:.0f}s)", flush=True)
    return m


def dev_table():
    d = splits.dev2()
    if SMOKE:
        d = pd.concat([d[d.y == c].sample(30, random_state=0) for c in (0, 1)]).reset_index(drop=True)
        d["month"] = d.month.where(d.groupby("month").y.transform("nunique") == 2, d.month.mode()[0])
    return d


def step_cv():
    d = dev_table(); y = d.y.values; mo = d.month.values; fold = d[f"fold_s{PART}"].values
    print(f"{TAG}: dev patients {len(d)} (NTM {int(y.sum())}); rebuilding slices ...", flush=True)
    T = [load_slices(c) for c in d.case]; print(f"{sum(len(t) for t in T)} slices, {EPOCHS} epochs, {PER_CASE} slices/patient/epoch", flush=True)
    for k in range(5):
        f = f"{WORK}/oof_fold{k}.npz"
        if os.path.exists(f):
            print(f"fold {k}: done earlier", flush=True); continue
        te = np.flatnonzero(fold == k); tr = np.flatnonzero(fold != k); print(f"fold {k}: train {len(tr)} / test {len(te)} patients", flush=True)
        m = train([T[i] for i in tr], y[tr], mo[tr], SEED * 10 + k)
        np.savez_compressed(f + ".tmp.npz", **{d.case.values[i]: slice_logits(m, T[i]) for i in te}); os.replace(f + ".tmp.npz", f)
        del m; torch.cuda.empty_cache(); print(f"fold {k}: saved", flush=True)
    print("cv step finished", flush=True)


def step_final():
    d = dev_table()
    if os.path.exists(f"{WORK}/final.pt"):
        print("final model exists"); return
    m = train([load_slices(c) for c in d.case], d.y.values, d.month.values, SEED * 10 + 9)
    torch.save(m.state_dict(), f"{WORK}/final.pt"); print("final step finished", flush=True)


def step_test():
    t = splits.test2()                                                       # raises PermissionError unless ALLOW_TEST2=1
    m = Net().to(DEV).to(memory_format=torch.channels_last); m.load_state_dict(torch.load(f"{WORK}/final.pt"))
    np.savez_compressed(f"{WORK}/test_logits.npz", **{c: slice_logits(m, load_slices(c)) for c in t.case.values})
    print(f"wrote slice-level outputs for {len(t)} test patients (labels are not used here)", flush=True)


if __name__ == "__main__":
    {"cv": step_cv, "final": step_final, "test": step_test}[sys.argv[1]]()
