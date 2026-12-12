"""Image model for the FINAL evaluation: ResNet-18 on 64x64 lung tiles, trained on DEV patients only (frozen split, splits.dev()).
Same recipe as train_patchwise.py (ImageNet init, 15 epochs, 200 tiles per patient per epoch, AdamW + OneCycle, AMP, TotalSegmentator tiles, NTM weighted by #TB/#NTM,
patient score = mean tile probability), but: never sees a locked-test patient while training, and uses the frozen folds.
Two separate steps so that the locked test is touched exactly once, at the very end:
  python final_image.py dev    5 inner folds (partition fold_s0) -> out-of-fold scores for every dev patient (results/oof/DEV-image-resnet18.csv),
                               then ONE model on all dev patients (output/final_image/resnet18_dev_final.pt). Resumable per fold. Uses the GPU: on CPU one
                               training would take most of a day (ResNet-18 at 128 px, ~840k tile passes), so this is the one job that is impractical on CPU.
  python final_image.py test   (needs ALLOW_LOCKED_TEST=1) loads that model and writes scores for the locked-test patients (results/final/image_resnet18_test.csv).
env: EPOCHS (15), PER_CASE (200), SMOKE=1 (tiny run to check the plumbing; writes to output/final_image_smoke)."""
import os, sys, time, glob
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F, torchvision
from dotenv import load_dotenv
from sklearn.metrics import roc_auc_score
import splits
from evalkit import strat_auc, strat_auc_ci
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
OUT = os.environ["OUTPUT_DIR"]; RES = os.path.join(os.path.dirname(__file__), "..", "results")
SMOKE = bool(os.environ.get("SMOKE"))
EPOCHS = int(os.environ.get("EPOCHS", 1 if SMOKE else 15)); PER_CASE = int(os.environ.get("PER_CASE", 200)); GRID = "patches_grid_ts"
WORK = f"{OUT}/final_image{'_smoke' if SMOKE else ''}"; os.makedirs(WORK, exist_ok=True); os.makedirs(f"{RES}/oof", exist_ok=True); os.makedirs(f"{RES}/final", exist_ok=True)
DEV = torch.device("cuda")


class _Wrap(nn.Module):  # grayscale tile -> 3 channels (ImageNet norm), upsampled to 128 px for the pretrained net
    def __init__(s, m):
        super().__init__(); s.m = m
        s.register_buffer("mu", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)); s.register_buffer("sd", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(s, x):
        x = F.interpolate(x, size=128, mode="bilinear", align_corners=False).expand(-1, 3, -1, -1)
        return s.m((x - s.mu) / s.sd).squeeze(1)


def make():
    m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1); m.fc = nn.Linear(512, 1)
    return _Wrap(m)


def load_tiles(cases):
    return [torch.from_numpy(np.load(f"{OUT}/{GRID}/{c}.npz")["patches"]) for c in cases]      # uint8 [N,64,64] per patient, kept on CPU


def batch(tiles, train):
    x = tiles.to(DEV, non_blocking=True).float().div(255).unsqueeze(1)
    if train:
        if np.random.rand() < .5: x = x.flip(3)
        if np.random.rand() < .5: x = x.flip(2)
        x = (x * (1 + 0.1 * (torch.rand(len(x), 1, 1, 1, device=DEV) - .5)) + 0.05 * (torch.rand(len(x), 1, 1, 1, device=DEV) - .5)).clamp(0, 1)
    return x


@torch.no_grad()
def patient_score(m, tiles):
    m.eval(); out = []
    for i in range(0, len(tiles), 512):
        with torch.autocast("cuda", torch.float16):
            out.append(m(batch(tiles[i:i + 512], False)).float().cpu())
    return torch.sigmoid(torch.cat(out)).mean().item()                                          # patient score = mean tile probability


def train(T, y, seed):
    """Train on the list of patient tile tensors T (labels y) and return the model."""
    pw = torch.tensor(float((1 - y).sum() / max(y.sum(), 1)), device=DEV)
    rng = np.random.default_rng(seed); torch.manual_seed(seed); m = make().to(DEV).to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(m.parameters(), 1e-4, weight_decay=1e-2)
    spe = int(np.ceil(len(T) * PER_CASE / 128)); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=EPOCHS * spe, pct_start=.2)
    scaler = torch.amp.GradScaler(); t0 = time.time()
    for ep in range(EPOCHS):
        m.train(); tot = 0
        idx = np.concatenate([np.stack([np.full(PER_CASE, i), rng.integers(0, len(T[i]), PER_CASE)], 1) for i in range(len(T))]); rng.shuffle(idx)
        for s in range(spe):
            b = idx[s * 128:(s + 1) * 128]
            if len(b) == 0: break
            x = batch(torch.stack([T[c][k] for c, k in b]), True); yy = torch.tensor(y[b[:, 0]], dtype=torch.float32, device=DEV)
            with torch.autocast("cuda", torch.float16):
                loss = F.binary_cross_entropy_with_logits(m(x).float(), yy, pos_weight=pw)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step(); tot += loss.item()
        print(f"   ep {ep+1}/{EPOCHS} loss {tot/spe:.3f} ({time.time()-t0:.0f}s)", flush=True)
    return m


def step_dev():
    d = splits.dev()
    if SMOKE:
        d = pd.concat([d[d.y == c].sample(24, random_state=0) for c in (0, 1)]).reset_index(drop=True)
    y = d.y.values; fold = d["fold_s0"].values
    print(f"dev patients {len(d)} (NTM {int(y.sum())}, TB {int((1-y).sum())}); loading tiles ...", flush=True)
    T = load_tiles(d.case); print(f"{sum(len(t) for t in T)} tiles, {EPOCHS} epochs, {PER_CASE} tiles/patient/epoch", flush=True)
    oof = np.full(len(d), np.nan)
    for k in range(5):
        f = f"{WORK}/oof_fold{k}.csv"
        te = np.flatnonzero(fold == k); tr = np.flatnonzero(fold != k)
        if os.path.exists(f):
            r = pd.read_csv(f); oof[te] = r.set_index("case").loc[d.case.values[te], "p"].values; print(f"fold {k}: done earlier", flush=True); continue
        print(f"fold {k}: train {len(tr)} / test {len(te)} patients", flush=True)
        m = train([T[i] for i in tr], y[tr], seed=k)
        oof[te] = [patient_score(m, T[i]) for i in te]
        pd.DataFrame({"case": d.case.values[te], "p": oof[te]}).to_csv(f, index=False)
        print(f"fold {k}: pooled AUC {roc_auc_score(y[te], oof[te]):.3f}", flush=True)
        del m; torch.cuda.empty_cache()
    r = pd.DataFrame({"case": d.case, "y": y, "month": d.month, "p": oof})
    r.to_csv(f"{RES}/oof/DEV-image-resnet18{'-smoke' if SMOKE else ''}.csv", index=False)
    a, lo, hi = strat_auc_ci(y, oof, d.month.values, 1000)
    print(f"DEV out-of-fold image model: pooled AUC {roc_auc_score(y, oof):.3f} | within-month AUC {a:.3f} [{lo:.3f}, {hi:.3f}]", flush=True)
    if not os.path.exists(f"{WORK}/resnet18_dev_final.pt"):
        print("final model on ALL dev patients ...", flush=True)
        m = train(T, y, seed=100); torch.save(m.state_dict(), f"{WORK}/resnet18_dev_final.pt")
    print("dev step finished", flush=True)


def step_test():
    t = splits.locked_test()                         # raises PermissionError unless ALLOW_LOCKED_TEST=1
    m = make().to(DEV).to(memory_format=torch.channels_last); m.load_state_dict(torch.load(f"{WORK}/resnet18_dev_final.pt"))
    T = load_tiles(t.case)
    p = [patient_score(m, x) for x in T]
    pd.DataFrame({"case": t.case, "y": t.y, "month": t.month, "p": p}).to_csv(f"{RES}/final/image_resnet18_test{'-smoke' if SMOKE else ''}.csv", index=False)
    print(f"wrote scores for {len(t)} locked-test patients (labels are not used here)", flush=True)


if __name__ == "__main__":
    {"dev": step_dev, "test": step_test}[sys.argv[1]]()
