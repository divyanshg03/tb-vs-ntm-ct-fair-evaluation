"""Patch-wise training. Every 64x64 grid tile is an independent training sample labelled with its PATIENT's class; folds are split
by patient (a patient's tiles are never in both train and test); a held-out patient's score = mean tile probability.
Usage: python train_patchwise.py resnet18 | densenet121 | custom   (env: EPOCHS, PER_CASE, FOLDS)"""
import os, sys, glob, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, torchvision
from dotenv import load_dotenv
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
OUT, DEV = os.environ["OUTPUT_DIR"], torch.device("cuda")
ARCH = sys.argv[1]
EPOCHS = int(os.environ.get("EPOCHS", 6 if ARCH != "custom" else 15))
PER_CASE = int(os.environ.get("PER_CASE", 200))   # tiles sampled per training patient per epoch (equal weight per patient)
FOLDS = int(os.environ.get("FOLDS", 5))
LIMIT = int(os.environ.get("LIMIT", 0))           # >0: only the first LIMIT cases (smoke test)
GRID = os.environ.get("GRID", "patches_grid")      # tile folder: patches_grid (classical mask) | patches_grid_ts (TotalSegmentator)
TAG = "" if GRID == "patches_grid" else "_" + GRID.replace("patches_grid_", "")
COHORT = os.environ.get("COHORT", "")             # optional case list (csv with 'case'), e.g. cohort_ge.csv; folds are re-made on it
if COHORT:
    TAG += "_" + COHORT.replace("cohort_", "").replace(".csv", "")
LESION = float(os.environ.get("LESION", 0))       # >0: keep only tiles with >= this automatic-lesion fraction (lesion_auto.py), at least 16 per patient
if LESION:
    TAG += "_lesion"
if os.environ.get("EARLY"):
    TAG += "_es"


class Custom(nn.Module):
    """Small CNN from scratch: 5 conv stages (2x conv-BN-ReLU + maxpool), 1->32->64->128->192->256 channels, GAP, dropout, 1 logit."""
    def __init__(s):
        super().__init__()
        ch, layers = [1, 32, 64, 128, 192, 256], []
        for a, b in zip(ch[:-1], ch[1:]):
            layers += [nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True),
                       nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True), nn.MaxPool2d(2)]
        s.f, s.head = nn.Sequential(*layers), nn.Sequential(nn.Dropout(0.3), nn.Linear(256, 1))

    def forward(s, x):
        return s.head(s.f(x).mean((2, 3))).squeeze(1)


def make():
    if ARCH == "custom":
        return Custom()
    if ARCH == "resnet18":
        m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1); m.fc = nn.Linear(512, 1)
    elif ARCH == "densenet121":
        m = torchvision.models.densenet121(weights=torchvision.models.DenseNet121_Weights.IMAGENET1K_V1); m.classifier = nn.Linear(1024, 1)
    else:
        raise SystemExit("arch must be resnet18 | densenet121 | custom")
    return _Wrap(m)


class _Wrap(nn.Module):  # grayscale tile -> 3 channels (ImageNet norm), upsampled to 128 px for the pretrained nets
    def __init__(s, m):
        super().__init__(); s.m = m
        s.register_buffer("mu", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)); s.register_buffer("sd", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(s, x):
        x = F.interpolate(x, size=128, mode="bilinear", align_corners=False).expand(-1, 3, -1, -1)
        return s.m((x - s.mu) / s.sd).squeeze(1)


files, T = [], []
KEEP = set(__import__("pandas").read_csv(f"{OUT}/{COHORT}").case) if COHORT else None
for f in sorted([f for f in glob.glob(f"{OUT}/{GRID}/*.npz") if not f.endswith(".tmp.npz") and (KEEP is None or os.path.basename(f)[:-4] in KEEP)]):
    try:
        T.append(torch.from_numpy(np.load(f)["patches"])); files.append(f)  # uint8 [N,64,64] per patient, kept on CPU
    except Exception:
        print("skipping unreadable (still being written?):", os.path.basename(f))
    if LIMIT and len(files) >= LIMIT:
        break
y = np.array([os.path.basename(f).startswith("NTM") for f in files], int)
if LESION:  # same tiles at train and test time: a patient's score is the mean over its lesion tiles
    for i, f in enumerate(files):
        fr = np.load(f"{OUT}/lesion_auto/{os.path.basename(f)}")["tile_frac"]
        sel = np.flatnonzero(fr >= LESION)
        if len(sel) < 16:
            sel = np.argsort(-fr)[:16]
        T[i] = T[i][torch.from_numpy(sel)]
    print(f"lesion tiles: median {int(np.median([len(t) for t in T]))} per patient (min {min(len(t) for t in T)})", flush=True)
print(f"{ARCH} [{GRID}]: {len(files)} patients (NTM {y.sum()}, TB {(1-y).sum()}), {sum(len(t) for t in T)} tiles, {EPOCHS} epochs, {PER_CASE} tiles/patient/epoch", flush=True)


def batch(tiles, train):
    x = tiles.to(DEV, non_blocking=True).float().div(255).unsqueeze(1)
    if train:
        if np.random.rand() < .5: x = x.flip(3)
        if np.random.rand() < .5: x = x.flip(2)
        x = (x * (1 + 0.1 * (torch.rand(len(x), 1, 1, 1, device=DEV) - .5)) + 0.05 * (torch.rand(len(x), 1, 1, 1, device=DEV) - .5)).clamp(0, 1)
    return x


@torch.no_grad()
def predict(m, tiles):
    m.eval(); out = []
    for i in range(0, len(tiles), 512):
        with torch.autocast("cuda", torch.float16):
            out.append(m(batch(tiles[i:i + 512], False)).float().cpu())
    return torch.cat(out)


# uneven classes (e.g. all GE scans: 243 NTM / 835 TB): weight NTM tiles by #TB/#NTM so both classes count equally
PW = torch.tensor(float((1 - y).sum() / max(y.sum(), 1)), device=DEV)
print(f"pos_weight (NTM) = {PW.item():.2f}", flush=True)
rng = np.random.default_rng(0); t0 = time.time()
case_p, tile_auc = np.full(len(y), np.nan), []
tile_true, tile_pred = [], []
EARLY = int(os.environ.get("EARLY", 0))            # >0: early stopping with this patience; best epoch chosen on an inner validation split
for fold, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(T, y)):
    if fold >= FOLDS: break
    if EARLY:  # 15% of this fold's TRAINING patients become the validation set; test patients are never used to choose the epoch
        from sklearn.model_selection import train_test_split
        tr, va = train_test_split(tr, test_size=0.15, stratify=y[tr], random_state=fold)
    torch.manual_seed(fold); m = make().to(DEV).to(memory_format=torch.channels_last)
    pre = ARCH != "custom"
    opt = torch.optim.AdamW(m.parameters(), 1e-4 if pre else 1e-3, weight_decay=1e-2 if pre else 1e-3)
    spe = int(np.ceil(len(tr) * PER_CASE / 128)); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4 if pre else 3e-3, total_steps=EPOCHS * spe, pct_start=.2)
    scaler = torch.amp.GradScaler()
    best, best_ep, best_state, bad = -1.0, 0, None, 0
    for ep in range(EPOCHS):
        m.train(); tot = 0
        idx = np.concatenate([np.stack([np.full(PER_CASE, i), rng.integers(0, len(T[i]), PER_CASE)], 1) for i in tr]); rng.shuffle(idx)
        for s in range(spe):
            b = idx[s * 128:(s + 1) * 128]
            if len(b) == 0: break
            x = batch(torch.stack([T[c][k] for c, k in b]), True); yy = torch.tensor(y[b[:, 0]], dtype=torch.float32, device=DEV)
            with torch.autocast("cuda", torch.float16):
                loss = F.binary_cross_entropy_with_logits(m(x).float(), yy, pos_weight=PW)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step(); tot += loss.item()
        msg = f"fold {fold} ep {ep+1}/{EPOCHS} loss {tot/spe:.3f}"
        if EARLY:
            pv = np.array([torch.sigmoid(predict(m, T[i])).mean().item() for i in va]); va_auc = roc_auc_score(y[va], pv)
            pt = np.array([torch.sigmoid(predict(m, T[i])).mean().item() for i in te])  # diagnostic only, never used for selection
            msg += f"  val AUC {va_auc:.3f}  [diag test AUC {roc_auc_score(y[te], pt):.3f}]"
            if va_auc > best:
                best, best_ep, bad = va_auc, ep + 1, 0
                best_state = {k: v.detach().clone() for k, v in m.state_dict().items()}
            else:
                bad += 1
        print(f"{msg} ({time.time()-t0:.0f}s)", flush=True)
        if EARLY and bad >= EARLY:
            break
    if EARLY:
        m.load_state_dict(best_state)
        print(f"fold {fold}: early stopping chose epoch {best_ep} (val AUC {best:.3f})", flush=True)
    for i in te:                                                       # patient score = mean tile probability
        lg = predict(m, T[i]); case_p[i] = torch.sigmoid(lg).mean().item()
        tile_true.append(np.full(len(lg), y[i])); tile_pred.append(lg.numpy())
    mask = np.zeros(len(y), bool); mask[te] = True
    print(f"fold {fold}: patient AUC {roc_auc_score(y[te], case_p[te]):.3f}", flush=True)
    del m, opt; torch.cuda.empty_cache()
ok = ~np.isnan(case_p)
tt, tp = np.concatenate(tile_true), np.concatenate(tile_pred)
print(f"RESULT {ARCH}: patient-level AUC={roc_auc_score(y[ok], case_p[ok]):.3f}  bal.acc={balanced_accuracy_score(y[ok], case_p[ok] > .5):.3f}  | tile-level AUC={roc_auc_score(tt, tp):.3f}  ({time.time()-t0:.0f}s)")
np.save(f"{OUT}/patchwise_{ARCH}{TAG}_case_p.npy", case_p)
np.save(f"{OUT}/patchwise_{ARCH}{TAG}_cases.npy", np.array([os.path.basename(f)[:-4] for f in files]))
