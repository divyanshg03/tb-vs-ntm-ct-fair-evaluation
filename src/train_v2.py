"""Image model of plan v2 (docs/PLAN_V2.md, components B/C/D): CNN on the 64x64 v2 grid tiles (patches_grid_ts2) of the DEV patients (splits.dev2()), GPU, AMP.
Same recipe as the v1 model (ImageNet init, 15 epochs, 200 tiles per patient and epoch, AdamW + OneCycle, tiles upsampled to 128 px), plus:
  WEIGHTS=month   month-matched patient weights w = n_month / (2 n_(class, month)) (component C, default);  WEIGHTS=global  global class weights as in v1 (component B)
  tile-level logits of every held-out patient are SAVED, so that other pooling rules (mean probability, mean of the top-k tiles = the machine-found most abnormal tiles, ...) can be
  compared afterwards without retraining.
Steps (each resumable):
  python train_v2.py cv       five inner folds of partition fold_s<PART> (default 0) -> output/v2_img/<tag>/oof_fold<k>.npz (tile logits) ; results via pool_eval()
  python train_v2.py final    one model on ALL dev patients -> output/v2_img/<tag>/final.pt
  python train_v2.py test     (needs ALLOW_TEST2=1) tile logits of the test patients with that final model -> output/v2_img/<tag>/test_logits.npz
env: ARCH (resnet18|densenet121), WEIGHTS, SEED, PART, EPOCHS (15), PER_CASE (200), SMOKE=1 (tiny run to check the plumbing)."""
import os, sys, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F, torchvision
from dotenv import load_dotenv
import splits
from eval_v2 import month_weights
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
OUT = os.environ["OUTPUT_DIR"]
ARCH = os.environ.get("ARCH", "resnet18"); WEIGHTS = os.environ.get("WEIGHTS", "month"); SEED = int(os.environ.get("SEED", 0)); PART = int(os.environ.get("PART", 0))
SMOKE = bool(os.environ.get("SMOKE"))
SUB = float(os.environ.get("SUBSAMPLE", 1))                          # <1: learning-curve diagnostic, train each fold on this fraction of its training patients (per class)
MODE = os.environ.get("MODE", "tile")                                 # tile = tile-level CNN (components B/C); mil = attention-MIL CNN (component H2b)
PILOT = os.environ.get("PILOT")                                       # PILOT=v1: the 279 v1-dev patients with the v1 tiles (planning only, same folds as the v1 image model)
TILEDIR = "patches_grid_ts" if PILOT == "v1" else "patches_grid_ts2"
EPOCHS = int(os.environ.get("EPOCHS", 1 if SMOKE else 15)); PER_CASE = int(os.environ.get("PER_CASE", 200))
TAG = f"{ARCH}_{WEIGHTS}_s{SEED}_p{PART}" + ("_mil" if MODE == "mil" else "") + (f"_sub{int(round(SUB * 100))}" if SUB < 1 else "") + ("_pilotv1" if PILOT == "v1" else "") + ("_smoke" if SMOKE else "")
WORK = f"{OUT}/v2_img/{TAG}"; os.makedirs(WORK, exist_ok=True)
DEV = torch.device("cuda")


class _Wrap(nn.Module):  # grayscale tile -> 3 channels (ImageNet norm), upsampled to 128 px for the pretrained nets
    def __init__(s, m):
        super().__init__(); s.m = m
        s.register_buffer("mu", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)); s.register_buffer("sd", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(s, x):
        x = F.interpolate(x, size=128, mode="bilinear", align_corners=False).expand(-1, 3, -1, -1)
        return s.m((x - s.mu) / s.sd).squeeze(1)


def make():
    if ARCH == "resnet18":
        m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1); m.fc = nn.Linear(512, 1)
    elif ARCH == "densenet121":
        m = torchvision.models.densenet121(weights=torchvision.models.DenseNet121_Weights.IMAGENET1K_V1); m.classifier = nn.Linear(1024, 1)
    else:
        raise SystemExit("ARCH must be resnet18 or densenet121")
    return _Wrap(m)


def load_tiles(cases):
    return [torch.from_numpy(np.load(f"{OUT}/{TILEDIR}/{c}.npz")["patches"]) for c in cases]      # uint8 [N,64,64] per patient, kept on CPU


def batch(tiles, train):
    x = tiles.to(DEV, non_blocking=True).float().div(255).unsqueeze(1)
    if train:
        if np.random.rand() < .5: x = x.flip(3)
        if np.random.rand() < .5: x = x.flip(2)
        x = (x * (1 + 0.1 * (torch.rand(len(x), 1, 1, 1, device=DEV) - .5)) + 0.05 * (torch.rand(len(x), 1, 1, 1, device=DEV) - .5)).clamp(0, 1)
    return x


@torch.no_grad()
def tile_logits(m, tiles):
    m.eval(); out = []
    for i in range(0, len(tiles), 512):
        with torch.autocast("cuda", torch.float16):
            out.append(m(batch(tiles[i:i + 512], False)).float().cpu())
    return torch.cat(out).numpy().astype(np.float16)


def patient_weights(y, month):
    if WEIGHTS == "month":
        w = month_weights(y, month)
    else:                                                                    # v1: NTM tiles weighted by #TB/#NTM
        w = np.where(y == 1, (1 - y).sum() / max(y.sum(), 1), 1.0)
    return (w / w.mean()).astype(np.float32)


def train(T, y, month, seed):
    w = torch.tensor(patient_weights(y, month), device=DEV)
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
            x = batch(torch.stack([T[c][k] for c, k in b]), True); yy = torch.tensor(y[b[:, 0]], dtype=torch.float32, device=DEV); wb = w[torch.from_numpy(b[:, 0]).to(DEV)]
            with torch.autocast("cuda", torch.float16):
                loss = (F.binary_cross_entropy_with_logits(m(x).float(), yy, reduction="none") * wb).mean()
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step(); tot += loss.item()
        print(f"   ep {ep+1}/{EPOCHS} loss {tot/spe:.3f} ({time.time()-t0:.0f}s)", flush=True)
    return m


class MIL(nn.Module):
    """Attention-MIL: tile encoder (ImageNet ResNet-18 / DenseNet-121) -> gated attention over the tiles of ONE patient (the bag) -> bag logit. The attention weights are the
    network's own 'lesion marks': which tiles carry the decision. The loss is on the patient (bag), so tiles without class-specific content are not forced to carry the label."""
    def __init__(s):
        super().__init__()
        if ARCH == "resnet18":
            m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1); m.fc = nn.Identity(); d = 512
        else:
            m = torchvision.models.densenet121(weights=torchvision.models.DenseNet121_Weights.IMAGENET1K_V1); m.classifier = nn.Identity(); d = 1024
        s.m = m; s.d = d
        s.register_buffer("mu", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)); s.register_buffer("sd", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        s.V = nn.Linear(d, 128); s.U = nn.Linear(d, 128); s.w = nn.Linear(128, 1); s.drop = nn.Dropout(0.25); s.head = nn.Linear(d, 1)

    def encode(s, x):
        x = F.interpolate(x, size=128, mode="bilinear", align_corners=False).expand(-1, 3, -1, -1)
        return s.m((x - s.mu) / s.sd)

    def pool(s, h):                                       # h [B,K,d] -> bag logit [B], attention [B,K]
        a = F.softmax(s.w(torch.tanh(s.V(h)) * torch.sigmoid(s.U(h))).squeeze(-1).float(), dim=1)
        z = (a.unsqueeze(-1) * h.float()).sum(1)
        return s.head(s.drop(z)).squeeze(1), a


def train_mil(T, y, month, seed, bag_tiles=48, bags_per_step=8):
    w = torch.tensor(patient_weights(y, month), device=DEV); n = len(T)
    rng = np.random.default_rng(seed); torch.manual_seed(seed); m = MIL().to(DEV).to(memory_format=torch.channels_last)
    enc = [p for k, p in m.named_parameters() if k.startswith("m.")]; rest = [p for k, p in m.named_parameters() if not k.startswith("m.")]
    opt = torch.optim.AdamW([{"params": enc, "lr": 1e-4}, {"params": rest, "lr": 1e-3}], weight_decay=1e-2)
    reps = max(PER_CASE // bag_tiles, 1); spe = int(np.ceil(n * reps / bags_per_step))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [3e-4, 3e-3], total_steps=EPOCHS * spe, pct_start=.2); scaler = torch.amp.GradScaler(); t0 = time.time()
    for ep in range(EPOCHS):
        m.train(); tot = 0; order = np.repeat(np.arange(n), reps); rng.shuffle(order)
        for s in range(spe):
            p = order[s * bags_per_step:(s + 1) * bags_per_step]
            if len(p) == 0: break
            x = batch(torch.stack([T[i][rng.integers(0, len(T[i]), bag_tiles)] for i in p]).flatten(0, 1), True)
            yy = torch.tensor(y[p], dtype=torch.float32, device=DEV); wb = w[torch.from_numpy(p).to(DEV)]
            with torch.autocast("cuda", torch.float16):
                h = m.encode(x)
            h = h.float().view(len(p), bag_tiles, -1)
            logit, _ = m.pool(h)
            loss = (F.binary_cross_entropy_with_logits(logit, yy, reduction="none") * wb).mean()
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step(); tot += loss.item()
        print(f"   ep {ep+1}/{EPOCHS} loss {tot/spe:.3f} ({time.time()-t0:.0f}s)", flush=True)
    return m


@torch.no_grad()
def predict_mil(m, tiles):
    """bag logit, attention weight per tile, instance logit per tile (head applied to the tile feature) - all tiles of the patient at once."""
    m.eval(); hs = []
    for i in range(0, len(tiles), 512):
        with torch.autocast("cuda", torch.float16):
            hs.append(m.encode(batch(tiles[i:i + 512], False)).float())
    h = torch.cat(hs)[None]; logit, a = m.pool(h)
    return float(logit[0]), a[0].cpu().numpy().astype(np.float16), m.head(h[0]).squeeze(1).cpu().numpy().astype(np.float16)


def dev_table():
    d = splits.dev() if PILOT == "v1" else splits.dev2()
    if SMOKE:
        d = pd.concat([d[d.y == c].sample(30, random_state=0) for c in (0, 1)]).reset_index(drop=True)
        d["month"] = d.month.where(d.groupby("month").y.transform("nunique") == 2, d.month.mode()[0])      # keep both classes in every month for the smoke test
    return d


def pool_scores(logits, how):
    """Patient score from tile logits: 'mean' = mean tile probability (v1); 'top25' = mean logit of the 25 % highest-scoring tiles; 'median' = median tile logit."""
    l = logits.astype(np.float32)
    if how == "mean": return float((1 / (1 + np.exp(-l))).mean())
    if how == "median": return float(np.median(l))
    if how.startswith("top"):
        k = max(int(np.ceil(len(l) * int(how[3:]) / 100)), 1); return float(np.sort(l)[-k:].mean())
    raise ValueError(how)


def step_cv():
    d = dev_table(); y = d.y.values; mo = d.month.values; fold = d[f"fold_s{PART}"].values
    print(f"{TAG}: dev patients {len(d)} (NTM {int(y.sum())}), weights={WEIGHTS}; loading tiles ...", flush=True)
    T = load_tiles(d.case); print(f"{sum(len(t) for t in T)} tiles, {EPOCHS} epochs, {PER_CASE} tiles/patient/epoch", flush=True)
    for k in range(5):
        f = f"{WORK}/oof_fold{k}.npz"
        if os.path.exists(f):
            print(f"fold {k}: done earlier", flush=True); continue
        te = np.flatnonzero(fold == k); tr = np.flatnonzero(fold != k)
        if SUB < 1:
            rs = np.random.default_rng(1000 + k); keep = []
            for c in (0, 1):
                idx = tr[y[tr] == c]; keep += list(rs.choice(idx, size=max(int(round(len(idx) * SUB)), 2), replace=False))
            tr = np.array(sorted(keep))
        print(f"fold {k}: train {len(tr)} / test {len(te)} patients", flush=True)
        if MODE == "mil":
            m = train_mil([T[i] for i in tr], y[tr], mo[tr], SEED * 10 + k); res = {}
            for i in te:
                b, a, tl = predict_mil(m, T[i]); c = d.case.values[i]; res[c + "|bag"] = np.float32(b); res[c + "|att"] = a; res[c + "|tl"] = tl
            np.savez_compressed(f + ".tmp.npz", **res); os.replace(f + ".tmp.npz", f)
        else:
            m = train([T[i] for i in tr], y[tr], mo[tr], SEED * 10 + k)
            np.savez_compressed(f + ".tmp.npz", **{d.case.values[i]: tile_logits(m, T[i]) for i in te}); os.replace(f + ".tmp.npz", f)
        del m; torch.cuda.empty_cache(); print(f"fold {k}: saved", flush=True)
    print("cv step finished", flush=True)


def step_final():
    d = dev_table()
    if os.path.exists(f"{WORK}/final.pt"):
        print("final model exists"); return
    T = load_tiles(d.case); m = (train_mil if MODE == "mil" else train)(T, d.y.values, d.month.values, SEED * 10 + 9)
    torch.save(m.state_dict(), f"{WORK}/final.pt"); print("final step finished", flush=True)


def step_test():
    t = splits.test2()                                                       # raises PermissionError unless ALLOW_TEST2=1
    m = (MIL() if MODE == "mil" else make()).to(DEV).to(memory_format=torch.channels_last); m.load_state_dict(torch.load(f"{WORK}/final.pt"))
    T = load_tiles(t.case)
    if MODE == "mil":
        res = {}
        for c, x in zip(t.case.values, T):
            b, a, tl = predict_mil(m, x); res[c + "|bag"] = np.float32(b); res[c + "|att"] = a; res[c + "|tl"] = tl
        np.savez_compressed(f"{WORK}/test_logits.npz", **res)
    else:
        np.savez_compressed(f"{WORK}/test_logits.npz", **{c: tile_logits(m, x) for c, x in zip(t.case.values, T)})
    print(f"wrote tile-level outputs for {len(t)} test patients (labels are not used here)", flush=True)


def load_oof_logits(tag=None):
    tag = tag or TAG; out = {}
    for k in range(5):
        z = np.load(f"{OUT}/v2_img/{tag}/oof_fold{k}.npz"); out.update({c: z[c] for c in z.files})
    return out


if __name__ == "__main__":
    {"cv": step_cv, "final": step_final, "test": step_test}[sys.argv[1]]()
