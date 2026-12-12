"""~500M-parameter, 64-layer pre-LN transformer trained FROM SCRATCH as a MIL classifier over a case's patch features.
Same task/splits as classifier 2 (attention MIL): bag of patch embeddings -> TB vs NTM. Memory plan for 8 GB:
fp32 weights (2 GB) + fp32 grads (2 GB) + Adafactor (factored, ~no state), bf16 autocast, activation checkpointing."""
import os, glob, sys, time, math
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from dotenv import load_dotenv
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
OUT, DEV = os.environ["OUTPUT_DIR"], torch.device("cuda"); SET = os.environ.get("SET", "")
D, HEADS, LAYERS, FF = 800, 10, 66, 3200


class Block(nn.Module):
    def __init__(s):
        super().__init__()
        s.n1, s.n2 = nn.LayerNorm(D), nn.LayerNorm(D)
        s.qkv, s.o = nn.Linear(D, 3 * D), nn.Linear(D, D)
        s.up, s.down = nn.Linear(D, FF), nn.Linear(FF, D)

    def forward(s, x):
        B, T, _ = x.shape
        q, k, v = s.qkv(s.n1(x)).view(B, T, 3, HEADS, D // HEADS).permute(2, 0, 3, 1, 4)
        x = x + s.o(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, T, D))
        return x + s.down(F.gelu(s.up(s.n2(x))))


class BigMIL(nn.Module):
    def __init__(s):
        super().__init__()
        s.inp = nn.Sequential(nn.LayerNorm(2048), nn.Linear(2048, D))
        s.cls = nn.Parameter(torch.zeros(1, 1, D))
        s.blocks = nn.ModuleList(Block() for _ in range(LAYERS))
        s.norm, s.head = nn.LayerNorm(D), nn.Linear(D, 1)
        for b in s.blocks:  # small residual branches so a 66-layer stack starts near identity
            for l in (b.o, b.down):
                nn.init.normal_(l.weight, std=0.02 / math.sqrt(2 * LAYERS)); nn.init.zeros_(l.bias)

    def forward(s, x):  # x [B, T, 2048]
        h = torch.cat([s.cls.expand(len(x), -1, -1), s.inp(x)], 1)
        for b in s.blocks:
            h = checkpoint(b, h, use_reentrant=False) if s.training else b(h)
        return s.head(s.norm(h[:, 0])).squeeze(-1)


def n_params():
    return sum(p.numel() for p in BigMIL().parameters())


if __name__ == "__main__":
    if sys.argv[1:] == ["count"]:
        print(f"{n_params()/1e6:.1f}M params, {LAYERS} blocks"); sys.exit()
    EPOCHS, TOK = int(os.environ.get("EPOCHS", 25)), 256
    files = sorted(glob.glob(f"{OUT}/features{SET}/*.npy"))
    y = np.array([os.path.basename(f).startswith("NTM") for f in files], int)
    X = [torch.from_numpy(np.load(f).astype(np.float32).reshape(-1, 2048)) for f in files]
    print(f"{n_params()/1e6:.1f}M params, {LAYERS} blocks, {len(files)} cases", flush=True)
    seed = 0
    prob = np.zeros(len(y)); t0 = time.time()
    for fold, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y)):
        torch.manual_seed(fold)
        m = BigMIL().to(DEV)
        opt = torch.optim.Adafactor(m.parameters(), lr=1e-4, weight_decay=1e-2)
        BS = 8
        spe = math.ceil(len(tr) / BS); steps = EPOCHS * spe
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-4, total_steps=steps, pct_start=.1, cycle_momentum=False)
        rng = np.random.default_rng(fold)
        for ep in range(EPOCHS):
            m.train(); tot = 0
            order = rng.permutation(tr)
            for j in range(0, len(order), BS):
                idx = order[j:j + BS]
                x = torch.stack([X[i][rng.choice(len(X[i]), TOK, replace=False)] for i in idx]).to(DEV)
                with torch.autocast("cuda", torch.bfloat16):
                    loss = F.binary_cross_entropy_with_logits(m(x).float(), torch.tensor(y[idx], dtype=torch.float32, device=DEV))
                opt.zero_grad(set_to_none=True); loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); sched.step(); tot += loss.item() * len(idx)
            if ep % 5 == 4 or ep == EPOCHS - 1:
                print(f"fold {fold} ep {ep+1} train loss {tot/len(tr):.3f} ({time.time()-t0:.0f}s)", flush=True)
        m.eval()
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
            prob[te] = [torch.sigmoid(m(X[i][torch.randperm(len(X[i]))[:640]].unsqueeze(0).to(DEV)).float()).item() for i in te]
        print(f"fold {fold} AUC {roc_auc_score(y[te], prob[te]):.3f}", flush=True)
        del m, opt; torch.cuda.empty_cache()
    print(f"BigMIL 5-fold (seed 0): AUC={roc_auc_score(y, prob):.3f}  bal.acc={balanced_accuracy_score(y, prob > .5):.3f}")
