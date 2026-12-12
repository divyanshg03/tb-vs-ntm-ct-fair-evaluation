import os, time, numpy as np, torch
from dotenv import load_dotenv
from volume import load_case
from seg_ts_fast import lobe_labels_ts
import fm_embed
if __name__ == "__main__":
    load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
    v, sp = load_case(f"{os.environ['DATA_ROOT']}/NTM/Case_001"); lob = lobe_labels_ts(v, sp)
    torch.cuda.empty_cache()
    for name in ("ctfm", "merlin"):
        torch.cuda.reset_peak_memory_stats(); t = time.time(); run = fm_embed.build(name); tl = time.time() - t
        t = time.time(); e = run(v, sp, lob); e2 = run(v, sp, lob)
        print(f"{name}: load {tl:.0f}s, embed {(time.time()-t)/2:.1f}s/case, keys {list(e)}, dim {e['global'].shape}, peak GPU {torch.cuda.max_memory_allocated()/1e9:.2f} GB, "
              f"repeatable {np.allclose(e['global'], e2['global'], atol=1e-2)}, finite {np.isfinite(e['global']).all()}", flush=True)
        del run; torch.cuda.empty_cache()
