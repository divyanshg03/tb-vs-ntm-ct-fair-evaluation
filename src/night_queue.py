"""Overnight GPU queue of the plan-v2 addendum (2026-11-30). Sequential, every stage resumable, safe to restart. Dev patients only: no stage here touches the test.
Log: output/night_queue.log; scoreboard after every stage: output/night_eval.log. Usage: python night_queue.py [first_stage_number]"""
import os, sys, time, subprocess
SRC = os.path.dirname(os.path.abspath(__file__)); PY = sys.executable; OUT = os.path.join(os.path.dirname(SRC), "output"); LOG = f"{OUT}/night_queue.log"


def log(m):
    with open(LOG, "a", encoding="utf-8") as fh: fh.write(time.strftime("%Y-%m-%dT%H:%M:%S ") + m + "\n")


def run(args, logfile, env=None, tries=5):
    e = dict(os.environ); e.update(env or {})
    for t in range(tries):
        with open(logfile, "ab") as fh:
            fh.write(f"\n{time.strftime('%Y-%m-%dT%H:%M:%S')} start {' '.join(args)} {env or ''} (try {t + 1})\n".encode()); fh.flush()
            rc = subprocess.call([PY, "-u", "-W", "ignore", *args], cwd=SRC, stdout=fh, stderr=subprocess.STDOUT, env=e)
        if rc == 0: return 0
        log(f"{' '.join(args)} exited with code {rc}; retry in 30 s"); time.sleep(30)
    return rc


def folds_done(tag): return all(os.path.exists(f"{OUT}/v2_img/{tag}/oof_fold{k}.npz") for k in range(5))


def score(tag, rid):
    run(["pool_eval.py", tag, rid], f"{OUT}/night_eval.log", tries=1); run(["night_eval.py"], f"{OUT}/night_eval.log", tries=1); log(f"scored {rid} ({tag})")


def cv(script, tag, rid, logname, env):
    if not folds_done(tag): run([script, "cv"], f"{OUT}/{logname}", env=env)
    if folds_done(tag): score(tag, rid)
    else: log(f"{tag}: cv NOT complete")


def final(script, tag, logname, env):
    if not os.path.exists(f"{OUT}/v2_img/{tag}/final.pt"): run([script, "final"], f"{OUT}/{logname}", env=env)
    log(f"{tag}: final model {'saved' if os.path.exists(f'{OUT}/v2_img/{tag}/final.pt') else 'MISSING'}")


if __name__ == "__main__":
    first = int(sys.argv[1]) if len(sys.argv) > 1 else 0; log(f"night queue started at stage {first}")
    T = dict(ARCH="resnet18", WEIGHTS="month", PART="0")
    C0 = "resnet18_month_s0_p0"
    if first <= 0:                                                    # stage 0: component C, folds 3-4 (a launcher started at 22:44 is already running it)
        clog = f"{OUT}/train_v2_C.log"
        while not folds_done(C0) and time.time() - os.path.getmtime(clog) < 900: time.sleep(60)
        cv("train_v2.py", C0, "C", "train_v2_C.log", dict(T, SEED="0", MODE="tile"))
    if first <= 1: cv("train_slice.py", "slice25d_r18_month_s0_p0", "J", "train_slice_J.log", dict(SEED="0", PART="0"))
    if first <= 2: cv("train_v2.py", C0 + "_mil", "M", "train_v2_MIL.log", dict(T, SEED="0", MODE="mil"))
    if first <= 3: cv("train_slice.py", "slice25d_r18_month_s1_p0", "J1", "train_slice_J.log", dict(SEED="1", PART="0"))
    if first <= 4: cv("train_v2.py", "resnet18_month_s1_p0", "C1", "train_v2_C.log", dict(T, SEED="1", MODE="tile"))
    if first <= 5:
        final("train_slice.py", "slice25d_r18_month_s0_p0", "train_slice_J.log", dict(SEED="0", PART="0"))
        final("train_slice.py", "slice25d_r18_month_s1_p0", "train_slice_J.log", dict(SEED="1", PART="0"))
        final("train_v2.py", C0, "train_v2_C.log", dict(T, SEED="0", MODE="tile"))
        final("train_v2.py", "resnet18_month_s1_p0", "train_v2_C.log", dict(T, SEED="1", MODE="tile"))
        final("train_v2.py", C0 + "_mil", "train_v2_MIL.log", dict(T, SEED="0", MODE="mil"))
    log("night queue finished")
