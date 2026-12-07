"""Build the training data for the variant config.py selects, start to end.

    python -m process.build_training_data           # run every stage
    python -m process.build_training_data --dry     # say what would be written

config.DAS_GEOMETRY and config.DAS_RECEIVERS pick the variant; its files carry
config.VARIANT in their names, so other variants on disk are left alone.  The
stages, in order:

    1. process/line_static.py       raw -> line, both domains: shots projected
                                     onto the line, the per-trace shift on the
                                     chosen DAS coordinates, 20-300 Hz, 2000 ms
    2. process/decimate_receiver.py  line -> deci, 12:1 to 3 m (DAS_RECEIVERS
                                     "deci" only; "full" keeps every channel)
    3. process/rms_normalize.py      -> norm, mute, one RMS scalar per domain
    4. process/logenv_process.py     -> log, rg_train, rg_infer: the envelope
                                     gain, sorted receiver gathers

Each stage is run through its own main() with its settings block overridden
here - no previews, no figures, every output and sidecar written - so the
scripts' own defaults, which are set for looking at things, stay as they are.

Then train with the matching config, on a machine with NCCL:

    python -m train.train_pohang_shore_cut pohang_shore_das_str_cut_inverted_full.yaml

Reads das_data_raw.npy (551 x 3500 x 3175, 24 GB) and str_data_raw.npy.  With
DAS_RECEIVERS "full" it writes about 58 GB of DAS arrays (line, norm, log at
14 GB each, rg_infer 12.6 GB, rg_train 1.3 GB) and well under 1 GB of
streamer ones.
"""

import os
import sys
import time

import numpy as np

import config as C
from utils.data import get_project_root

# Receivers per block when transposing to receiver-major.  Every block is one
# strided pass over the 14 GB shot-major log array, so with 3175 receivers the
# default of 64 would read it 50 times; 512 reads it 7 times and holds
# 551 x 2000 x 512 x 4 B = 2.3 GB.
RG_BLOCK_FULL = 512


def resolve(path):
    return path if os.path.isabs(path) else os.path.join(get_project_root(), path)


def outputs():
    out = [("line", t) for t in ("str", "das")]
    if C.DAS_RECEIVERS == "deci":
        out.append(("deci", "das"))
    out += [("norm", t) for t in ("das", "str")]
    out += [("log", "das"), ("log", "str"), ("rg_train", "das"),
            ("rg_infer", "das"), ("rg_train", "str")]
    return [(C.ARRAYS[t][s], t, s) for s, t in out]


def report():
    print(f"variant {C.VARIANT or '(original)'}: DAS_GEOMETRY "
          f"{C.DAS_GEOMETRY!r}, DAS_RECEIVERS {C.DAS_RECEIVERS!r}")
    if C.DAS_GEOMETRY == "inverted":
        print(f"  DAS coordinates from {C.DAS_INVERTED_XY}")
    print(f"  normalisation reads DAS `{C.DAS_RG_STAGE}`, receiver sidecar "
          f"{C.META['das_rec']}")
    print(f"  DAS gain smooth_sigma {C.LOG_SCALE_PARAMS['das']['smooth_sigma']}")
    print("  writes:")
    for rel, tag, stage in outputs():
        flag = "exists, will be overwritten" if os.path.isfile(resolve(rel)) else "new"
        print(f"    {tag} {stage:9s} {rel}  ({flag})")
    for raw in (C.ARRAYS["das"]["raw"], C.ARRAYS["str"]["raw"],
                C.META["das_raw"], C.META["das_geom"]):
        if not os.path.isfile(resolve(raw)):
            raise SystemExit(f"input missing: {raw}")


def stage(name, fn):
    print(f"\n{'#' * 78}\n# {name}\n{'#' * 78}", flush=True)
    t0 = time.time()
    fn()
    print(f"# {name}: {time.time() - t0:.0f} s", flush=True)


def run_line_static():
    import process.line_static as LS
    LS.DOMAINS = ("str", "das")
    LS.INPUT_STAGE = "raw"
    LS.WRITE_ALL, LS.PREVIEW, LS.SHOW, LS.SAVE_DIR = True, False, False, None
    LS.main()


def run_decimate():
    import process.decimate_receiver as DR
    DR.WRITE_ALL, DR.SHOW, DR.SAVE_DIR, DR.PREVIEW_SHOTS = True, False, None, ()
    DR.main()


def run_normalize():
    import process.rms_normalize as RN
    RN.APPLY_MUTE, RN.WRITE_ALL, RN.WRITE_META = True, True, True
    RN.PREVIEW, RN.SHOW, RN.SAVE_DIR = False, False, None
    RN.main()


def run_logenv():
    import process.logenv_process as LE
    LE.DOMAINS = ("das", "str")
    LE.INPUT_STAGE = "norm"
    LE.JOBS = tuple((t, C.ARRAYS[t][LE.INPUT_STAGE]) for t in LE.DOMAINS)
    LE.WRITE_ALL, LE.WRITE_META, LE.SORT_WRITTEN = True, True, True
    LE.PREVIEW, LE.SHOW, LE.SAVE_DIR = False, False, None
    if C.DAS_RECEIVERS == "full":
        LE.RG_BLOCK = RG_BLOCK_FULL
    LE.main()


def check():
    """Shapes of what the training reads, and the shared aperture."""
    print("\ntraining arrays:")
    for tag, st in (("das", "rg_train"), ("das", "rg_infer"), ("str", "rg_train")):
        p = resolve(C.ARRAYS[tag][st])
        a = np.load(p, mmap_mode="r")
        print(f"  {tag} {st:8s} {a.shape}  {os.path.basename(p)}")


def main():
    report()
    if "--dry" in sys.argv:
        return
    stage("1. line static", run_line_static)
    if C.DAS_RECEIVERS == "deci":
        stage("2. receiver decimation", run_decimate)
    stage("3. mute + RMS normalisation", run_normalize)
    stage("4. log-envelope gain, receiver gathers", run_logenv)
    check()


if __name__ == "__main__":
    main()
