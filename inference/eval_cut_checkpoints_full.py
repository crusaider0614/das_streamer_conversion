"""Score every saved CUT checkpoint, so the metrics can be read against epoch.

    checkpoint/<TAG>_010, _020, ...  ->  a table, and metrics_<TAG>_<STAGE>.csv

This is inference/eval_cut_checkpoints.py for the full-channel data
(config.DAS_RECEIVERS "full", 0.25 m channels, 3175 receivers).  The metrics,
the post-processing and the table are the same code; what differs is which
DAS receivers are scored and how they are paired with the streamer.

Receivers
---------
The DAS line is read as one array, rg_train and rg_infer stacked back into
receiver order, and STAGE picks receivers out of it:

    "train"   every channel inside the streamer aperture - the whole training
              set, 286 channels at 0.25 m.
    "outer"   channels outside the aperture on an OUTER_SPACING_M grid (3 m,
              about one channel in twelve), the out-of-sample check at the
              receiver spacing the 264-receiver results were scored at.
    "both"    the two together.

Adjacent 0.25 m channels are nearly the same trace, so scoring every outside
channel would cost twelve times as much and tell little more; the inside is
kept whole because that is exactly what training saw.

Pairing
-------
The old script paired receiver k of rg_train with row k of the streamer,
which held only while both had 24 rows.  Here each streamer receiver is
paired with the DAS channel nearest to it - the streamer positions were
taken from DAS channels, so the distance is zero - and metric 1 is measured
on those 24 channels whatever STAGE is.  The `n pair` column says so.

The rest of this header is the original's and its counts (264, 24, 240)
describe the decimated data; the definitions still hold.

Five metrics, chosen because the usual ones do not apply here.  The two
instruments are co-located and share the shot geometry, so the data IS paired -
but the waveform correlation between matched traces is 0.015.  Anything that
compares samples to the streamer as a target (PSNR, MSE, SSIM) therefore scores
a faithful translation and a lazy one about the same.  What follows compares
distributions and positions instead.

  0  Frechet distance between the patches of G(A) and the patches of real B.
     A distribution distance, so it does not need the pairing at all.  Two
     of them, over the same tiles, because they fail in different ways:

     0a  FD, over 30 hand-designed seismic features - 24 log band powers
         across 20-300 Hz and 6 log envelope quantiles.  This is the one to
         steer by.  Every dimension means something, so a change can be
         traced to the dimension that moved, and a 30 x 30 covariance is
         properly determined by a thousand patches.
             das vs str  5.4 far, 10.8 near, floor 0.03
         on the full 264 receivers against the dense reference.
         It is also gameable: phase-randomised streamer against streamer
         scores 0.03, i.e. at the floor, because none of the 30 features
         sees phase.  Read it with metric 5 and the envelope correlation,
         never alone.  And it moves with the sample count like the FID does
         - 35.0 at n=100, 25.7 at n=200, 25.1 at n=209 - so the equal-n rule
         below covers both.
     0b  FID, the usual InceptionV3 one, which is what the wider GAN
         literature reports.  The caveats are in module/fid.py: Inception
         has never seen seismic and the 2048 x 2048 covariance is estimated
         from a few thousand patches, so the value is biased and only
         comparable against the A and str rows of the same run, never
         against a published image FID.

  1  envelope correlation, corr(env(G(A)), env(B)) on the matched receiver
     Phase-insensitive, so the waveform change the translation is supposed to
     make does not penalise it, and it uses the pairing that does exist.
     Measured on whole traces: over a short window the matched and mismatched
     cases are indistinguishable (0.148 against 0.100), because what carries
     the pairing is the long-range trend.
         before translation  0.44        shuffled-shot control  0.02
     Needs a streamer counterpart, so it is measured only on the 24
     receivers that have one - the `n pair` column - whatever STAGE is.

  2  instantaneous frequency, median over the envelope's top quartile
     The clearest measured difference between the instruments, and the thing
     the user wants the translation to move.
         das  85.4 Hz        str  112.1 Hz

  3  spectral centroid, median over traces
     The same story as 2 for a tenth of the cost, so it is the one to watch
     per epoch.
         das  98.3 Hz        str  132.1 Hz

  5  local 2-D envelope lag between G(A) and its own input A
     Did events move?  Envelopes rather than waveforms, so a legitimate change
     of waveform leaves the lag alone and only a real displacement shows.
     Validated by shifting a gather a known (7 ms, 3 traces): recovered exactly,
     peak correlation 0.93.

     Reported as the tail, not the middle.  The medians of dt and dx read 0.0
     in every run that was not already broken, and they had to: the lag is a
     whole number of samples and traces, so half the sub-windows would have to
     move before a median leaves zero, and a run with 1 % of its windows past
     2 ms still printed 0.0.  So:

         p99|dt|   the 99th percentile of |dt| in ms.  Target 0.  It sees a
                   tail once that tail is bigger than 1 % and not before:
                   with exactly 1 % of sub-windows at 10 ms it interpolates
                   across the boundary and reads 0.1, where |dt|<=2 reads
                   99.00 % and says plainly what happened.  Read the two
                   together - the share says how much of the record moved,
                   the percentile says how far.
         dx=0      the share of sub-windows with no trace-axis shift at all.
                   There is no mechanism that should move anything sideways,
                   so this is the control and the target is 100 %.  A band
                   like the one below would not suit it - dx is searched over
                   +-4 traces, so "within 2" would pass half the range.
         |dt|<=2   the share inside 2 ms, which is 40 degrees of phase at the
                   110 Hz the streamer sits at.  Target 100 %.
         peak      the correlation at the chosen lag, median over sub-windows.
                   Not a score - 1.000 would mean the envelope did not change
                   at all.  It says how much the translation moved, and it is
                   what says whether the lag above is a real peak or noise.

     Both shares print to two decimals: the difference between 100.00 and
     99.43 is the whole signal, and at zero decimals they look the same.

The table opens with two rows that are not checkpoints:

    A      the input, put through the identical code path with the generator
           replaced by the identity - so every metric, not only the three
           that used to have a "before" printed, is measured on the same
           windows by the same estimator.  Metric 5 is then A against A and
           must come out (0, 0) at peak 1.000; if it does not, the lag
           machinery is broken and the G(A) rows mean nothing.
    str    the target.  Metrics 1 and 5 are undefined against itself, and
           its FD and FID are the floor - the streamer shuffled and split in
           half.

Every G(A) row is read between those two.

Metric 0's two sides are sampled differently on purpose.  The streamer is the
reference and the same one for every row, so it is tiled finely - stride
FID_STRIDE_REF, well inside the patch - and used whole: 3382 far tiles where
the non-overlapping grid gives 839.  A and G(A) stay on the non-overlapping
grid and are capped at FID_MAX_SAMPLES, because they are re-tiled for every
checkpoint and that is the cost that multiplies.  The two sides do not have
to match each other; what has to hold is that every row uses the same count
against the same reference, since the only comparison metric 0 supports is
down a column.  Each bin has its own count, and a bin that cannot reach
FID_MIN_SAMPLES reports nan.  The near and far numbers are not comparable
with each other and are not meant to be.

Metric 4, shot-axis semblance, was dropped: both domains sit at the incoherent
floor (das 0.1087, str 0.1018, floor 1/9 = 0.1111) because the sorted shot axis
interleaves four passes at an uneven 3.33 m median spacing.  It cannot measure
a change in noise here.

The two offset bins
-------------------
Every metric above is offset dependent - instantaneous frequency alone runs
83.8 -> 138.4 Hz across the offset range - so each is reported twice, split at
OFFSET_SPLIT_M.  The split is not a round number and is not written down:
it is read from the geometry as the smallest source-receiver distance
anywhere in the streamer data, 184.0648 m.  It is smallest because the
streamer sits at 1240-1312 m along the line while the shots run -1059..+1056
m - the array is off the end of the sail line, so no shot ever passes over
it.  Rounding it to 184.1 leaves that one trace on the near side of its own
boundary, which was enough to put a window, and 12 tiles, into a bin that has
to be empty.

    near   < 184.06 m    DAS only.  There is no streamer trace at this offset
                         anywhere in the survey, so the near bin has no
                         reference of its own: metric 0 compares it against
                         the streamer's far patches and metric 1 does not
                         exist.  Read it as an extrapolation check - the
                         model was never shown what a streamer looks like
                         here - not as a score.  With 87 m of water this is
                         also the only bin that contains the moveout apex.
    far   >= 184.06 m    The band both instruments cover, filled continuously
                         (largest gap between consecutive traces 3.18 m) up to
                         2371 m.

Which bin holds what, by trace:

                    near        far
    das all 264    10.91 %    89.09 %
    das rg_train    0.00 %   100.00 %
    das rg_infer   11.99 %    88.01 %
    str               0        100 %

All 264 receivers, and what that mixes
--------------------------------------
STAGE = "all" stacks the two arrays back into receiver order - rg_train at
12..35, rg_infer either side - because that is the line the model is actually
run on by inference/translate_das.py, and because it is the only setting where
the near bin has anything in it.  rg_train alone is 100 % far: those 24
receivers sit inside the streamer array and inherit its geometry exactly.

Two things come with that.  The 24 trained-on receivers are 9.1 % of the 264,
so the far bin mixes in-sample with out-of-sample; set STAGE to one array or
the other to separate them.  And metric 1 needs a streamer counterpart, which
only those 24 have, so it is measured on them while the rest of the row covers
all 264 - the table prints both counts, `n` and `n pair`.

The normalisation is pinned to rg_train's clip and `value_range` for every
receiver.  rg_infer's own divisor is 3.1104 against rg_train's 3.2716, 5 %
apart, and the generator only ever saw the second.  translate_das.py pins it
the same way, so these numbers describe the file that script writes.

It is 264 x 4 = 1056 generator passes per checkpoint, eleven times what
rg_train alone costs.  EVAL_RECEIVERS thins that when a run is only being
sanity-checked.

Two things worth knowing before reading the numbers
---------------------------------------------------
The windows are CROP_SIZE wide on purpose.  The generator's FPA bottleneck
begins with AdaptiveAvgPool2d(1) and every DecodeBlock's CBAM pools globally,
so the model sees statistics over whatever extent it is given.  Scoring on the
full 551-shot gather would hand it an extent it never saw in training.

And there is no held-out set on the streamer side: training uses all 24
receivers of `rg_train`, so metric 1 is in-sample however STAGE is set.  The
other 240 DAS receivers were never trained against - there is nothing to train
against there - so the rest of the table is out-of-sample for 90.9 % of its
traces.  EVAL_RECEIVERS exists so a few of the 24 can be held out of the next
training run and scored here instead.

Edit the settings block below, then run from the repository root:

    python -m inference.eval_cut_checkpoints_full
"""

import os
import re

import numpy as np
import torch

import config as C
import process.shot_geometry as G
import utils.mute as MU
import inference.translate_das as TR
from inference.translate_das import MUTE_PAD_MS, BandPass, Gain, remute
from module.dataset_pohang_shore import PohangShoreDataset
from module.fid import (InceptionNetwork, calculate_activation_statistics,
                        calculate_frechet_distance)
from network.pohang_shore_network_aniso import get_gen_model
from utils.data import get_project_root
from utils.process import envelope_1d

# ---------------------------------------------------------------- settings --

# Checkpoint tag, and which epochs to score.  None scans the directory for
# every `<TAG>_<digits>` it holds and sorts them.
TAG = "pohang_shore_das_str_cut_inverted_full"
EPOCHS = None

# The earliest epoch to score, applied after EPOCHS.  None scores every
# checkpoint there is, which is what this did before the setting existed, and
# 0 is the same thing.  A number skips anything earlier - for picking up where
# a scored run left off, or for dropping the early epochs of a long one, at
# roughly two minutes of generator and metrics per checkpoint.
FROM_EPOCH = None

# Which DAS receivers to score - see "Receivers" in the header.  "train" is
# every channel inside the streamer aperture (the training set), "outer" the
# channels outside it on an OUTER_SPACING_M grid, "both" the two together.
# "train" measures metrics 2 and 3 over the same aperture as the streamer row
# they are read against; "both" is the only setting with a near bin.
STAGE = "both"

# Grid spacing of the "outer" receivers along the line, in metres.  The grid
# is anchored on the first streamer-paired channel and each grid point takes
# its nearest channel, so it continues the streamer's own ~3 m spacing.
OUTER_SPACING_M = 3.0

# The window each metric is measured on.  Match the training CROP_SIZE - see
# the note about global pooling above.
CROP = (2000, 128)

# Receivers to score, indices into the list STAGE selects (not channel
# numbers).  None uses all of them.
EVAL_RECEIVERS = None

# Shot windows per receiver, evenly spaced across the 551 sorted shots.
N_WINDOWS = 4

# The offset the bins split at, in metres.  None takes the streamer's own
# minimum offset from the geometry, which is the definition the split is
# meant to have - see the header.  Do not hard-code a rounded copy of it: the
# sidecar holds float32, its minimum is 184.0648, and 184.1 puts that one
# trace on the near side of a boundary it defines.  That single trace drags a
# whole window, and 12 tiles, into a bin that should be empty.
OFFSET_SPLIT_M = None
BINS = ("near", "far")

# A bin with fewer tiles than this gets nan for metric 0 rather than a number.
# Both Frechet distances grow as the sample count falls - measured, FD is
# 25.1 at n=209 and 35.0 at n=100 on the same data - so a handful of patches
# produces a large, confident and meaningless value.
FID_MIN_SAMPLES = 64

# Metric 5: the sub-window the local lag is measured on, and how far the
# search looks.  +-16 ms and +-4 shots is generous for a displacement that
# should be zero.
LAG_WINDOW = (256, 64)
LAG_SEARCH = (16, 4)

# Off skips metric 5, which then prints nan.  It does not depend on the
# streamer, so a sweep that only needs metrics 2 and 3 can leave it to an
# earlier run on the same checkpoints.
USE_LAG = False

# Metric 2: instantaneous frequency is only defined where there is amplitude,
# so it is taken over the envelope's top quartile.
IF_QUANTILE = 0.75
IF_RANGE = (5.0, 450.0)

DT_S = 1.0e-3

# Put the mute back on G(A) before scoring it, exactly as
# inference/translate_das.py does when it writes the file - same function,
# same pad, imported rather than copied so the two cannot drift apart.  The
# generator ends in tanh and fills the muted window with low-level texture;
# the streamer it is scored against has hard zeros there, and leaving the
# difference in would show up in every metric as something the model got
# wrong when it is really something the file format decides.  On the A and
# str rows it is a no-op - their muted samples are already zero.
REMUTE = True

# Score G(A) after translate_das.py's post-processing rather than raw: the
# streamer gain off, the POST_FILTER_PARAMS band-pass, the mute, the gain back
# on - the chain that writes the translated file's log channel.  The gain
# code and the filter parameters are imported from translate_das.py, so a
# change of corners there is a change here, and the table describes the file.
#
# eval runs on receiver-gather windows and translate_das post-processes shot
# gathers, which is the same thing for the streamer parameters: the envelope
# is along time, smooth_sigma (5, 0) never mixes traces, and the front pad
# pins the minimum the gain subtracts.  Measured on 128 traces of iden_3
# ep 80, processed as one receiver window and again inside their 128 shot
# gathers: identical, to the last bit, in both domains.
#
# Every setting of the chain is read from translate_das.py at run time, not
# copied: POST_LOG_TAG, POST_FILTER_PARAMS, POST_MUTE, INV_ITERATIONS,
# INV_INIT, GAIN_ON_GPU and GAIN_PAD_FRONT.  Change them there.
#
# On, it replaces REMUTE - the chain mutes - and it touches G(A) only: the A
# row carries the DAS gain, not the streamer's, and both inputs are already
# band-passed and muted.  About 0.23 s a window on the GPU at 50 iterations,
# some eight minutes a checkpoint.  Tables scored with it off - every one
# before this setting existed - are not comparable with tables scored with it
# on.
POST_PROCESS = True

# Metric 0.  The CROP windows are cut into tiles of this size, because
# Inception takes a roughly square image and a 2000 x 128 gather resized to
# 299 x 299 would be flattened 16:1 along time.  A tile that is mostly mute
# carries no information and would only pull every set towards the same
# all-zero mode, so FID_MIN_LIVE drops those.  Both 0a and 0b read the same
# tiles.
# Off as in the original's frequency sweep; turn on for a full run.  Tiles
# from neighbouring 0.25 m channels are nearly the same patch, so on
# "train" the count overstates how much independent data a bin holds.
USE_FD = False
USE_FID = False
FID_PATCH = (128, 128)
FID_MIN_LIVE = 0.7

# Metric 0a.  The feature vector: log power in FD_BANDS equal bands across
# FD_BAND_HZ, then the log envelope at FD_PCTL.  30 numbers, so a 30 x 30
# covariance from a thousand patches is comfortably determined - which is the
# whole reason this exists next to the FID.
FD_BANDS = 24
FD_BAND_HZ = (20.0, 300.0)
FD_PCTL = (25, 50, 75, 90, 95, 99)
FD_FLOOR = 1e-12

# The two sides of metric 0 are sampled differently on purpose.
#
# The streamer is the reference and the same one for every row, so the more
# of it the better: it is tiled at FID_STRIDE_REF, finer than the patch, and
# all of it is used.  Overlapping tiles are worth less each - measured, the
# floor at a matched n=403 goes 1.279 -> 1.425 -> 1.588 as the stride falls
# 128 -> 64 -> 32 - but there are so many more of them that the net is a
# large gain: 1.279 at 403 tiles against 0.359 at 5946.  The streamer only
# has 24 receivers and that is what caps the reference otherwise.
#
# A and G(A) stay on the non-overlapping grid.  They are re-tiled for every
# checkpoint, so their cost is the one that multiplies, and the comparison
# that matters runs DOWN a column - epoch against epoch - where what has to
# hold is that every row uses the same count against the same reference, not
# that the two sides match each other.
FID_STRIDE_REF = (32, 32)
FID_REF_MAX = None          # None uses every reference tile
FID_MAX_SAMPLES = 1024      # the A / G(A) side, per bin
FID_BATCH = 32
FID_SEED = 71138602

# Write metrics_<TAG>.csv next to the checkpoints.  A falsy value skips it.
CSV_DIR = "checkpoint"

# Which GPU.  "cuda" on its own means cuda:0, which on a shared box is
# whichever card came first and probably not the one this job was given - the
# training config names GPUS [4, 5, 6, 7] and the older test script hard-codes
# cuda:9.  So the index is written out.  None runs on the CPU, which works
# but is slow: the FID's Inception dominates everything there.
GPU = 8
DEVICE = (f"cuda:{GPU}" if GPU is not None and torch.cuda.is_available()
          else "cpu")

# ---------------------------------------------------------------------------


def resolve(path):
    return path if os.path.isabs(path) else os.path.join(get_project_root(), path)


def find_checkpoints():
    d = resolve("checkpoint")
    if EPOCHS is not None:
        out = [(e, os.path.join(d, f"{TAG}_{e:03d}")) for e in EPOCHS]
    else:
        pat = re.compile(re.escape(TAG) + r"_(\d+)$")
        out = []
        for name in os.listdir(d):
            m = pat.match(name)
            if m:
                out.append((int(m.group(1)), os.path.join(d, name)))
    if FROM_EPOCH is not None:
        out = [e for e in out if e[0] >= FROM_EPOCH]
    return sorted(out)


def gen_channels(state):
    """Read GEN_CHANNELS off the checkpoint rather than trusting the config.

    The config in the repository and the one a run was launched with drift
    apart; the stem conv's output width is the truth.
    """
    for k in ("conv.0.weight", "conv.0.conv.parametrizations.weight.original"):
        if k in state:
            return int(state[k].shape[0])
    raise SystemExit(f"cannot read GEN_CHANNELS from the checkpoint; keys "
                     f"start with {sorted(state)[:4]}")


def build_generator(state):
    from yacs.config import CfgNode
    ch = gen_channels(state)
    CF = CfgNode({"MODEL": CfgNode({
        "A_CHANNELS": 1, "B_CHANNELS": 1, "GEN_CHANNELS": ch,
        "GEN_NORM": True, "GEN_SPEC": False, "GEN_CBAM": True})})
    g = get_gen_model(CF, True)
    g.load_state_dict(state)
    return g.to(DEVICE).eval(), ch


# ---------------------------------------------------------------- geometry --


def shared_split(rec_xy):
    """Receiver indices inside / outside the streamer's aperture.

    The same rule as process/logenv_process.shared_receivers - by position,
    not by index range - so the two agree if the decimation stride changes.
    """
    s = np.load(resolve(C.META["str_line"]))
    a_rec = (rec_xy - s["line_centroid"]) @ s["line_direction"]
    a_str = (s["receiver_xy"] - s["line_centroid"]) @ s["line_direction"]
    lo, hi = a_str.min(), a_str.max()
    inside = np.flatnonzero((a_rec >= lo) & (a_rec <= hi))
    outside = np.flatnonzero((a_rec < lo) | (a_rec > hi))
    return inside, outside


def streamer_pairs(rec_xy):
    """{DAS receiver index: streamer row}, by position.

    Each streamer receiver takes the DAS channel nearest to it.  The streamer
    positions were taken from DAS channels, so the distance is zero here; it
    is returned so a run on other geometry shows how far apart the pairs are.
    """
    s = np.load(resolve(C.META["str_line"]))
    d = np.linalg.norm(rec_xy[None, :, :] - s["receiver_xy"][:, None, :],
                       axis=2)
    ch = d.argmin(axis=1)
    if len(np.unique(ch)) != len(ch):
        raise SystemExit(f"two streamer receivers share a DAS channel: {ch}")
    return {int(c): i for i, c in enumerate(ch)}, float(d.min(axis=1).max())


def select_receivers(stage, rec_xy, pairs):
    """Whole-line receiver indices STAGE scores, ascending.

    "outer" is a grid of OUTER_SPACING_M along the line, anchored on the
    channel paired with streamer row 0, each grid point taking its nearest
    channel outside the aperture.
    """
    inside, outside = shared_split(rec_xy)
    if stage == "train":
        return inside
    s = np.load(resolve(C.META["str_line"]))
    a = (rec_xy - s["line_centroid"]) @ s["line_direction"]
    anchor = a[next(c for c, i in pairs.items() if i == 0)]
    sp = OUTER_SPACING_M
    # grid points on the cable only, so neither end snaps a point lying
    # past the last channel onto it
    n = np.arange(np.ceil((a.min() - anchor) / sp),
                  np.floor((a.max() - anchor) / sp) + 1)
    pts = anchor + sp * n
    near = np.abs(a[None, :] - pts[:, None])
    ch = near.argmin(axis=1)
    ok = near[np.arange(len(pts)), ch] <= 0.5 * sp
    outer = np.intersect1d(np.unique(ch[ok]), outside)
    if stage == "outer":
        return outer
    return np.union1d(inside, outer)


def offsets(stage):
    """(n_receiver, n_shot) offsets on the same axes as the rg arrays.

    Two reorderings have to be undone.  The sidecars are written at the
    `line` / `deci` stage, which is shot-major and in RECORDING order, while
    logenv_process sorts the shots along the line and transposes to
    receiver-major; and its sort comes from process.shot_geometry, on the DAS
    source positions, for both domains - so the streamer offsets are put in
    that same order rather than in the one str_data_line_meta carries.
    """
    order = np.asarray(G.sorted_order()["orig_idx"], dtype=int)
    if stage == "str":
        off = np.load(resolve(C.META["str_line"]))["offset_projected_m"]
        return off[order].T.astype(np.float64)

    z = np.load(resolve(C.META["das_rec"]))
    off = z["offset_m"][order].T.astype(np.float64)
    if stage == "all":
        return off
    inside, outside = shared_split(z["receiver_xy"])
    keep = inside if stage == "rg_train" else outside
    return off[keep]


def mute_rows(stage):
    """(n_receiver, n_shot) mute boundary in ms, on the rg arrays' axes.

    The deci sidecar's, which is the boundary the input was muted with, put
    in sorted shot order and split by stage the same way `offsets` is.
    """
    order = np.asarray(G.sorted_order()["orig_idx"], dtype=int)
    z = np.load(resolve(C.META["das_rec"]))
    t = z["mute_boundary_ms"][order].T.astype(np.float64)
    if stage == "all":
        return t
    inside, outside = shared_split(z["receiver_xy"])
    return t[inside if stage == "rg_train" else outside]


class Post:
    """translate_das.py's post-processing, on one normalised G(A) window.

    Step for step what translate_das.post_process does to a shot gather, with
    translate_das's own settings, applied to the traces of a receiver window
    instead - see POST_PROCESS for why that is the same thing.
    """

    def __init__(self, stage, value_range):
        self.vr = value_range
        on_gpu = TR.GAIN_ON_GPU and DEVICE.startswith("cuda")
        self.gain = Gain(C.LOG_SCALE_PARAMS[TR.POST_LOG_TAG],
                         DEVICE if on_gpu else None)
        self.band = (None if TR.POST_FILTER_PARAMS is None
                     else BandPass(TR.POST_FILTER_PARAMS, CROP[0], DT_S))
        self.t = mute_rows(stage) if TR.POST_MUTE else None

        # INV_INIT "das": translate_das's cached starting gain, which is on
        # the whole line's receiver axis, so the stage's rows map back to it
        self.init = None
        if TR.INV_INIT == "das":
            self.full = stage_receivers(stage)
            n_shot = len(G.sorted_order()["orig_idx"])
            n_recv = len(np.load(resolve(C.META["das_rec"]))["receiver_xy"])
            self.init = TR.init_gain(self.gain, n_shot, CROP[0], n_recv)
        elif TR.INV_INIT is not None:
            raise SystemExit(f"translate_das.INV_INIT {TR.INV_INIT!r} is not "
                             f"'das' or None")

    def describe(self):
        return (f"{TR.POST_LOG_TAG} gain off ({TR.INV_ITERATIONS} iterations,"
                f" start {TR.INV_INIT or 'scale 1'}, on "
                f"{self.gain.dev or 'cpu'}) -> "
                + (f"band-pass {TR.POST_FILTER_PARAMS}"
                   if self.band is not None else "no filter")
                + (" -> mute" if self.t is not None else "")
                + " -> gain on")

    def __call__(self, fake, k, x0):
        nx = fake.shape[1]
        init = (None if self.init is None else
                np.asarray(self.init[x0:x0 + nx, :, self.full[k]],
                           dtype=np.float64).T)
        # back to the streamer's log amplitude, where the gain is defined
        g = self.gain.invert(fake * self.vr, init)
        if self.band is not None:
            g = self.band(g)
        if self.t is not None:
            g = g * MU.weights(self.t[k, x0:x0 + nx], g.shape[0],
                               DT_S * 1000.0)
        return self.gain.apply(g) / self.vr


def stage_receivers(stage):
    """Whole-line receiver index of each row of the stage's arrays."""
    rec = np.load(resolve(C.META["das_rec"]))["receiver_xy"]
    if stage == "all":
        return np.arange(len(rec))
    inside, outside = shared_split(rec)
    return inside if stage == "rg_train" else outside


def which_bin(offset):
    """0 near, 1 far.  Array in, array out."""
    return (np.asarray(offset) >= OFFSET_SPLIT_M).astype(int)


# ------------------------------------------------------------- the windows --


class Stack:
    """(264, n_samp, n_shot) view over the two DAS arrays, by receiver index.

    Indexed [k, t_slice, x_slice] like one memmap would be, so nothing
    downstream has to know the receivers arrive in two files.
    """

    def __init__(self, arrays, owner, row):
        self.arrays, self.owner, self.row = arrays, owner, row

    def __getitem__(self, key):
        k, rest = key[0], tuple(key[1:])
        return self.arrays[self.owner[k]][(self.row[k],) + rest]


class Gathers:
    """The DAS side, with the normalisation pinned to what training used.

    The clip percentiles and `value_range` are rg_train's for every receiver.
    Each array's own would differ - 3.2716 against rg_infer's 3.1104, 5 %
    apart - and feeding the generator a differently scaled version of the
    same instrument is a scaling it never saw.  inference/translate_das.py
    pins them the same way, so the scores describe the file that script
    writes.
    """

    def __init__(self, stage):
        if stage not in ("train", "outer", "both"):
            raise SystemExit(f"STAGE {stage!r} is not one of train / outer / "
                             f"both")
        train = PohangShoreDataset(is_das=True, crop_size=None,
                                   total_length=1, stage="rg_train")
        self.lower_clip = train.lower_clip
        self.upper_clip = train.upper_clip
        self.value_range = train.value_range

        # always the whole line, indexed by receiver; STAGE only picks rows
        rec = np.load(resolve(C.META["das_rec"]))["receiver_xy"]
        inside, outside = shared_split(rec)

        # receiver index -> row of the streamer array, by position
        self.b_row, self.pair_dist = streamer_pairs(rec)
        self.recv = select_receivers(stage, rec, self.b_row)
        self.n_inside = int(np.isin(self.recv, inside).sum())

        # rg_infer only when an outside receiver is scored, so "train" runs
        # without the 12.7 GB file.  A bare memmap: PohangShoreDataset would
        # read all of it into memory for a clip that is never used - the
        # normalisation is pinned to rg_train's
        infer = None
        if self.n_inside < len(self.recv):
            infer = np.load(resolve(C.ARRAYS["das"]["rg_infer"]),
                            mmap_mode="r")
        arrays = [train.data, infer]
        if (len(inside) != arrays[0].shape[0]
                or (infer is not None and len(outside) != infer.shape[0])):
            raise SystemExit(f"split gives {len(inside)}/{len(outside)}, the "
                             f"arrays have {arrays[0].shape[0]}/"
                             f"{'-' if infer is None else infer.shape[0]}")
        n = len(rec)
        owner, row = np.empty(n, int), np.empty(n, int)
        owner[inside], row[inside] = 0, np.arange(len(inside))
        owner[outside], row[outside] = 1, np.arange(len(outside))
        self.data = Stack(arrays, owner, row)

        self.n_data = n
        self.n_samp, self.n_shot = arrays[0].shape[1], arrays[0].shape[2]


def take(ds, k, t0, x0, nt, nx):
    """One window, normalised exactly as the dataset would."""
    p = np.array(ds.data[k, t0:t0 + nt, x0:x0 + nx], dtype=np.float32)
    np.clip(p, ds.lower_clip, ds.upper_clip, out=p)
    return p / ds.value_range


def window_starts(n_shot, nx):
    if N_WINDOWS <= 1:
        return [0]
    return list(np.linspace(0, n_shot - nx, N_WINDOWS).round().astype(int))


# ----------------------------------------------------------------- metrics --


def env(x):
    return envelope_1d(np.ascontiguousarray(x, dtype=np.float32)).astype(np.float64)


def corr(a, b):
    a = a - a.mean()
    b = b - b.mean()
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float((a * b).sum() / d) if d > 0 else 0.0


def envelope_corr(x, y):
    """Metric 1, one value per trace - a whole-gather correlation would be
    dominated by the loud traces, and a per-trace value is what the offset
    split needs.  nan where either side is dead."""
    ex, ey = env(x), env(y)
    out = np.full(x.shape[1], np.nan)
    live = (np.abs(x).max(0) > 0) & (np.abs(y).max(0) > 0)
    for j in np.flatnonzero(live):
        out[j] = corr(ex[:, j], ey[:, j])
    return out


def analytic(x):
    """Same convention as utils.process.hilbert_1d: along time, per trace."""
    n = x.shape[0]
    h = np.zeros(n)
    h[0] = 1.0
    if n % 2 == 0:
        h[n // 2] = 1.0
        h[1:n // 2] = 2.0
    else:
        h[1:(n + 1) // 2] = 2.0
    return np.fft.ifft(np.fft.fft(x, axis=0) * h[:, None], axis=0)


def inst_freq(x):
    """Metric 2, one median per trace.

    Phase is only meaningful where the envelope is, so the weakest three
    quarters of each trace are dropped.  Per trace rather than pooled over
    the window: the offset bin is a property of the trace, and it also stops
    the loudest traces contributing more samples than the rest.
    """
    a = analytic(x)
    e = np.abs(a)
    d = np.diff(np.angle(a), axis=0)
    d = np.remainder(d + np.pi, 2 * np.pi) - np.pi
    f = d / (2 * np.pi * DT_S)
    w = e[1:]
    out = np.full(x.shape[1], np.nan)
    for j in range(x.shape[1]):
        wj, fj = w[:, j], f[:, j]
        live = wj > 0
        if not live.any():
            continue
        thr = np.quantile(wj[live], IF_QUANTILE)
        keep = (wj > thr) & (fj > IF_RANGE[0]) & (fj < IF_RANGE[1])
        if keep.any():
            out[j] = np.median(fj[keep])
    return out


def spectral_centroid(x):
    """Metric 3, one value per trace."""
    f = np.fft.rfftfreq(x.shape[0], DT_S)
    P = np.abs(np.fft.rfft(x, axis=0)) ** 2
    s = P.sum(0)
    out = np.full(x.shape[1], np.nan)
    live = s > 0
    out[live] = (P[:, live] * f[:, None]).sum(0) / s[live]
    return out


def lag2d(a, b):
    """Metric 5.  (dt, dx) that brings `a` onto `b`, plus the peak value."""
    A, B = env(a), env(b)
    A = A - A.mean()
    B = B - B.mean()
    na, nb = np.linalg.norm(A), np.linalg.norm(B)
    if na == 0 or nb == 0:
        return np.nan, np.nan, 0.0
    n = [1 << int(np.ceil(np.log2(2 * s))) for s in A.shape]
    Cc = np.fft.irfft2(np.fft.rfft2(A, n) * np.conj(np.fft.rfft2(B, n)), n)
    Cc /= na * nb
    mt, mx = LAG_SEARCH
    Cc = np.roll(Cc, (mt, mx), (0, 1))[:2 * mt + 1, :2 * mx + 1]
    i, j = np.unravel_index(np.argmax(Cc), Cc.shape)
    return i - mt, j - mx, float(Cc.max())


def lag_over(fake, real, off):
    """Metric 5 across sub-windows of one translated gather.

    Returns (values, bin) - a sub-window spans LAG_WINDOW[1] shots and so a
    range of offsets, and it is binned by the smallest of them: the near bin
    is defined by what it contains (the apex), not by its average.
    """
    nt, nx = LAG_WINDOW
    out, bins = [], []
    for t0 in range(0, fake.shape[0] - nt + 1, nt):
        for x0 in range(0, fake.shape[1] - nx + 1, nx):
            a = fake[t0:t0 + nt, x0:x0 + nx]
            b = real[t0:t0 + nt, x0:x0 + nx]
            if np.count_nonzero(b) < 0.5 * b.size:
                continue          # mostly mute: nothing to line up
            out.append(lag2d(a, b))
            bins.append(int(which_bin(off[x0:x0 + nx].min())))
    return (np.array(out) if out else np.empty((0, 3)),
            np.array(bins, dtype=int))


# --------------------------------------------------------------- metric 0 --


def tiles(gather, off, live_from=None, stride=None, even=False):
    """Non-overlapping FID_PATCH tiles of one window, mute ones dropped.

    `live_from` is the gather liveness is judged on, when that is not the
    gather being tiled.  G(A) ends in tanh and is essentially never exactly
    zero, so judged on itself it would keep the tiles that sit inside the
    mute while the real-B set drops them - two sets tiled by different rules.
    Passing the input A keeps the selection geometric.

    Binned like the lag sub-windows, by the tile's smallest offset.

    `stride` defaults to the patch size, which tiles without overlap.  The
    reference set passes something finer; see FID_STRIDE_REF.

    `even` drops the last tile of a bin when the count is odd, so one window
    contributes the same number to each side of a split.
    """
    nt, nx = FID_PATCH
    st, sx = FID_PATCH if stride is None else stride
    mask = gather if live_from is None else live_from
    out = [[], []]
    for t0 in range(0, gather.shape[0] - nt + 1, st):
        for x0 in range(0, gather.shape[1] - nx + 1, sx):
            m = mask[t0:t0 + nt, x0:x0 + nx]
            if np.count_nonzero(m) >= FID_MIN_LIVE * m.size:
                b = int(which_bin(off[x0:x0 + nx].min()))
                out[b].append(np.asarray(gather[t0:t0 + nt, x0:x0 + nx],
                                         dtype=np.float32))
    if even:
        for b in (0, 1):
            if len(out[b]) % 2:
                out[b].pop()
    return out


def subsample(patches, n, seed=FID_SEED):
    """The same n for every set, drawn the same way - see FID_MAX_SAMPLES."""
    patches = np.asarray(patches, dtype=np.float32)
    if n is None or len(patches) <= n:
        return patches
    rng = np.random.default_rng(seed)
    return patches[np.sort(rng.choice(len(patches), n, replace=False))]


def fd_features(patches):
    """(n, 30) seismic features: log band powers, then log envelope quantiles.

    Deliberately hand-designed rather than learned.  Every dimension is a
    quantity that means something here - where the energy sits in frequency,
    and how the amplitude distribution is shaped - so an FD that moves can be
    traced to a dimension that moved, which is not true of an Inception
    activation.  And 30 x 30 is estimated properly from a thousand patches,
    where 2048 x 2048 is not.
    """
    x = np.asarray(patches, dtype=np.float64)
    if x.ndim == 2:
        x = x[None]
    n, nt, _ = x.shape
    f = np.fft.rfftfreq(nt, DT_S)
    P = (np.abs(np.fft.rfft(x, axis=1)) ** 2).mean(axis=2)     # (n, nf)
    edges = np.linspace(FD_BAND_HZ[0], FD_BAND_HZ[1], FD_BANDS + 1)
    band = np.empty((n, FD_BANDS))
    for i in range(FD_BANDS):
        m = (f >= edges[i]) & (f < edges[i + 1])
        if not m.any():                      # band narrower than the bin
            m = np.array([int(np.argmin(np.abs(f - 0.5 * (edges[i]
                                                          + edges[i + 1]))))])
        band[:, i] = P[:, m].mean(axis=1)
    e = np.stack([env(p).ravel() for p in x])                  # (n, nt*nx)
    pct = np.percentile(e, FD_PCTL, axis=1).T                  # (n, 6)
    return np.log10(np.concatenate([band, pct], axis=1) + FD_FLOOR)


def fd_stats(patches, n):
    f = fd_features(subsample(patches, n))
    return f.mean(axis=0), np.cov(f, rowvar=False)


def checker_halves(patches, parity):
    """Two halves of the reference set, coloured like a checkerboard.

    The colour belongs to a whole input window: (receiver + window) mod 2, so
    a receiver's four windows go A B A B and the next receiver's go B A B A.
    That settles the three things a floor must not contain.

      nothing systematic   Each half holds two of every receiver's four
                           windows, and a whole window at a time, so both
                           halves span every receiver, every time and every
                           offset.  Splitting inside a window instead put the
                           shallowest rows - which survive the live filter in
                           only one window - entirely on one side, and that
                           cost 0.87 on the FD against 0.11, and about 7 of
                           the FID's 19.5.
      no shared samples    The windows do not overlap (starts 0, 141, 282,
                           423, width 128), and a window is never split, so
                           no tile of one half overlaps a tile of the other -
                           which is what lets the reference be tiled densely
                           at all.
      no near-duplicates   Colours alternate with the receiver as well, but a
                           whole window at a time, so a tile's neighbours
                           within its own window stay with it.  Assigning
                           individual tiles by receiver put every tile's
                           3 m neighbour on the other side and drove the FD
                           floor to 0.011, which is not a floor but a
                           measure of how alike adjacent nodes are.

    The halves are trimmed to the same length, because the live filter does
    not leave every window with the same number of tiles.
    """
    p = np.asarray(patches, dtype=np.float32)
    q = np.asarray(parity, dtype=int)
    if len(q) != len(p):
        raise SystemExit(f"{len(p)} patches but {len(q)} parity labels")
    a, b = p[q == 0], p[q == 1]
    m = min(len(a), len(b))
    return a[:m], b[:m]


def fd_floor(patches, parity):
    """As fid_floor, for metric 0a."""
    a, b = checker_halves(patches, parity)
    if len(a) < FID_MIN_SAMPLES:
        return np.nan, len(a)
    return calculate_frechet_distance(*fd_stats(a, None),
                                      *fd_stats(b, None)), len(a)


def fid_stats(patches, n, network):
    return calculate_activation_statistics(
        subsample(patches, n)[:, None], FID_BATCH, DEVICE, network)


def fid_floor(patches, parity, network):
    """str against str, split in half: what a perfect translation would score.

    It is not zero.  Two halves of the same distribution differ by sampling
    alone, and at this sample count against a 2048 x 2048 covariance that
    difference is large - which is exactly why the raw FID cannot be read
    without it.

    Returns (value, n_per_half).  Each half is about half the reference, so
    n_per_half is larger than the count the G(A) rows are measured with and
    the floor is correspondingly optimistic - it is the distance this
    reference can reach against itself, not the distance a row of the table
    could reach.  Read n_per_half with it.
    """
    a, b = checker_halves(patches, parity)
    if len(a) < FID_MIN_SAMPLES:
        return np.nan, len(a)
    mu1, s1 = calculate_activation_statistics(a[:, None], FID_BATCH,
                                              DEVICE, network)
    mu2, s2 = calculate_activation_statistics(b[:, None], FID_BATCH,
                                              DEVICE, network)
    return calculate_frechet_distance(mu1, s1, mu2, s2), len(a)


# ------------------------------------------------------------- aggregation --


def nanmed(v):
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    return float(np.median(v)) if v.size else np.nan


def nanavg(v):
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    return float(np.mean(v)) if v.size else np.nan


def nanquant(v, q):
    """The q-th quantile of |v|, which is where the tail of a lag lives."""
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    return float(np.quantile(np.abs(v), q)) if v.size else np.nan


def nanfrac(v, pred):
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    return float(np.mean(pred(v))) if v.size else np.nan


class Split:
    """Per-trace (or per-sub-window) values kept apart by offset bin."""

    def __init__(self):
        self.v = [[], []]

    def add(self, values, bins):
        values = np.asarray(values, dtype=float).ravel()
        bins = np.asarray(bins, dtype=int).ravel()
        for b in (0, 1):
            m = bins == b
            if m.any():
                self.v[b].append(values[m])

    def get(self, b):
        return np.concatenate(self.v[b]) if self.v[b] else np.array([])

    def n(self, b):
        return int(self.get(b).size)


# ------------------------------------------------------------------- stage --


def identity(a):
    """The `transform` that makes `score` measure the input itself."""
    return a.astype(np.float64)


def translator(gen):
    def f(a):
        t = torch.from_numpy(a)[None, None].float().to(DEVICE)
        with torch.no_grad():
            return gen(t).cpu().numpy()[0, 0].astype(np.float64)
    return f


def reference_str(B_ds, off_b, recv, starts):
    """Metrics 2 and 3 on the streamer, per bin, and its tiles for the FID.

    The streamer is the target, so these are what the G(A) columns are
    supposed to move towards.  Metrics 0, 1 and 5 have no meaning against
    itself - 1 and 5 would be exactly 1 and (0, 0), and 0 is the floor,
    which fid_floor reports separately.

    The tiles are cut at FID_STRIDE_REF, finer than the patch, because this
    set is the reference for every row and is built once.  Each window's
    tiles carry that window's colour, (receiver + window) mod 2, which is
    what the floor splits on - see `checker_halves`.
    """
    nt, nx = CROP
    fb, cb, tl, pr = Split(), Split(), [[], []], [[], []]
    for k in recv:
        for w, x0 in enumerate(starts):
            b = take(B_ds, k, 0, x0, nt, nx)
            ob = off_b[k, x0:x0 + nx]
            fb.add(inst_freq(b), which_bin(ob))
            cb.add(spectral_centroid(b), which_bin(ob))
            if USE_FD or USE_FID:
                colour = (k + w) % 2
                for i, t in enumerate(tiles(b, ob, stride=FID_STRIDE_REF,
                                            even=True)):
                    tl[i] += t
                    pr[i] += [colour] * len(t)
    return fb, cb, tl, pr


MUTE_PAD = int(round(MUTE_PAD_MS / (DT_S * 1000.0)))


def score(transform, A_ds, B_ds, off_a, recv, starts, post=None):
    """Every metric for `transform(A)`, per offset bin.

    `transform` is the generator, or `identity` for the untranslated input -
    which is how the baseline row is produced, by the same code and on the
    same windows rather than by a separate path that could drift from it.
    Metric 5 is then A against A, so it returns exactly (0, 0) at peak 1.000;
    that row is a check on the lag machinery, not a measurement.
    """
    nt, nx = CROP
    ec, fq, ct = Split(), Split(), Split()
    dt_, dx_, pk_ = Split(), Split(), Split()
    fake_tiles = [[], []]
    for k in recv:
        for x0 in starts:
            a = take(A_ds, k, 0, x0, nt, nx)
            off = off_a[k, x0:x0 + nx]
            bins = which_bin(off)
            fake = transform(a)
            if post is not None:
                fake = post(fake, k, x0)
            elif REMUTE:
                remute(fake, a, MUTE_PAD)

            br = A_ds.b_row.get(k)
            if B_ds is not None and br is not None:
                b = take(B_ds, br, 0, x0, nt, nx)
                ec.add(envelope_corr(fake, b), bins)      # metric 1
            fq.add(inst_freq(fake), bins)                 # metric 2
            ct.add(spectral_centroid(fake), bins)         # metric 3

            if USE_LAG:
                L, lb = lag_over(fake, a, off)            # metric 5
            else:
                L, lb = np.empty((0, 3)), np.empty(0, dtype=int)
            if len(L):
                dt_.add(L[:, 0], lb)
                dx_.add(L[:, 1], lb)
                pk_.add(L[:, 2], lb)

            if USE_FD or USE_FID:                         # metric 0
                for bb, tt in enumerate(tiles(fake, off, live_from=a)):
                    fake_tiles[bb] += tt

    rows = {}
    for b, name in enumerate(BINS):
        d = dt_.get(b)
        rows[name] = dict(
            n_trace=fq.n(b),
            n_pair=ec.n(b),
            n_tile=0,          # filled in once metric 0 knows its count
            env=nanavg(ec.get(b)),
            if_med=nanmed(fq.get(b)),
            centroid=nanmed(ct.get(b)),
            # The medians of dt and dx used to be here and are gone.  They
            # read 0.0 in every run that was not already broken, and they had
            # to: half the sub-windows would have to move before a median
            # does, and a run with 1 % of its windows past 2 ms still showed
            # 0.0.  What matters is the tail, so the tail is what is reported.
            dt_p99=nanquant(d, 0.99),
            dx_zero=nanfrac(dx_.get(b), lambda v: v == 0),
            dt_within2=nanfrac(d, lambda v: np.abs(v) <= 2),
            peak=nanmed(pk_.get(b)),
        )
    return fake_tiles, rows


def fmt(v, w, p, suffix=""):
    return ("nan" if not np.isfinite(v) else f"{v:.{p}f}").rjust(
        w - len(suffix)) + suffix


def main():
    ck = find_checkpoints()
    if not ck:
        raise SystemExit(
            f"no checkpoints named {TAG}_<epoch> under "
            f"{resolve('checkpoint')}"
            + ("" if FROM_EPOCH is None else f" at epoch {FROM_EPOCH} or later"))

    global OFFSET_SPLIT_M
    if OFFSET_SPLIT_M is None:
        OFFSET_SPLIT_M = float(offsets("str").min())
        print(f"  offset split taken from the streamer's own minimum: "
              f"{OFFSET_SPLIT_M:.4f} m")

    A_ds = Gathers(STAGE)
    B_ds = (PohangShoreDataset(is_das=False, crop_size=None, total_length=1,
                               stage="rg_train") if A_ds.b_row else None)
    off_a = offsets("all")
    off_b = offsets("str") if B_ds is not None else None
    if off_a.shape[0] != A_ds.n_data or off_a.shape[1] != A_ds.n_shot:
        raise SystemExit(f"offsets are {off_a.shape}, the DAS line is "
                         f"({A_ds.n_data}, ., {A_ds.n_shot})")

    recv = [int(k) for k in A_ds.recv]
    if EVAL_RECEIVERS is not None:
        recv = [recv[i] for i in EVAL_RECEIVERS]
    starts = window_starts(A_ds.n_shot, CROP[1])

    print(f"{TAG}: {len(ck)} checkpoints, epochs "
          f"{ck[0][0]}..{ck[-1][0]}   device {DEVICE}   stage {STAGE}")
    print(f"  {len(recv)} receivers ({A_ds.n_inside} inside the streamer "
          f"aperture, {len(A_ds.recv) - A_ds.n_inside} outside at "
          f"{OUTER_SPACING_M:g} m) of {A_ds.n_data} on the line")
    print(f"  {len(A_ds.b_row)} streamer pairs on channels "
          f"{min(A_ds.b_row)}..{max(A_ds.b_row)}, farthest "
          f"{A_ds.pair_dist:.3f} m apart")
    print(f"  {len(recv)} receivers x {len(starts)} windows of {CROP[0]}x"
          f"{CROP[1]}   shot starts {starts}")
    seen = off_a[recv][:, [x for s in starts for x in range(s, s + CROP[1])]]
    frac = float(np.mean(seen < OFFSET_SPLIT_M))
    print(f"  offset split at {OFFSET_SPLIT_M} m: {100 * frac:.2f} % of the "
          f"scored traces are near, {100 * (1 - frac):.2f} % far")
    post = None
    if POST_PROCESS:
        vr = (B_ds.value_range if B_ds is not None else
              PohangShoreDataset(is_das=False, crop_size=None, total_length=1,
                                 stage="rg_train").value_range)
        post = Post("all", vr)
        if post.t is not None and post.t.shape != off_a.shape:
            raise SystemExit(f"mute boundary {post.t.shape} against offsets "
                             f"{off_a.shape}")
        print(f"  G(A) post-processed as translate_das.py writes it, x/ "
              f"{vr:.4f}: {post.describe()}")
    elif REMUTE:
        print(f"  G(A) remuted from the input, {MUTE_PAD_MS:g} ms pad "
              f"({MUTE_PAD} samples) - the same call translate_das.py makes")
    if B_ds is None:
        print(f"  no streamer counterpart at this stage - metric 1 is nan, "
              f"and the metric 0 reference is the input itself")
    elif len(A_ds.b_row) < len(recv):
        print(f"  {len(A_ds.b_row)} of {len(recv)} receivers have a streamer "
              f"counterpart; metric 1 is measured on those, the rest of the "
              f"table on all of them")

    # The input, through the same code path as a checkpoint.  This is the row
    # every other row is read against: what the metrics say when nothing has
    # been translated at all.
    print("")
    print("  scoring the input", flush=True)
    A_tiles, A_rows = score(identity, A_ds, B_ds, off_a, recv, starts)

    S_rows, B_tiles, B_par = None, [[], []], [[], []]
    if B_ds is not None:
        print(f"  scoring the streamer", flush=True)
        fb, cb, B_tiles, B_par = reference_str(B_ds, off_b,
                                               range(B_ds.n_data), starts)
        # n_pair is -1, not 0: metric 1 is undefined against itself rather
        # than measured on nothing, and the table prints a dash for it
        S_rows = {n: dict(n_trace=fb.n(b), n_pair=-1, n_tile=0, env=np.nan,
                          if_med=nanmed(fb.get(b)),
                          centroid=nanmed(cb.get(b)), dt_p99=np.nan,
                          dx_zero=np.nan, dt_within2=np.nan, peak=np.nan,
                          fd=np.nan, fid=np.nan)
                  for b, n in enumerate(BINS)}

    inception, B_stats, B_fd = None, {}, {}
    fid_n = [0, 0]
    use_fd, use_fid = USE_FD, USE_FID
    for name in BINS:
        A_rows[name]["fd"] = np.nan
        A_rows[name]["fid"] = np.nan

    # The reference is the streamer's tiles for that bin.  The near bin has
    # none anywhere in the survey, so it borrows the far ones: an
    # extrapolation check, not a like-for-like comparison - see the header.
    # With no streamer at all the reference is the input itself, which makes
    # metric 0 a distance travelled rather than a distance remaining.
    ref = B_tiles if B_ds is not None else A_tiles
    if use_fd or use_fid:
        print(f"  metric 0 on {FID_PATCH[0]}x{FID_PATCH[1]} tiles")
        print(f"    A / G(A), stride {FID_PATCH}: "
              f"near {len(A_tiles[0])}  far {len(A_tiles[1])}")
        print(f"    reference, stride {tuple(FID_STRIDE_REF)}: "
              f"near {len(ref[0])}  far {len(ref[1])}")
        for b, name in enumerate(BINS):
            # Only the A / G(A) side is capped.  It is re-tiled for every
            # checkpoint, so it sets the cost, and every row has to use the
            # same count for the column to be readable.  The reference is
            # built once and used whole - the two sides do not have to match
            # each other, only to stay the same from row to row.
            n = len(A_tiles[b])
            if FID_MAX_SAMPLES is not None:
                n = min(n, FID_MAX_SAMPLES)
            have_ref = len(ref[b]) if ref[b] else len(ref[1])
            if have_ref < FID_MIN_SAMPLES:
                n = 0
            fid_n[b] = n if n >= FID_MIN_SAMPLES else 0
            A_rows[BINS[b]]["n_tile"] = fid_n[b]
            if S_rows is not None:
                # the streamer row carries the floor, which only exists where
                # that bin has tiles of its own; standing the far ones in
                # would just repeat the far row under a near label
                S_rows[BINS[b]]["n_tile"] = 0
            print(f"    {name:>4}  n {fid_n[b]} against {have_ref} reference"
                  + ("" if fid_n[b] else "  - metric 0 is nan for this bin"))
        if not any(fid_n):
            use_fd = use_fid = False

    for b, name in enumerate(BINS):
        if not fid_n[b]:
            continue
        j = b if ref[b] else 1
        src, par = ref[j], B_par[j]
        if use_fd:
            B_fd[name] = fd_stats(src, FID_REF_MAX)
            A_rows[name]["fd"] = calculate_frechet_distance(
                *fd_stats(A_tiles[b], fid_n[b]), *B_fd[name])
        if use_fid:
            if inception is None:
                inception = InceptionNetwork().eval().to(DEVICE)
            B_stats[name] = fid_stats(src, FID_REF_MAX, inception)
            A_rows[name]["fid"] = calculate_frechet_distance(
                *fid_stats(A_tiles[b], fid_n[b], inception), *B_stats[name])
        if S_rows is not None and B_tiles[b] and len(par) == len(src):
            # the str row carries the floor: the reference against itself,
            # which is what a perfect G(A) would be trying to reach
            if use_fd:
                S_rows[name]["fd"], zn = fd_floor(src, par)
                S_rows[name]["n_tile"] = zn
            if use_fid:
                S_rows[name]["fid"], zn = fid_floor(src, par, inception)
                S_rows[name]["n_tile"] = zn
    del A_tiles, B_tiles, ref

    # Three counts, because the metrics do not share a unit.  `n trace` is
    # what 2, 3 and 5 saw; `n pair` the subset of those with a streamer
    # counterpart, which is all metric 1 has; `n tile` the 128 x 128 patches
    # each set was reduced to for metric 0.  A FD or FID means nothing
    # without the last one - both grow as it falls.
    hdr = ("what", "bin", "FD", "FID", "env corr", "inst f", "centroid",
           "p99|dt|", "dx=0", "|dt|<=2", "peak", "n trace", "n pair",
           "n tile")
    w = [7, 6, 8, 9, 10, 9, 10, 9, 9, 9, 7, 9, 8, 8]

    def emit(label, table):
        for b, name in enumerate(BINS):
            r = table[name]
            print(f"  {label if b == 0 else '':>7}{name:>6}"
                  f"{fmt(r['fd'], 8, 2)}{fmt(r['fid'], 9, 1)}"
                  f"{fmt(r['env'], 10, 3)}"
                  f"{fmt(r['if_med'], 9, 1, 'H')}"
                  f"{fmt(r['centroid'], 10, 1, 'H')}"
                  f"{fmt(r['dt_p99'], 9, 1)}"
                  f"{fmt(100 * r['dx_zero'], 9, 2, '%')}"
                  f"{fmt(100 * r['dt_within2'], 9, 2, '%')}"
                  f"{fmt(r['peak'], 7, 3)}{r['n_trace']:>9}"
                  f"{('-' if r['n_pair'] < 0 else r['n_pair']):>8}"
                  f"{('-' if not r['n_tile'] else r['n_tile']):>8}",
                  flush=True)
            rows.append((label, name, r))

    print("")
    print("  " + "".join(h.rjust(x) for h, x in zip(hdr, w)))
    print("  " + "".join("-" * x for x in w))
    rows = []
    emit("A", A_rows)
    if S_rows is not None:
        emit("str", S_rows)
    print("  " + "".join("-" * x for x in w))
    print("    A    the input, untranslated - metric 5 is A against itself, "
          "so (0, 0) at 1.000 is the check that it works")
    if S_rows is not None:
        print("    str  the target - metrics 1 and 5 are undefined against "
              "itself, and its FD / FID are the floor "
              f"(n={S_rows['far'].get('floor_n', '?')} per half, an upper "
              "bound)")

    for ep, path in ck:
        state = torch.load(path, map_location="cpu")
        g, ch = build_generator(state["G_A2B"])
        fake_tiles, m = score(translator(g), A_ds, B_ds, off_a, recv, starts,
                              post)
        for b, name in enumerate(BINS):
            ok = bool(fid_n[b]) and len(fake_tiles[b]) >= fid_n[b]
            m[name]["n_tile"] = fid_n[b] if ok else 0
            m[name]["fd"] = (
                calculate_frechet_distance(*fd_stats(fake_tiles[b], fid_n[b]),
                                           *B_fd[name])
                if use_fd and ok and name in B_fd else np.nan)   # vs the
            # whole reference, exactly as the A row was
            m[name]["fid"] = (
                calculate_frechet_distance(
                    *fid_stats(fake_tiles[b], fid_n[b], inception),
                    *B_stats[name])
                if use_fid and ok and name in B_stats else np.nan)
        emit(str(ep), m)
        del g, state, fake_tiles
        if DEVICE != "cpu":
            torch.cuda.empty_cache()

    if CSV_DIR:
        p = os.path.join(resolve(CSV_DIR), f"metrics_{TAG}_{STAGE}.csv")
        keys = [k for k in rows[0][2] if k != "floor_n"]
        with open(p, "w", encoding="utf-8") as f:
            f.write("what,bin," + ",".join(keys) + "\n")
            for label, name, r in rows:
                f.write(f"{label},{name}," +
                        ",".join(f"{r[k]:.6g}" for k in keys) + "\n")
        print("")
        print(f"  wrote {p}")


if __name__ == "__main__":
    main()
