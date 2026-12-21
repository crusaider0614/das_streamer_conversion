"""Reverse-time migration of the DAS line with deepwave, before and after
translation.

    VEL_PATH                                         float32 (1200, 300), 1 m grid
    das_data_input_nl.npy               channel 0  ->  migration/rtm_dw_real_das{,_hsmooth}.bin
    das_data_fake_str_m_inp_140.npy     channel 0  ->  migration/rtm_dw_fake_str{,_hsmooth}.bin

The image is the adjoint of the Born operator applied to the data, obtained by
back-propagation: deepwave.scalar_born models the scattered field of a
scattering potential s on the migration velocity, and with s = 0

    image = d/ds  < B(v) s , d_obs >  =  B(v)^T d_obs

which torch computes by running the receiver data backward in time and
cross-correlating it with the forward source wavefield - reverse-time
migration, with deepwave doing the wave propagation both ways.

Two versions are written per dataset: the image as computed, and the same
image smoothed along distance only (a Gaussian of HSMOOTH_M metres), which
keeps the vertical resolution and suppresses the shot-by-shot footprint.

Geometry (all from the trace headers, as in the RTM figures)
-----------------------------------------------------------
  x          X0 - along-line coordinate; receivers at their header positions,
             shots projected onto the line.  X0 = 1358.47 m puts x = 0 at the
             south end of the 1200 m model (fitted to the earlier RTM
             figure's 264 receivers, 0.1 m rms).
  receiver   depth -ReceiverGroupElevation / 100: 0.29-7.74 m
  shot       depth 1.0 m; the 233 shots with 0 <= x <= 1199 m are used

Data: the normal-domain channel (no envelope gain), shots in sorted order,
264 receivers, 2000 samples at 1 ms.  Set DATASETS to change what is migrated.

Edit the settings block, then run from the repository root:

    python -m inference.rtm_deepwave
"""

import math
import os
import time

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d

import config as C
import process.shot_geometry as G
import utils.geometry as GEO
from utils.data import get_project_root

# ---------------------------------------------------------------- settings --

# Migration velocity, m/s.  Binary float32, NX x NZ on a 1 m grid; VEL_ORDER
# "xz" is distance-major (the layout of the RTM outputs), "zx" depth-major.
# A .npy file is read as-is and must be (NZ, NX) or, with VEL_ORDER "xz",
# (NX, NZ).
VEL_PATH = os.path.join("data", "pohang_shore", "migration", "vel.bin")
VEL_ORDER = "xz"
NX, NZ, DX = 1200, 300, 1.0

# Smooth the velocity before migrating, metres (Gaussian sigma along x, z).
# 0 uses it as given.  A sharp velocity model back-scatters the wavefields
# and paints low-wavenumber noise over the image; migration velocities are
# normally smooth.
VEL_SMOOTH_M = (0.0, 0.0)

OUT_DIR = os.path.join("data", "pohang_shore", "migration")
DATASETS = {
    "real_das": C.ARRAYS["das"]["input_nl"],
    "fake_str": C.ARRAYS["das"]["fake_str_m_inp_140"],
}
CHANNEL = 0                  # 0 normal, 1 log-gained

DT = 1e-3                    # data sample interval, s
X0 = 1358.47                 # m, see the header
SHOT_DEPTH = 1.0             # m
SHOT_STEP = 1                # migrate every SHOT_STEP-th shot (1 = all 233)

# Source wavelet: a Ricker of peak FPEAK Hz.  The data are shifted later by
# the Ricker's delay so that zero time lines up with its peak.
FPEAK = 80.0

# Time zero of the records, ms after the first sample.  The direct arrival
# extrapolates to about 40 ms at zero distance in BOTH instruments - DAS 42 ms
# (near-offset picks, v fixed at 1500 m/s), streamer 40 ms (230-400 m offset,
# fitted velocity 1526 m/s) - so the shot fires about 40 ms after recording
# starts.  The first TIME_ZERO_MS of every trace is dropped so that t = 0 is the
# shot; leaving it in images everything too deep and defocuses it.  0 keeps
# the records as they are.
TIME_ZERO_MS = 40.0

# Zero the data up to the direct arrival + DIRECT_PAD_MS (cosine taper over
# DIRECT_TAPER_MS), with the direct arrival taken as straight-line distance /
# DIRECT_VEL.  Off: the receivers lie ON the seabed (0.3-7.7 m of water), so
# the seabed reflection arrives with the direct wave and muting one removes
# the other - with the mute on, the shallowest event left in the image was
# the first sub-seabed reflector at 30-55 m, and the seabed at 5-7 m was
# gone.  The direct wave then images as the seabed at the receiver depth,
# which is what the earlier RTM shows too.
DIRECT_VEL = 1500.0
DIRECT_PAD_MS = 20.0
DIRECT_TAPER_MS = 10.0
MUTE_DIRECT = False

# Image post-processing, applied before the horizontal smoothing.
LAPLACIAN = True             # -del^2: removes the low-wavenumber RTM noise
TOP_MUTE_M = 2.0             # zero the image above this depth
HSMOOTH_M = 5.0              # sigma of the along-distance smoothing, m

ACCURACY = 8                 # finite-difference order in space
# Boundaries.  deepwave surrounds the model with a convolutional PML, PML
# cells wide, added outside the given model (the velocity is extended into it
# by repeating the edge values).  FREE_SURFACE True drops the top PML: with no
# absorbing layer the wavefield is held at zero on the top edge, which for the
# scalar wave equation is the pressure-release sea surface, so ghosts and
# surface multiples are modelled.  False absorbs at the top as well, the
# usual choice for migration (no surface-related artefacts from the operator).
PML = 40                     # absorbing boundary width, cells
FREE_SURFACE = False
SHOTS_PER_BATCH = 1          # one shot is ~4.3 GB of stored wavefield on the GPU
GPU = 0
STORAGE = "device"           # "cpu" if the GPU runs out of memory

# ---------------------------------------------------------------------------

DEVICE = torch.device(f"cuda:{GPU}" if torch.cuda.is_available() else "cpu")


def resolve(path):
    return path if os.path.isabs(path) else os.path.join(get_project_root(), path)


def load_velocity():
    p = resolve(VEL_PATH)
    if not os.path.isfile(p):
        raise SystemExit(f"velocity model not found: {p}")
    if p.endswith(".npy"):
        v = np.load(p).astype(np.float32)
        if VEL_ORDER == "xz":
            v = v.T
    else:
        v = np.fromfile(p, dtype="<f4")
        if v.size != NX * NZ:
            raise SystemExit(f"{p}: {v.size} samples, expected {NX * NZ}")
        v = v.reshape((NX, NZ)).T if VEL_ORDER == "xz" else v.reshape((NZ, NX))
    if v.shape != (NZ, NX):
        raise SystemExit(f"velocity is {v.shape}, expected ({NZ}, {NX})")
    if v.max() < 20:                       # given in km/s
        print(f"  velocity looks like km/s ({v.min():.3f} .. {v.max():.3f}); x 1000")
        v = v * 1000.0
    if not np.isfinite(v).all() or v.min() <= 0:
        raise SystemExit(f"velocity has non-positive or non-finite values "
                         f"({v.min()} .. {v.max()})")
    sx, sz = VEL_SMOOTH_M
    if sx > 0:
        v = gaussian_filter1d(v, sx / DX, axis=1, mode="nearest")
    if sz > 0:
        v = gaussian_filter1d(v, sz / DX, axis=0, mode="nearest")
    return v                                              # (z, x)


def geometry():
    """Receiver (x, z) and, per sorted shot, source (x, z); metres."""
    import segyio
    s = np.load(resolve(C.META["str_line"]))
    c, u = s["line_centroid"], s["line_direction"]
    # the receivers of the training arrays, and every channel in the same
    # geometry (config.DAS_GEOMETRY), to read each one's header depth
    z = np.load(resolve(C.META["das_rec"]))
    rxy = GEO.das_channel_xy()
    with segyio.open(resolve(os.path.join("data", "pohang_shore", "das", "data009.segy")),
                     ignore_geometry=True) as f:
        elev = np.array([f.header[i][segyio.TraceField.ReceiverGroupElevation]
                         for i in range(len(rxy))], dtype=float)
        scal = f.header[0][segyio.TraceField.ElevationScalar]
    depth = -elev * (scal if scal > 0 else 1.0 / abs(scal))
    near = np.array([int(np.argmin(np.hypot(*(rxy - p).T))) for p in z["receiver_xy"]])
    rx = X0 - (z["receiver_xy"] - c) @ u
    rz = depth[near]
    order = np.asarray(G.sorted_order()["orig_idx"], dtype=int)
    sx = X0 - ((z["source_xy_projected"] - c) @ u)[order]      # sorted shot order
    return rx, rz, sx, np.full(sx.shape, SHOT_DEPTH)


def ricker(f, nt, dt):
    t0 = 1.5 / f
    t = np.arange(nt) * dt - t0
    a = (np.pi * f * t) ** 2
    return ((1 - 2 * a) * np.exp(-a)).astype(np.float32), int(round(t0 / dt))


def mute_direct(d, sx, sz, rx, rz):
    """Zero (n_rec, nt) data up to the direct arrival + pad."""
    nt = d.shape[1]
    t = np.arange(nt) * DT
    td = np.hypot(rx - sx, rz - sz) / DIRECT_VEL + DIRECT_PAD_MS * 1e-3
    w = np.clip((t[None, :] - td[:, None]) / (DIRECT_TAPER_MS * 1e-3), 0, 1)
    return d * (0.5 - 0.5 * np.cos(np.pi * w))


def migrate(name, path, v, geom):
    import deepwave
    rx, rz, sx, sz = geom
    arr = np.load(resolve(path), mmap_mode="r")
    if arr.ndim != 4 or arr.shape[1] != len(sx) or arr.shape[3] != len(rx):
        raise SystemExit(f"{path}: {arr.shape}, expected (2, {len(sx)}, nt, {len(rx)})")
    nt_data = arr.shape[2]
    # 0 <= x <= 1199 m, the last grid column: the same 233 shots as the
    # earlier RTM and the figures (two more sit between 1199 and 1200 m)
    shots = [i for i in range(len(sx)) if 0 <= sx[i] <= (NX - 1) * DX][::SHOT_STEP]
    T0 = int(round(TIME_ZERO_MS * 1e-3 / DT))
    wav, delay = ricker(FPEAK, nt_data + 0, DT)
    nt = nt_data + delay
    wav = np.concatenate([wav, np.zeros(nt - len(wav), np.float32)])

    vt = torch.tensor(v, device=DEVICE)
    scatter = torch.zeros_like(vt, requires_grad=True)
    rec = torch.tensor(np.stack([np.round(rz / DX), np.round(rx / DX)], 1),
                       dtype=torch.long, device=DEVICE)             # (n_rec, 2) z, x
    rec = rec.clamp(min=torch.tensor([0, 0], device=DEVICE),
                    max=torch.tensor([NZ - 1, NX - 1], device=DEVICE))
    print(f"{name}: {len(shots)} shots, {len(rx)} receivers, {nt} samples "
          f"(Ricker {FPEAK:g} Hz, {delay} ms delay; records start "
          f"{TIME_ZERO_MS:g} ms before the shot)", flush=True)
    t0 = time.time()
    for b in range(0, len(shots), SHOTS_PER_BATCH):
        ids = shots[b:b + SHOTS_PER_BATCH]
        n = len(ids)
        obs = np.zeros((n, len(rx), nt), np.float32)
        for j, i in enumerate(ids):
            d = np.asarray(arr[CHANNEL, i], dtype=np.float64).T     # (n_rec, nt_data)
            if T0:
                d = np.concatenate([d[:, T0:], np.zeros((d.shape[0], T0))], 1)
            if MUTE_DIRECT:
                d = mute_direct(d, sx[i], sz[i], rx, rz)
            obs[j, :, delay:] = d
        src_loc = torch.tensor([[[min(max(round(sz[i] / DX), 0), NZ - 1),
                                  min(max(round(sx[i] / DX), 0), NX - 1)]] for i in ids],
                               dtype=torch.long, device=DEVICE)
        src_amp = torch.tensor(wav, device=DEVICE).repeat(n, 1, 1)
        out = deepwave.scalar_born(
            vt, scatter, DX, DT, source_amplitudes=src_amp,
            source_locations=src_loc,
            receiver_locations=rec.unsqueeze(0).repeat(n, 1, 1),
            accuracy=ACCURACY,
            pml_width=[0 if FREE_SURFACE else PML, PML, PML, PML],   # top, bottom, left, right
            pml_freq=FPEAK,
            storage_mode=STORAGE)
        (out[-1] * torch.tensor(obs, device=DEVICE)).sum().backward()
        if b == 0 or (b // SHOTS_PER_BATCH) % 10 == 9 or b + n >= len(shots):
            el = time.time() - t0
            done = b + n
            print(f"  {done}/{len(shots)} shots  {el:.0f}s  eta "
                  f"{el / done * (len(shots) - done):.0f}s", flush=True)
    img = scatter.grad.detach().cpu().numpy().astype(np.float64)    # (z, x)
    del scatter, vt
    torch.cuda.empty_cache()

    if LAPLACIAN:
        lap = np.zeros_like(img)
        lap[1:-1, :] += img[2:, :] - 2 * img[1:-1, :] + img[:-2, :]
        lap[:, 1:-1] += img[:, 2:] - 2 * img[:, 1:-1] + img[:, :-2]
        img = -lap / DX ** 2
    img[:int(round(TOP_MUTE_M / DX)), :] = 0.0
    smooth = gaussian_filter1d(img, HSMOOTH_M / DX, axis=1, mode="nearest")

    for suffix, im in (("", img), ("_hsmooth", smooth)):
        out_path = resolve(os.path.join(OUT_DIR, f"rtm_dw_{name}{suffix}.bin"))
        im.T.astype("<f4").tofile(out_path)                         # distance-major
        print(f"  wrote {os.path.relpath(out_path, get_project_root())}  "
              f"({NX} x {NZ}, distance-major float32)")
    return img, smooth


def quicklook(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(results)
    fig, axes = plt.subplots(n, 2, figsize=(14, 2.6 * n), squeeze=False)
    for r, (name, (img, sm)) in enumerate(results.items()):
        for c, (im, lab) in enumerate(((img, "as computed"), (sm, f"x-smoothed {HSMOOTH_M:g} m"))):
            v = np.percentile(np.abs(im[30:]), 99.5)
            ax = axes[r, c]
            ax.imshow(im, cmap="seismic", vmin=-v, vmax=v, aspect="auto",
                      extent=[0, NX * DX, NZ * DX, 0])
            ax.set_title(f"{name}: {lab}", fontsize=9)
            ax.set_xlabel("distance (m)")
            ax.set_ylabel("depth (m)")
    fig.tight_layout()
    p = resolve(os.path.join(OUT_DIR, "rtm_dw_quicklook.png"))
    fig.savefig(p, dpi=150)
    print(f"wrote {os.path.relpath(p, get_project_root())}")


def main():
    v = load_velocity()
    print(f"velocity {v.shape} (z, x), {v.min():.0f} .. {v.max():.0f} m/s; "
          f"device {DEVICE}")
    # deepwave's internal time step comes from the CFL condition; warn if the
    # grid is coarse for the wavelet
    lam = v.min() / (2.5 * FPEAK)
    if lam / DX < 6:
        print(f"  note: shortest wavelength at 2.5 x {FPEAK:g} Hz is {lam:.1f} m, "
              f"{lam / DX:.1f} cells; dispersion is possible")
    geom = geometry()
    results = {name: migrate(name, path, v, geom) for name, path in DATASETS.items()}
    quicklook(results)


if __name__ == "__main__":
    main()
