"""DAS channel coordinates, header or inverted - config.DAS_GEOMETRY decides.

Every stage that needs a DAS or streamer receiver position takes it from here,
so switching the geometry is one setting rather than an edit per script.

    das_channel_xy()        (3175, 2) one row per 0.25 m channel
    das_group_xy(geom)      (1058, 2) the 3-channel group centres of `geom`
    streamer_node_xy(geom)  (24, 2)   the recorded streamer nodes
    streamer_trace_xy(geom) (93, 2)   the interpolated streamer positions

The streamer is placed on the DAS channels it sits on, which is how
process/decimate_das.py defines it (streamer_node_channel and friends in
das_data_geom_meta.npz).  So it moves with the DAS geometry, and both
instruments stay on one set of coordinates.

With DAS_GEOMETRY "header" these return exactly what the stages used before
the switch existed - the header channel positions, and the group centres
stored in das_data_geom_meta.npz - so the original data can be rebuilt
bit for bit.
"""

import os

import numpy as np

import config as C
from utils.data import get_project_root


def _resolve(path):
    return path if os.path.isabs(path) else os.path.join(get_project_root(), path)


def _raw():
    return np.load(_resolve(C.META["das_raw"]))


def das_channel_xy():
    """(n_channels, 2) easting / northing of every DAS channel, in metres."""
    raw = _raw()
    if C.DAS_GEOMETRY == "header":
        return np.asarray(raw["receiver_xy"], dtype=np.float64)
    if C.DAS_GEOMETRY != "inverted":
        raise SystemExit(f"config.DAS_GEOMETRY must be 'header' or 'inverted', "
                         f"got {C.DAS_GEOMETRY!r}")
    p = _resolve(C.DAS_INVERTED_XY)
    if not os.path.isfile(p):
        raise SystemExit(f"not found: {p}")
    t = np.loadtxt(p, comments="#")
    chan = np.asarray(raw["receiver_channel"]).astype(int)
    if t.ndim != 2 or t.shape[1] != 3 or len(t) != len(chan) or \
            not np.array_equal(t[:, 0].astype(int), chan):
        raise SystemExit(f"{C.DAS_INVERTED_XY}: expected one row per channel "
                         f"{chan[0]}..{chan[-1]} as 'channel x_m y_m'")
    return t[:, 1:3].astype(np.float64)


def _geom(geom):
    return geom if geom is not None else np.load(_resolve(C.META["das_geom"]))


def das_group_xy(geom=None):
    g = _geom(geom)
    if C.DAS_GEOMETRY == "header":
        return np.asarray(g["centre_xy"], dtype=np.float64)
    return das_channel_xy()[np.asarray(g["centre_channel"], dtype=int)]


def streamer_node_xy(geom=None):
    g = _geom(geom)
    if C.DAS_GEOMETRY == "header":
        return np.asarray(g["centre_xy"], dtype=np.float64)[g["streamer_node_group"]]
    return das_channel_xy()[np.asarray(g["streamer_node_channel"], dtype=int)]


def streamer_trace_xy(geom=None):
    g = _geom(geom)
    if C.DAS_GEOMETRY == "header":
        return np.asarray(g["centre_xy"], dtype=np.float64)[g["streamer_trace_group"]]
    xy = das_channel_xy()
    ch = np.asarray(g["streamer_trace_channel"], dtype=np.float64)
    idx = np.arange(len(xy))
    return np.stack([np.interp(ch, idx, xy[:, 0]), np.interp(ch, idx, xy[:, 1])], axis=1)
