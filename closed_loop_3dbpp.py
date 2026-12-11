import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
if "NUMBA_NUM_THREADS" not in os.environ:
    os.environ["NUMBA_NUM_THREADS"] = str(min(16, max(1, (os.cpu_count() or 4) // 2)))

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import numba
from numba import njit

_ = numba.get_num_threads()
torch.set_num_threads(1)

EPS = 1e-6
EPS_TOP = 1e-4
SQRT_2_OVER_PI = np.float32(math.sqrt(2.0 / math.pi))

_TPOOL: Optional[ThreadPoolExecutor] = None
_SCRATCH_CACHE: Dict[Tuple[int, ...], "RolloutScratchPool"] = {}


@dataclass
class Config:
    bin_l: float = 10.0
    bin_w: float = 10.0
    bin_h: float = 10.0
    box_min: float = 2.0
    box_max: float = 5.0
    min_support: float = 0.50
    max_ems: int = 60
    buffer_size: int = 4
    rot_mode: int = 1
    continuous: bool = False
    n_min: int = 70
    n_max: int = 200
    hidden_dim: int = 128
    num_heads: int = 4
    num_layers: int = 2
    ffn_mult: int = 2
    state_dim: int = 20
    state_hidden: int = 48
    cavity_dim: int = 32
    logit_cap: float = 10.0
    lam_bal: float = 0.20
    kappa_bal: float = 25.0
    alpha: float = 0.75
    beta: float = 0.25
    batch_size: int = 64
    num_rollouts: int = 8
    total_steps: int = 20000
    warmup_steps: int = 1000
    min_lr_ratio: float = 0.10
    lr_net: float = 1.5e-4
    lr_place: float = 3.0e-3
    weight_decay: float = 1e-4
    grad_clip: float = 2.0
    ent_pull_init: float = 0.012
    ent_pull_final: float = 0.003
    ent_place: float = 0.004
    eval_interval: int = 2000
    seed: int = 42


def mix_seed(*parts: int) -> int:
    h = 1469598103934665603
    for p in parts:
        h ^= (int(p) + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return int(h % (2 ** 62))


def seed_module(seed: int, offset: int) -> None:
    torch.manual_seed(int(seed) * 100003 + int(offset))


def generate_orders(
    num: int,
    n_items: int,
    continuous: bool,
    seed: int,
    box_min: float = 2.0,
    box_max: float = 5.0,
) -> np.ndarray:
    rs = np.random.RandomState(int(seed) % (2 ** 31))
    if continuous:
        arr = rs.uniform(float(box_min), float(box_max), size=(num, 3, n_items)).astype(np.float32)
    else:
        arr = rs.randint(int(box_min), int(box_max) + 1, size=(num, 3, n_items)).astype(np.float32)
    return np.ascontiguousarray(arr, dtype=np.float64)


def benchmark_seed(split: str, n_items: int, continuous: bool) -> int:
    if continuous:
        return (4024 if split == "val" else 5025) + int(n_items)
    if split == "val":
        return 2024 if n_items == 70 else 3024 + int(n_items)
    if n_items == 70:
        return 2025
    if n_items in (100, 150, 200):
        return 2026 + int(n_items)
    return int(n_items) * 100 + 42


def generate_benchmark(
    split: str,
    n_items: int,
    continuous: bool,
    num: Optional[int] = None,
    box_min: float = 2.0,
    box_max: float = 5.0,
) -> np.ndarray:
    if num is None:
        if split == "val":
            num = 3000
        elif n_items > 200:
            num = 200
        else:
            num = 1000
    seed = benchmark_seed(split, n_items, continuous)
    return generate_orders(num, n_items, continuous, seed, box_min=box_min, box_max=box_max)


@njit(nogil=True)
def _set6(arr, i, x0, x1, y0, y1, z0, z1):
    arr[i, 0] = x0
    arr[i, 1] = x1
    arr[i, 2] = y0
    arr[i, 3] = y1
    arr[i, 4] = z0
    arr[i, 5] = z1


@njit(nogil=True)
def _init_bin_ems(ems, nems, b, L, W, H):
    _set6(ems[b], 0, 0.0, L, 0.0, W, 0.0, H)
    nems[b] = 1


@njit(nogil=True)
def _update_bin_ems(ems, nems, b, bx, by, bz, bl, bw, bh, H, n_s, min_dim, binvol, tmp, tvol, keep, tscore, tidx):
    cx1 = bx
    cx2 = bx + bl
    cy1 = by
    cy2 = by + bw
    cz2 = bz + bh
    cz1 = 0.0
    m = 0
    for i in range(nems[b]):
        ex1 = ems[b, i, 0]
        ex2 = ems[b, i, 1]
        ey1 = ems[b, i, 2]
        ey2 = ems[b, i, 3]
        ez1 = ems[b, i, 4]
        ez2 = ems[b, i, 5]
        if ex1 >= cx2 - EPS or ex2 <= cx1 + EPS or ey1 >= cy2 - EPS or ey2 <= cy1 + EPS or ez1 >= cz2 - EPS or ez2 <= cz1 + EPS:
            _set6(tmp, m, ex1, ex2, ey1, ey2, ez1, ez2)
            m += 1
            continue
        if cx1 - ex1 >= min_dim - EPS:
            _set6(tmp, m, ex1, cx1, ey1, ey2, ez1, ez2)
            m += 1
        if ex2 - cx2 >= min_dim - EPS:
            _set6(tmp, m, cx2, ex2, ey1, ey2, ez1, ez2)
            m += 1
        if cy1 - ey1 >= min_dim - EPS:
            _set6(tmp, m, ex1, ex2, ey1, cy1, ez1, ez2)
            m += 1
        if ey2 - cy2 >= min_dim - EPS:
            _set6(tmp, m, ex1, ex2, cy2, ey2, ez1, ez2)
            m += 1
        if ez2 - cz2 >= min_dim - EPS:
            _set6(tmp, m, ex1, ex2, ey1, ey2, cz2, ez2)
            m += 1
    for i in range(m):
        tvol[i] = (tmp[i, 1] - tmp[i, 0]) * (tmp[i, 3] - tmp[i, 2]) * (tmp[i, 5] - tmp[i, 4])
        keep[i] = True
    nk = 0
    for i in range(m):
        for j in range(m):
            if j != i and keep[j] and tvol[j] >= tvol[i] - EPS:
                if (
                    tmp[j, 0] <= tmp[i, 0] + EPS
                    and tmp[j, 1] >= tmp[i, 1] - EPS
                    and tmp[j, 2] <= tmp[i, 2] + EPS
                    and tmp[j, 3] >= tmp[i, 3] - EPS
                    and tmp[j, 4] <= tmp[i, 4] + EPS
                    and tmp[j, 5] >= tmp[i, 5] - EPS
                ):
                    keep[i] = False
                    break
        if keep[i]:
            tidx[nk] = i
            tscore[nk] = tvol[i] - (tmp[i, 4] / H) * binvol
            nk += 1
    if nk > n_s:
        for a in range(n_s):
            bi = a
            for c in range(a + 1, nk):
                if tscore[c] > tscore[bi]:
                    bi = c
            if bi != a:
                ts = tscore[a]
                tscore[a] = tscore[bi]
                tscore[bi] = ts
                ti = tidx[a]
                tidx[a] = tidx[bi]
                tidx[bi] = ti
        nk = n_s
    for a in range(nk):
        src = tidx[a]
        for c in range(6):
            ems[b, a, c] = tmp[src, c]
    nems[b] = nk


@njit(nogil=True)
def _update_bin_bounds(ems, nems, b, b_ml, b_mw, b_mh, b_mv):
    ne = nems[b]
    ml = 0.0
    mw = 0.0
    mh = 0.0
    mv = 0.0
    for i in range(ne):
        dx = ems[b, i, 1] - ems[b, i, 0]
        dy = ems[b, i, 3] - ems[b, i, 2]
        dz = ems[b, i, 5] - ems[b, i, 4]
        ev = dx * dy * dz
        if dx > ml:
            ml = dx
        if dy > mw:
            mw = dy
        if dz > mh:
            mh = dz
        if ev > mv:
            mv = ev
    b_ml[b] = ml
    b_mw[b] = mw
    b_mh[b] = mh
    b_mv[b] = mv


@njit(nogil=True)
def _support_ok(cx, cy, cz, l, w, placed, pc, min_sup):
    if cz <= EPS:
        return True
    x1 = cx + l
    y1 = cy + w
    req = min_sup * l * w
    sup = 0.0
    for k in range(pc):
        if abs(placed[k, 2] + placed[k, 5] - cz) <= EPS_TOP:
            ix0 = max(cx, placed[k, 0])
            ix1 = min(x1, placed[k, 0] + placed[k, 3])
            if ix1 > ix0:
                iy0 = max(cy, placed[k, 1])
                iy1 = min(y1, placed[k, 1] + placed[k, 4])
                if iy1 > iy0:
                    sup += (ix1 - ix0) * (iy1 - iy0)
                    if sup > req + EPS:
                        return True
    return sup > req + EPS


@njit(nogil=True)
def _contact_area(cx, cy, cz, ol, ow, oh, L, W, placed, pc):
    a = 0.0
    if cz <= EPS:
        a += ol * ow
    if cx <= EPS:
        a += ow * oh
    if cx + ol >= L - EPS:
        a += ow * oh
    if cy <= EPS:
        a += ol * oh
    if cy + ow >= W - EPS:
        a += ol * oh
    x1 = cx + ol
    y1 = cy + ow
    z1 = cz + oh
    for k in range(pc):
        px0 = placed[k, 0]
        py0 = placed[k, 1]
        pz0 = placed[k, 2]
        px1 = px0 + placed[k, 3]
        py1 = py0 + placed[k, 4]
        pz1 = pz0 + placed[k, 5]
        if px0 > x1 + EPS or px1 < cx - EPS or py0 > y1 + EPS or py1 < cy - EPS:
            continue
        oy = min(y1, py1) - max(cy, py0)
        oz = min(z1, pz1) - max(cz, pz0)
        ox = min(x1, px1) - max(cx, px0)
        if cz > EPS and abs(pz1 - cz) <= EPS_TOP and ox > EPS and oy > EPS:
            a += ox * oy
        if (abs(px1 - cx) <= EPS or abs(px0 - x1) <= EPS) and oy > EPS and oz > EPS:
            a += oy * oz
        if (abs(py1 - cy) <= EPS or abs(py0 - y1) <= EPS) and ox > EPS and oz > EPS:
            a += ox * oz
    return a


@njit(nogil=True)
def _add_unique_coord(buf, n, v):
    for i in range(n):
        if abs(buf[i] - v) <= EPS:
            return n
    buf[n] = v
    return n + 1


@njit(nogil=True)
def _candidate_anchors(ex1, ex2, ey1, ey2, ez1, l, w, placed, pc, xs, ys):
    nx = 0
    ny = 0
    nx = _add_unique_coord(xs, nx, ex1)
    nx = _add_unique_coord(xs, nx, ex2 - l)
    ny = _add_unique_coord(ys, ny, ey1)
    ny = _add_unique_coord(ys, ny, ey2 - w)
    if ez1 > EPS:
        for k in range(pc):
            if abs(placed[k, 2] + placed[k, 5] - ez1) > EPS_TOP:
                continue
            px0 = placed[k, 0]
            px1 = px0 + placed[k, 3]
            py0 = placed[k, 1]
            py1 = py0 + placed[k, 4]
            for v in (px0, px1 - l, px1, px0 - l):
                if ex1 - EPS <= v <= ex2 - l + EPS:
                    nx = _add_unique_coord(xs, nx, v)
            for v in (py0, py1 - w, py1, py0 - w):
                if ey1 - EPS <= v <= ey2 - w + EPS:
                    ny = _add_unique_coord(ys, ny, v)
    return nx, ny


@njit(nogil=True)
def _next_ems_level(ems, ne, l, w, h, zprev):
    zl = 1e18
    for i in range(ne):
        ez1 = ems[i, 4]
        if ez1 > zprev + EPS and ez1 < zl:
            if ems[i, 1] - ems[i, 0] >= l - EPS and ems[i, 3] - ems[i, 2] >= w - EPS and ems[i, 5] - ez1 >= h - EPS:
                zl = ez1
    return zl


@njit(nogil=True)
def _pose_better(z1, ca, y1, x1, z2, cb, y2, x2):
    if z1 < z2 - EPS:
        return True
    if z1 > z2 + EPS:
        return False
    if ca > cb + EPS:
        return True
    if ca < cb - EPS:
        return False
    if y1 < y2 - EPS:
        return True
    if y1 > y2 + EPS:
        return False
    return x1 < x2 - EPS


@njit(nogil=True)
def _best_low_anchor(ems, ne, l, w, h, placed, pc, min_sup, L, W, xs, ys, res):
    zprev = -1.0
    while True:
        zl = _next_ems_level(ems, ne, l, w, h, zprev)
        if zl > 1e17:
            return False
        found = False
        bx = 0.0
        by = 0.0
        bz = 0.0
        bc = 0.0
        for i in range(ne):
            ex1 = ems[i, 0]
            ex2 = ems[i, 1]
            ey1 = ems[i, 2]
            ey2 = ems[i, 3]
            ez1 = ems[i, 4]
            ez2 = ems[i, 5]
            if abs(ez1 - zl) > EPS:
                continue
            if ex2 - ex1 < l - EPS or ey2 - ey1 < w - EPS or ez2 - ez1 < h - EPS:
                continue
            nx, ny = _candidate_anchors(ex1, ex2, ey1, ey2, ez1, l, w, placed, pc, xs, ys)
            for iy in range(ny):
                cy = ys[iy]
                for ix in range(nx):
                    cx = xs[ix]
                    if _support_ok(cx, cy, ez1, l, w, placed, pc, min_sup):
                        ca = _contact_area(cx, cy, ez1, l, w, h, L, W, placed, pc)
                        if (not found) or _pose_better(ez1, ca, cy, cx, bz, bc, by, bx):
                            found = True
                            bx = cx
                            by = cy
                            bz = ez1
                            bc = ca
        if found:
            res[0] = bx
            res[1] = by
            res[2] = bz
            res[3] = bc
            return True
        zprev = zl


@njit(nogil=True)
def _lateral_waste(cx, cy, cz, l, w, h, L, W, placed, pc, min_l_rem, min_w_rem):
    x1 = cx + l
    y1 = cy + w
    z1 = cz + h
    mx = cx + 0.5 * l
    my = cy + 0.5 * w
    lat = 0.0
    if cx <= EPS:
        lat += w * h
    if x1 >= L - EPS:
        lat += w * h
    if cy <= EPS:
        lat += l * h
    if y1 >= W - EPS:
        lat += l * h
    left_b = 0.0
    right_b = L
    front_b = 0.0
    back_b = W
    for k in range(pc):
        px0 = placed[k, 0]
        py0 = placed[k, 1]
        pz0 = placed[k, 2]
        px1 = px0 + placed[k, 3]
        py1 = py0 + placed[k, 4]
        pz1 = pz0 + placed[k, 5]
        if pz1 > cz + EPS:
            if py0 <= my < py1:
                if px1 <= cx + EPS and px1 > left_b:
                    left_b = px1
                if px0 >= x1 - EPS and px0 < right_b:
                    right_b = px0
            if px0 <= mx < px1:
                if py1 <= cy + EPS and py1 > front_b:
                    front_b = py1
                if py0 >= y1 - EPS and py0 < back_b:
                    back_b = py0
        oz = (z1 if z1 < pz1 else pz1) - (cz if cz > pz0 else pz0)
        if oz <= EPS:
            continue
        if abs(cx - px1) <= EPS or abs(x1 - px0) <= EPS:
            oy = (y1 if y1 < py1 else py1) - (cy if cy > py0 else py0)
            if oy > EPS:
                lat += oy * oz
        if abs(cy - py1) <= EPS or abs(y1 - py0) <= EPS:
            ox = (x1 if x1 < px1 else px1) - (cx if cx > px0 else px0)
            if ox > EPS:
                lat += ox * oz
    pen = 0.0
    g = cx - left_b
    if EPS < g < min_l_rem - EPS:
        pen += g / l
    g = right_b - x1
    if EPS < g < min_l_rem - EPS:
        pen += g / l
    g = cy - front_b
    if EPS < g < min_w_rem - EPS:
        pen += g / w
    g = back_b - y1
    if EPS < g < min_w_rem - EPS:
        pen += g / w
    return (1.0 - lat / (2.0 * (l + w) * h)) + pen


@njit(nogil=True)
def _exact_top_volume(pl, k, xb, yb, xu, yu):
    nx = 0
    for q in range(k):
        xb[nx] = pl[q, 0]
        xb[nx + 1] = pl[q, 0] + pl[q, 3]
        nx += 2
    ny = 0
    for q in range(k):
        yb[ny] = pl[q, 1]
        yb[ny + 1] = pl[q, 1] + pl[q, 4]
        ny += 2
    xs = np.sort(xb[:nx])
    ys = np.sort(yb[:ny])
    ux = 0
    for i in range(nx):
        if ux == 0 or xs[i] > xu[ux - 1] + 1e-9:
            xu[ux] = xs[i]
            ux += 1
    uy = 0
    for i in range(ny):
        if uy == 0 or ys[i] > yu[uy - 1] + 1e-9:
            yu[uy] = ys[i]
            uy += 1
    tot = 0.0
    for i in range(ux - 1):
        x0 = xu[i]
        x1 = xu[i + 1]
        cx = 0.5 * (x0 + x1)
        for j in range(uy - 1):
            y0 = yu[j]
            y1 = yu[j + 1]
            cy = 0.5 * (y0 + y1)
            top = 0.0
            for q in range(k):
                if pl[q, 0] < cx < pl[q, 0] + pl[q, 3] and pl[q, 1] < cy < pl[q, 1] + pl[q, 4]:
                    t = pl[q, 2] + pl[q, 5]
                    if t > top:
                        top = t
            tot += (x1 - x0) * (y1 - y0) * top
    return tot


@njit(nogil=True)
def _compute_metrics(place, vr, L, W, alpha, beta, pl, xb, yb, xu, yu):
    n = place.shape[0]
    nbm = -1.0
    for s in range(n):
        if place[s, 0] > nbm:
            nbm = place[s, 0]
    nb = int(nbm + 0.5) + 1 if nbm >= 0.0 else 1
    ne = nb - 1 if nb > 1 else 1
    csum = 0.0
    psum = 0.0
    for b in range(ne):
        k = 0
        vol = 0.0
        maxh = 0.0
        for s in range(n):
            if place[s, 0] >= 0.0 and int(place[s, 0] + 0.5) == b:
                for c in range(6):
                    pl[k, c] = place[s, 1 + c]
                vol += vr[int(place[s, 7] + 0.5)]
                t = place[s, 3] + place[s, 6]
                if t > maxh:
                    maxh = t
                k += 1
        if maxh > 0.0:
            csum += vol / (L * W * maxh)
        if k > 0:
            sh = _exact_top_volume(pl, k, xb, yb, xu, yu)
            if sh > 0.0:
                psum += vol / sh
    C = csum / ne
    P = psum / ne
    R = nb * (alpha * (1.0 - C) + beta * (1.0 - P))
    return R, C, P, float(nb)


@njit(nogil=True)
def _extract_live_state(
    b_act, ems, nems, vols, maxh, v_unpulled, n_unpulled,
    buf, buf_len, dims_f32, item_vols, L, W, H, min_dim, max_item_vol, s_out
):
    inv_binvol = 1.0 / (L * W * H)
    inv_l = np.float32(1.0 / L)
    inv_w = np.float32(1.0 / W)
    inv_h = np.float32(1.0 / H)
    inv_max_v = 1.0 / max_item_vol
    v_rem_n = v_unpulled * inv_binvol
    if v_rem_n > 1.0:
        v_rem_n = 1.0
    s_out[2] = np.float32(v_rem_n)
    if n_unpulled > 0:
        mv = (v_unpulled / float(n_unpulled)) * inv_max_v
        if mv > 1.0:
            mv = 1.0
        s_out[3] = np.float32(mv)
    else:
        s_out[3] = np.float32(0.0)

    if b_act < 0:
        s_out[0] = np.float32(0.0)
        s_out[1] = np.float32(0.0)
        s_out[4] = np.float32(1.0)
        s_out[5] = np.float32(1.0)
        s_out[6] = np.float32(1.0)
        s_out[7] = np.float32(0.0)
        s_out[8] = np.float32(1.0)
        s_out[9] = np.float32(1.0)
        s_out[10] = np.float32(1.0)
        s_out[11] = np.float32(0.0)
        s_out[12] = np.float32(0.0)
        s_out[13] = np.float32(0.0)
        s_out[14] = np.float32(0.0)
        s_out[15] = np.float32(1.0)
    else:
        s_out[0] = np.float32(vols[b_act] * inv_binvol)
        s_out[1] = np.float32(maxh[b_act]) * inv_h
        ne = nems[b_act]
        low_i = -1
        low_z = 1e18
        low_v = -1.0
        max1_i = -1
        max1_v = -1.0
        max1_z = 1e18
        max2_i = -1
        max2_v = -1.0
        max2_z = 1e18

        for i in range(ne):
            dx = ems[b_act, i, 1] - ems[b_act, i, 0]
            dy = ems[b_act, i, 3] - ems[b_act, i, 2]
            dz = ems[b_act, i, 5] - ems[b_act, i, 4]
            if dx < min_dim - EPS or dy < min_dim - EPS or dz < min_dim - EPS:
                continue
            ez = ems[b_act, i, 4]
            ev = dx * dy * dz
            if ez < low_z - EPS or (abs(ez - low_z) <= EPS and ev > low_v):
                low_z = ez
                low_v = ev
                low_i = i
            if ev > max1_v + EPS or (abs(ev - max1_v) <= EPS and ez < max1_z):
                max2_i = max1_i
                max2_v = max1_v
                max2_z = max1_z
                max1_i = i
                max1_v = ev
                max1_z = ez
            elif ev > max2_v + EPS or (abs(ev - max2_v) <= EPS and ez < max2_z):
                max2_i = i
                max2_v = ev
                max2_z = ez

        if low_i >= 0:
            s_out[4] = np.float32(ems[b_act, low_i, 1] - ems[b_act, low_i, 0]) * inv_l
            s_out[5] = np.float32(ems[b_act, low_i, 3] - ems[b_act, low_i, 2]) * inv_w
            s_out[6] = np.float32(ems[b_act, low_i, 5] - ems[b_act, low_i, 4]) * inv_h
            s_out[7] = np.float32(ems[b_act, low_i, 4]) * inv_h
        else:
            s_out[4] = np.float32(0.0)
            s_out[5] = np.float32(0.0)
            s_out[6] = np.float32(0.0)
            s_out[7] = np.float32(1.0)

        if max1_i >= 0:
            s_out[8] = np.float32(ems[b_act, max1_i, 1] - ems[b_act, max1_i, 0]) * inv_l
            s_out[9] = np.float32(ems[b_act, max1_i, 3] - ems[b_act, max1_i, 2]) * inv_w
            s_out[10] = np.float32(ems[b_act, max1_i, 5] - ems[b_act, max1_i, 4]) * inv_h
            s_out[11] = np.float32(ems[b_act, max1_i, 4]) * inv_h
        else:
            s_out[8] = np.float32(0.0)
            s_out[9] = np.float32(0.0)
            s_out[10] = np.float32(0.0)
            s_out[11] = np.float32(1.0)

        if max2_i >= 0:
            s_out[12] = np.float32(ems[b_act, max2_i, 1] - ems[b_act, max2_i, 0]) * inv_l
            s_out[13] = np.float32(ems[b_act, max2_i, 3] - ems[b_act, max2_i, 2]) * inv_w
            s_out[14] = np.float32(ems[b_act, max2_i, 5] - ems[b_act, max2_i, 4]) * inv_h
            s_out[15] = np.float32(ems[b_act, max2_i, 4]) * inv_h
        else:
            s_out[12] = np.float32(0.0)
            s_out[13] = np.float32(0.0)
            s_out[14] = np.float32(0.0)
            s_out[15] = np.float32(1.0)

    if buf_len > 0:
        vb = 0.0
        m0 = np.float32(0.0)
        m1 = np.float32(0.0)
        m2 = np.float32(0.0)
        for bi in range(buf_len):
            ji = buf[bi]
            vb += item_vols[ji]
            m0 += dims_f32[ji, 0]
            m1 += dims_f32[ji, 1]
            m2 += dims_f32[ji, 2]
        vbn = vb * inv_binvol
        if vbn > 1.0:
            vbn = 1.0
        inv_bl = np.float32(1.0 / float(buf_len))
        s_out[16] = np.float32(vbn)
        s_out[17] = m0 * inv_bl
        s_out[18] = m1 * inv_bl
        s_out[19] = m2 * inv_bl
    else:
        s_out[16] = np.float32(0.0)
        s_out[17] = np.float32(0.0)
        s_out[18] = np.float32(0.0)
        s_out[19] = np.float32(0.0)


@njit(nogil=True)
def _eval_query_mlp(s_in, qw1, qb1, qln_g, qln_b, qw2, qb2, hid_buf, q_ems):
    s_dim = qw1.shape[0]
    h_dim = qw1.shape[1]
    r_dim = qw2.shape[1]
    inv_sqrt_r = np.float32(1.0 / math.sqrt(float(r_dim)))
    mean = np.float32(0.0)
    for h in range(h_dim):
        acc = qb1[h]
        for i in range(s_dim):
            acc += s_in[i] * qw1[i, h]
        hid_buf[h] = acc
        mean += acc
    mean /= np.float32(h_dim)

    var = np.float32(0.0)
    for h in range(h_dim):
        d = hid_buf[h] - mean
        var += d * d
    var /= np.float32(h_dim)
    inv_std = np.float32(1.0 / math.sqrt(float(var) + 1e-5))

    for h in range(h_dim):
        xn = (hid_buf[h] - mean) * inv_std * qln_g[h] + qln_b[h]
        inner = SQRT_2_OVER_PI * (xn + np.float32(0.044715) * xn * xn * xn)
        hid_buf[h] = np.float32(0.5) * xn * (np.float32(1.0) + np.float32(math.tanh(float(inner))))

    for r in range(r_dim):
        acc = qb2[r]
        for h in range(h_dim):
            acc += hid_buf[h] * qw2[h, r]
        q_ems[r] = acc * inv_sqrt_r


@njit(nogil=True)
def _pull_logit(j, base, K_ems, q_ems, cap):
    r_dim = q_ems.shape[0]
    dot = np.float32(0.0)
    for r in range(r_dim):
        dot += K_ems[j, r] * q_ems[r]
    return cap * math.tanh(float(base[j] + dot))


@njit(nogil=True)
def _pull_logit_bal(j, base, K_ems, q_ems, bonus, cap):
    r_dim = q_ems.shape[0]
    dot = np.float32(0.0)
    for r in range(r_dim):
        dot += K_ems[j, r] * q_ems[r]
    return cap * math.tanh(float(base[j] + dot) + bonus)


@njit(nogil=True)
def _sort3_desc(a, b, c):
    if a < b:
        a, b = b, a
    if b < c:
        b, c = c, b
    if a < b:
        a, b = b, a
    return a, b, c


@njit(nogil=True)
def _push_unique_ori(cl, cw, ch, ori_dims, n_ori):
    for j in range(n_ori):
        if abs(ori_dims[j, 0] - cl) <= EPS and abs(ori_dims[j, 1] - cw) <= EPS and abs(ori_dims[j, 2] - ch) <= EPS:
            return n_ori
    ori_dims[n_ori, 0] = cl
    ori_dims[n_ori, 1] = cw
    ori_dims[n_ori, 2] = ch
    return n_ori + 1


@njit(nogil=True)
def _unique_orientations(l0, w0, h0, rot_mode, ori_dims):
    ori_dims[0, 0] = l0
    ori_dims[0, 1] = w0
    ori_dims[0, 2] = h0
    if rot_mode == 1:
        return 1
    if rot_mode == 2:
        if abs(l0 - w0) > EPS:
            ori_dims[1, 0] = w0
            ori_dims[1, 1] = l0
            ori_dims[1, 2] = h0
            return 2
        return 1
    n_ori = 1
    n_ori = _push_unique_ori(w0, l0, h0, ori_dims, n_ori)
    n_ori = _push_unique_ori(l0, h0, w0, ori_dims, n_ori)
    n_ori = _push_unique_ori(h0, l0, w0, ori_dims, n_ori)
    n_ori = _push_unique_ori(w0, h0, l0, ori_dims, n_ori)
    n_ori = _push_unique_ori(h0, w0, l0, ori_dims, n_ori)
    return n_ori


@njit(nogil=True)
def _rollout_episode(
    objs, base, K_ems, type_id, cnt_init, n_types, lam_bal, kappa_bal,
    qw1, qb1, qln_g, qln_b, qw2, qb2,
    place_logits, beta_place,
    L, W_bin, H, min_dim, min_sup, max_ems, max_item_vol, buf_cap, rot_mode,
    alpha, beta_cost, cap, deterministic, u_pull, u_place, record_trace,
    place_out, rec_s, rec_pull, rec_terms, rec_valid, rec_choice,
    ems, nems, placed, pcount, maxh, vols, b_ml, b_mw, b_mh, b_mv,
    tmp, tvol, keep, tscore, tidx, xs_a, ys_a, buf_b, lx, ly, ux, uy,
    item_vols, dims_f32, eff_l, eff_w, placed_flag, pulled, logits_pull,
    s_ems, hid_buf, q_ems, anch, ori_dims, buf,
    c_bpos, c_item, c_xyz, c_lwh, c_terms, c_J, slot_probs, cnt_rem, type_bonus
):
    binvol = L * W_bin * H
    inv_L = np.float32(1.0 / L)
    inv_W = np.float32(1.0 / W_bin)
    inv_H_f32 = np.float32(1.0 / H)
    inv_H = 1.0 / H
    state_dim = s_ems.shape[0]
    cavity_dim = q_ems.shape[0]
    n = objs.shape[1]
    max_ori = 1 if rot_mode == 1 else (2 if rot_mode == 2 else 6)
    max_slots = buf_cap * max_ori

    zm = place_logits[0] if place_logits[0] > place_logits[1] else place_logits[1]
    e0 = math.exp(place_logits[0] - zm)
    e1 = math.exp(place_logits[1] - zm)
    inv_s = 1.0 / (e0 + e1)
    w0 = e0 * inv_s
    w1 = e1 * inv_s

    use_bal = deterministic and (lam_bal != 0.0) and (n_types > 0)
    inv_n = 1.0 / float(n)
    kappa_sq = kappa_bal * kappa_bal
    if use_bal:
        for u in range(n_types):
            cnt_rem[u] = cnt_init[u]

    v_unpulled = 0.0
    min_l_rem = 1e9
    min_w_rem = 1e9
    for i in range(n):
        li = float(objs[0, i])
        wi = float(objs[1, i])
        hi = float(objs[2, i])
        vi = li * wi * hi
        item_vols[i] = vi
        v_unpulled += vi
        if rot_mode == 6:
            s1d, s2d, mn = _sort3_desc(li, wi, hi)
            dims_f32[i, 0] = np.float32(s1d) * inv_L
            dims_f32[i, 1] = np.float32(s2d) * inv_W
            dims_f32[i, 2] = np.float32(mn) * inv_H_f32
            el = mn
            ew = mn
        else:
            dims_f32[i, 0] = np.float32(li) * inv_L
            dims_f32[i, 1] = np.float32(wi) * inv_W
            dims_f32[i, 2] = np.float32(hi) * inv_H_f32
            if rot_mode == 2:
                mn = li if li < wi else wi
                el = mn
                ew = mn
            else:
                el = li
                ew = wi
        eff_l[i] = el
        eff_w[i] = ew
        if el < min_l_rem:
            min_l_rem = el
        if ew < min_w_rem:
            min_w_rem = ew
        placed_flag[i] = 0
        pulled[i] = 0

    dirty_min_l = False
    dirty_min_w = False
    n_unpulled = n
    pull_step = 0
    buf_len = 0
    for d_i in range(state_dim):
        s_ems[d_i] = np.float32(0.0)
    for r_i in range(cavity_dim):
        q_ems[r_i] = np.float32(0.0)

    nb = 0
    b_act = -1

    for t in range(n):
        while buf_len < buf_cap and n_unpulled > 0:
            _extract_live_state(
                b_act, ems, nems, vols, maxh, v_unpulled, n_unpulled,
                buf, buf_len, dims_f32, item_vols, L, W_bin, H, min_dim, max_item_vol, s_ems
            )
            _eval_query_mlp(s_ems, qw1, qb1, qln_g, qln_b, qw2, qb2, hid_buf, q_ems)

            if deterministic:
                if use_bal:
                    inv_nrem = 1.0 / float(n_unpulled)
                    for u in range(n_types):
                        cr = cnt_rem[u]
                        ci = cnt_init[u]
                        if cr > 0 and ci > 0:
                            ci_f = float(ci)
                            w_eb = (ci_f * ci_f) / (ci_f * ci_f + kappa_sq)
                            type_bonus[u] = lam_bal * w_eb * math.log((float(cr) * inv_nrem) / (ci_f * inv_n))
                        else:
                            type_bonus[u] = 0.0
                best_sc = -1e30
                best_j = -1
                for j in range(n):
                    if pulled[j] != 0:
                        continue
                    if use_bal:
                        sc = _pull_logit_bal(j, base, K_ems, q_ems, type_bonus[type_id[j]], cap)
                    else:
                        sc = _pull_logit(j, base, K_ems, q_ems, cap)
                    if sc > best_sc + 1e-12 or (abs(sc - best_sc) <= 1e-12 and (best_j < 0 or j < best_j)):
                        best_sc = sc
                        best_j = j
                pick_j = best_j
            else:
                mx = -1e30
                for j in range(n):
                    if pulled[j] != 0:
                        continue
                    sc = _pull_logit(j, base, K_ems, q_ems, cap)
                    logits_pull[j] = sc
                    if sc > mx:
                        mx = sc
                esum = 0.0
                for j in range(n):
                    if pulled[j] == 0:
                        e = math.exp(logits_pull[j] - mx)
                        logits_pull[j] = e
                        esum += e
                u = float(u_pull[pull_step]) * esum
                acc = 0.0
                pick_j = -1
                for j in range(n):
                    if pulled[j] == 0:
                        acc += logits_pull[j]
                        pick_j = j
                        if acc >= u:
                            break

            if record_trace:
                for d_i in range(state_dim):
                    rec_s[pull_step, d_i] = s_ems[d_i]
                rec_pull[pull_step] = pick_j

            pulled[pick_j] = 1
            if use_bal:
                cnt_rem[type_id[pick_j]] -= 1
            v_unpulled -= item_vols[pick_j]
            if v_unpulled < 0.0:
                v_unpulled = 0.0
            n_unpulled -= 1
            buf[buf_len] = pick_j
            buf_len += 1
            pull_step += 1

        if dirty_min_l:
            ml_tmp = 1e9
            for ii in range(n):
                if placed_flag[ii] == 0 and eff_l[ii] < ml_tmp:
                    ml_tmp = eff_l[ii]
            min_l_rem = ml_tmp if ml_tmp < 1e8 else min_dim
            dirty_min_l = False
        if dirty_min_w:
            mw_tmp = 1e9
            for ii in range(n):
                if placed_flag[ii] == 0 and eff_w[ii] < mw_tmp:
                    mw_tmp = eff_w[ii]
            min_w_rem = mw_tmp if mw_tmp < 1e8 else min_dim
            dirty_min_w = False

        chosen_b = -1
        chosen_slot = 0
        nc = 0
        for b in range(nb + 1):
            if b == nb:
                _init_bin_ems(ems, nems, b, L, W_bin, H)
                pcount[b] = 0
                maxh[b] = 0.0
                vols[b] = 0.0
                chosen_b = b
                j0 = buf[0]
                l0 = float(objs[0, j0])
                w0_it = float(objs[1, j0])
                h0 = float(objs[2, j0])
                c_bpos[0] = 0
                c_item[0] = j0
                c_xyz[0, 0] = 0.0
                c_xyz[0, 1] = 0.0
                c_xyz[0, 2] = 0.0
                if rot_mode == 6:
                    s1d, s2d, s3d = _sort3_desc(l0, w0_it, h0)
                    c_lwh[0, 0] = s1d
                    c_lwh[0, 1] = s2d
                    c_lwh[0, 2] = s3d
                else:
                    c_lwh[0, 0] = l0
                    c_lwh[0, 1] = w0_it
                    c_lwh[0, 2] = h0
                nc = 1
                chosen_slot = 0
                if record_trace:
                    for m in range(max_slots):
                        rec_valid[t, m] = False
                        rec_terms[t, m, 0] = 0.0
                        rec_terms[t, m, 1] = 0.0
                    rec_choice[t] = -1
                break

            vol_b = vols[b]
            nc = 0
            for bi in range(buf_len):
                j = buf[bi]
                l0 = float(objs[0, j])
                w0_it = float(objs[1, j])
                h0 = float(objs[2, j])
                v = item_vols[j]
                if v > b_mv[b] + EPS or vol_b + v > binvol + EPS:
                    continue
                dup = False
                if rot_mode == 6:
                    s1, s2, s3 = _sort3_desc(l0, w0_it, h0)
                    for prev in range(bi):
                        jp = buf[prev]
                        p1, p2, p3 = _sort3_desc(float(objs[0, jp]), float(objs[1, jp]), float(objs[2, jp]))
                        if abs(p1 - s1) <= EPS and abs(p2 - s2) <= EPS and abs(p3 - s3) <= EPS:
                            dup = True
                            break
                elif rot_mode == 2:
                    for prev in range(bi):
                        jp = buf[prev]
                        lp = float(objs[0, jp])
                        wp = float(objs[1, jp])
                        hp = float(objs[2, jp])
                        if abs(hp - h0) <= EPS and (
                            (abs(lp - l0) <= EPS and abs(wp - w0_it) <= EPS)
                            or (abs(lp - w0_it) <= EPS and abs(wp - l0) <= EPS)
                        ):
                            dup = True
                            break
                else:
                    for prev in range(bi):
                        jp = buf[prev]
                        if (
                            abs(float(objs[0, jp]) - l0) <= EPS
                            and abs(float(objs[1, jp]) - w0_it) <= EPS
                            and abs(float(objs[2, jp]) - h0) <= EPS
                        ):
                            dup = True
                            break
                if dup:
                    continue
                n_ori = _unique_orientations(l0, w0_it, h0, rot_mode, ori_dims)
                for oi in range(n_ori):
                    ol = ori_dims[oi, 0]
                    ow = ori_dims[oi, 1]
                    oh = ori_dims[oi, 2]
                    if ol > b_ml[b] + EPS or ow > b_mw[b] + EPS or oh > b_mh[b] + EPS:
                        continue
                    if not _best_low_anchor(ems[b], nems[b], ol, ow, oh, placed[b], pcount[b], min_sup, L, W_bin, xs_a, ys_a, anch):
                        continue
                    c_bpos[nc] = bi
                    c_item[nc] = j
                    c_xyz[nc, 0] = anch[0]
                    c_xyz[nc, 1] = anch[1]
                    c_xyz[nc, 2] = anch[2]
                    c_lwh[nc, 0] = ol
                    c_lwh[nc, 1] = ow
                    c_lwh[nc, 2] = oh
                    nc += 1

            if nc == 0:
                continue
            chosen_b = b
            if nc == 1:
                chosen_slot = 0
                if record_trace:
                    for m in range(max_slots):
                        rec_valid[t, m] = False
                        rec_terms[t, m, 0] = 0.0
                        rec_terms[t, m, 1] = 0.0
                    rec_choice[t] = -1
                break

            pc_b = pcount[b]
            mh_b = maxh[b]
            for m in range(nc):
                ax = c_xyz[m, 0]
                ay = c_xyz[m, 1]
                az = c_xyz[m, 2]
                li = c_lwh[m, 0]
                wi = c_lwh[m, 1]
                hi = c_lwh[m, 2]
                dh = (az + hi) - mh_b
                if dh < 0.0 or pc_b == 0:
                    dh = 0.0
                f0 = (az + dh) * inv_H
                f1 = _lateral_waste(ax, ay, az, li, wi, hi, L, W_bin, placed[b], pc_b, min_l_rem, min_w_rem)
                if rot_mode == 6:
                    gz = H - (az + hi)
                    if EPS < gz < min_l_rem - EPS:
                        f1 += gz / hi
                c_terms[m, 0] = f0
                c_terms[m, 1] = f1
                c_J[m] = w0 * f0 + w1 * f1

            if deterministic:
                best_m = 0
                best_J = c_J[0]
                for m in range(1, nc):
                    if c_J[m] < best_J - 1e-12 or (abs(c_J[m] - best_J) <= 1e-12 and c_bpos[m] < c_bpos[best_m]):
                        best_J = c_J[m]
                        best_m = m
                chosen_slot = best_m
            else:
                mean_J = 0.0
                for m in range(nc):
                    mean_J += c_J[m]
                mean_J /= float(nc)
                max_lg = -1e18
                inv_cap = 1.0 / cap
                for m in range(nc):
                    lg = -cap * math.tanh(beta_place * (c_J[m] - mean_J) * inv_cap)
                    slot_probs[m] = lg
                    if lg > max_lg:
                        max_lg = lg
                es = 0.0
                for m in range(nc):
                    slot_probs[m] = math.exp(slot_probs[m] - max_lg)
                    es += slot_probs[m]
                uc = float(u_place[t]) * es
                ac = 0.0
                chosen_slot = nc - 1
                for m in range(nc):
                    ac += slot_probs[m]
                    if ac >= uc:
                        chosen_slot = m
                        break

            if record_trace:
                for m in range(max_slots):
                    if m < nc:
                        rec_valid[t, m] = True
                        rec_terms[t, m, 0] = c_terms[m, 0]
                        rec_terms[t, m, 1] = c_terms[m, 1]
                    else:
                        rec_valid[t, m] = False
                        rec_terms[t, m, 0] = 0.0
                        rec_terms[t, m, 1] = 0.0
                rec_choice[t] = chosen_slot
            break

        if chosen_b == nb:
            nb += 1
        bpos = c_bpos[chosen_slot]
        j = c_item[chosen_slot]
        ax = c_xyz[chosen_slot, 0]
        ay = c_xyz[chosen_slot, 1]
        az = c_xyz[chosen_slot, 2]
        li = c_lwh[chosen_slot, 0]
        wi = c_lwh[chosen_slot, 1]
        hi = c_lwh[chosen_slot, 2]

        k = pcount[chosen_b]
        placed[chosen_b, k, 0] = ax
        placed[chosen_b, k, 1] = ay
        placed[chosen_b, k, 2] = az
        placed[chosen_b, k, 3] = li
        placed[chosen_b, k, 4] = wi
        placed[chosen_b, k, 5] = hi
        placed[chosen_b, k, 6] = float(j)
        pcount[chosen_b] = k + 1
        vols[chosen_b] += item_vols[j]
        if az + hi > maxh[chosen_b]:
            maxh[chosen_b] = az + hi
        b_act = chosen_b
        place_out[t, 0] = float(chosen_b)
        place_out[t, 1] = ax
        place_out[t, 2] = ay
        place_out[t, 3] = az
        place_out[t, 4] = li
        place_out[t, 5] = wi
        place_out[t, 6] = hi
        place_out[t, 7] = float(j)

        _update_bin_ems(ems, nems, chosen_b, ax, ay, az, li, wi, hi, H, max_ems, min_dim, binvol, tmp, tvol, keep, tscore, tidx)
        _update_bin_bounds(ems, nems, chosen_b, b_ml, b_mw, b_mh, b_mv)
        placed_flag[j] = 1
        if eff_l[j] <= min_l_rem + EPS:
            dirty_min_l = True
        if eff_w[j] <= min_w_rem + EPS:
            dirty_min_w = True
        for p in range(bpos, buf_len - 1):
            buf[p] = buf[p + 1]
        buf_len -= 1

    return _compute_metrics(place_out[:n], item_vols[:n], L, W_bin, alpha, beta_cost, buf_b, lx, ly, ux, uy)


@njit(nogil=True)
def _rollout_chunk(
    b0, b1, tid, objs_b, ib_map, base_b, K_ems_b, type_id_b, cnt_init_b, n_types_b, lam_bal, kappa_bal,
    qw1, qb1, qln_g, qln_b, qw2, qb2,
    place_logits, beta_place,
    L, W_bin, H, min_dim, min_sup, max_ems, max_item_vol, buf_cap, rot_mode,
    alpha, beta_cost, cap, deterministic, u_pull_b, u_place_b, record_trace,
    out, rec_s, rec_pull, rec_terms, rec_valid, rec_choice, du1,
    p_place, p_ems, p_nems, p_placed, p_pcount, p_maxh, p_vols,
    p_ml, p_mw, p_mh, p_mv,
    p_tmp, p_tvol, p_keep, p_tscore, p_tidx, p_xsa, p_ysa, p_bufb, p_lx, p_ly, p_ux, p_uy,
    ep_ivols, ep_dims32, ep_effl, ep_effw, ep_pflag, ep_pulled, ep_logits,
    ep_sems, ep_hid, ep_qems, ep_anch, ep_orid, ep_buf,
    ep_cbpos, ep_citem, ep_cxyz, ep_clwh, ep_cterms, ep_cJ, ep_sprob, ep_cnt_rem, ep_tbonus
):
    n = base_b.shape[1]
    use_types = deterministic and (lam_bal != 0.0)
    for b in range(b0, b1):
        ib = ib_map[b]
        u_p = u_pull_b[b] if not deterministic else du1
        u_c = u_place_b[b] if not deterministic else du1
        rs_b = rec_s[b] if record_trace else rec_s[0]
        rp_b = rec_pull[b] if record_trace else rec_pull[0]
        rt_b = rec_terms[b] if record_trace else rec_terms[0]
        rv_b = rec_valid[b] if record_trace else rec_valid[0]
        rc_b = rec_choice[b] if record_trace else rec_choice[0]
        tid_b = type_id_b[ib] if use_types else type_id_b[0]
        cnt_b = cnt_init_b[ib] if use_types else cnt_init_b[0]
        nt_b = int(n_types_b[ib]) if use_types else 0
        r, c, p_rat, kb = _rollout_episode(
            objs_b[ib], base_b[b], K_ems_b[b], tid_b, cnt_b, nt_b, lam_bal, kappa_bal,
            qw1, qb1, qln_g, qln_b, qw2, qb2,
            place_logits, beta_place,
            L, W_bin, H, min_dim, min_sup, max_ems, max_item_vol, buf_cap, rot_mode,
            alpha, beta_cost, cap, deterministic, u_p, u_c, record_trace,
            p_place[tid, :n], rs_b, rp_b, rt_b, rv_b, rc_b,
            p_ems[tid], p_nems[tid], p_placed[tid], p_pcount[tid], p_maxh[tid], p_vols[tid],
            p_ml[tid], p_mw[tid], p_mh[tid], p_mv[tid],
            p_tmp[tid], p_tvol[tid], p_keep[tid], p_tscore[tid], p_tidx[tid],
            p_xsa[tid], p_ysa[tid], p_bufb[tid], p_lx[tid], p_ly[tid], p_ux[tid], p_uy[tid],
            ep_ivols[tid], ep_dims32[tid], ep_effl[tid], ep_effw[tid], ep_pflag[tid], ep_pulled[tid], ep_logits[tid],
            ep_sems[tid], ep_hid[tid], ep_qems[tid], ep_anch[tid], ep_orid[tid], ep_buf[tid],
            ep_cbpos[tid], ep_citem[tid], ep_cxyz[tid], ep_clwh[tid], ep_cterms[tid], ep_cJ[tid], ep_sprob[tid],
            ep_cnt_rem[tid], ep_tbonus[tid]
        )
        out[b, 0] = r
        out[b, 1] = c
        out[b, 2] = p_rat
        out[b, 3] = kb


class RolloutScratchPool:
    def __init__(
        self,
        max_threads: int,
        max_n: int,
        max_ems: int,
        buf_cap: int,
        state_dim: int,
        state_hidden: int,
        cavity_dim: int,
        max_batch: int,
    ):
        T = max_threads
        mb = max_n + 2
        tcap = max_ems * 6 + 16
        max_slots = buf_cap * 6
        self.max_threads = T
        self.max_n = max_n
        self.max_batch = max_batch
        self.max_slots = max_slots

        self.place = np.empty((T, max_n, 8), np.float64)
        self.ems = np.empty((T, mb, max_ems + 1, 6), np.float64)
        self.nems = np.zeros((T, mb), np.int64)
        self.placed = np.empty((T, mb, max_n, 7), np.float64)
        self.pcount = np.zeros((T, mb), np.int64)
        self.maxh = np.zeros((T, mb), np.float64)
        self.vols = np.zeros((T, mb), np.float64)
        self.b_ml = np.zeros((T, mb), np.float64)
        self.b_mw = np.zeros((T, mb), np.float64)
        self.b_mh = np.zeros((T, mb), np.float64)
        self.b_mv = np.zeros((T, mb), np.float64)
        self.tmp = np.empty((T, tcap, 6), np.float64)
        self.tvol = np.empty((T, tcap), np.float64)
        self.keep = np.empty((T, tcap), np.uint8)
        self.tscore = np.empty((T, tcap), np.float64)
        self.tidx = np.empty((T, tcap), np.int64)
        self.xs_a = np.empty((T, 4 * max_n + 16), np.float64)
        self.ys_a = np.empty((T, 4 * max_n + 16), np.float64)
        self.buf_b = np.empty((T, max_n + 16, 6), np.float64)
        self.lx = np.empty((T, 2 * max_n + 16), np.float64)
        self.ly = np.empty((T, 2 * max_n + 16), np.float64)
        self.ux = np.empty((T, 2 * max_n + 16), np.float64)
        self.uy = np.empty((T, 2 * max_n + 16), np.float64)

        self.ep_ivols = np.empty((T, max_n), np.float64)
        self.ep_dims32 = np.empty((T, max_n, 3), np.float32)
        self.ep_effl = np.empty((T, max_n), np.float64)
        self.ep_effw = np.empty((T, max_n), np.float64)
        self.ep_pflag = np.empty((T, max_n), np.uint8)
        self.ep_pulled = np.empty((T, max_n), np.uint8)
        self.ep_logits = np.empty((T, max_n), np.float64)
        self.ep_sems = np.empty((T, state_dim), np.float32)
        self.ep_hid = np.empty((T, state_hidden), np.float32)
        self.ep_qems = np.empty((T, cavity_dim), np.float32)
        self.ep_anch = np.empty((T, 4), np.float64)
        self.ep_orid = np.empty((T, 6, 3), np.float64)
        self.ep_buf = np.empty((T, buf_cap), np.int64)
        self.ep_cbpos = np.empty((T, max_slots), np.int64)
        self.ep_citem = np.empty((T, max_slots), np.int64)
        self.ep_cxyz = np.empty((T, max_slots, 3), np.float64)
        self.ep_clwh = np.empty((T, max_slots, 3), np.float64)
        self.ep_cterms = np.empty((T, max_slots, 2), np.float64)
        self.ep_cJ = np.empty((T, max_slots), np.float64)
        self.ep_sprob = np.empty((T, max_slots), np.float64)
        self.ep_cnt_rem = np.empty((T, max_n), np.int64)
        self.ep_tbonus = np.empty((T, max_n), np.float64)

        self.du1 = np.zeros(1, np.float64)
        self.d_tid = np.zeros((1, 1), np.int64)
        self.d_cnt = np.zeros((1, 1), np.int64)
        self.d_ntypes = np.zeros(1, np.int64)
        self.b_out = np.empty((max_batch, 4), np.float64)
        self.b_recs = np.empty((max_batch, max_n, state_dim), np.float32)
        self.b_recp = np.empty((max_batch, max_n), np.int64)
        self.b_rect = np.empty((max_batch, max_n, max_slots, 2), np.float32)
        self.b_recv = np.empty((max_batch, max_n, max_slots), np.bool_)
        self.b_recc = np.empty((max_batch, max_n), np.int64)
        self.d_recs = np.empty((1, 1, 1), np.float32)
        self.d_recp = np.empty((1, 1), np.int64)
        self.d_rect = np.empty((1, 1, 1, 1), np.float32)
        self.d_recv = np.empty((1, 1, 1), np.bool_)
        self.d_recc = np.empty((1, 1), np.int64)
        self.ib_map = np.empty(max(2048, max_batch), np.int64)


def _get_thread_count() -> int:
    return max(1, min(32, numba.get_num_threads()))


def _get_scratch(cfg: Config, n_items: int, batch_size: int) -> RolloutScratchPool:
    n_threads = _get_thread_count()
    max_n = max(520, int(n_items) + 16)
    max_b = max(512, int(batch_size))
    key = (
        n_threads,
        max_n,
        int(cfg.max_ems),
        int(cfg.buffer_size),
        int(cfg.state_dim),
        int(cfg.state_hidden),
        int(cfg.cavity_dim),
        max_b,
    )
    pool = _SCRATCH_CACHE.get(key)
    if pool is None:
        pool = RolloutScratchPool(*key)
        _SCRATCH_CACHE[key] = pool
    return pool


def _get_executor() -> ThreadPoolExecutor:
    global _TPOOL
    if _TPOOL is None:
        _TPOOL = ThreadPoolExecutor(max_workers=_get_thread_count())
    return _TPOOL


def _group_box_types_batch(objs_b: np.ndarray, rot_mode: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    b_sz, _, n = objs_b.shape
    type_id_b = np.empty((b_sz, n), dtype=np.int64)
    cnt_init_b = np.zeros((b_sz, n), dtype=np.int64)
    n_types_b = np.empty(b_sz, dtype=np.int64)
    for b in range(b_sz):
        x1 = objs_b[b]
        x_in = -np.sort(-x1, axis=0) if rot_mode == 6 else x1
        q0 = np.rint(x_in[0] * 1000.0).astype(np.int64)
        q1 = np.rint(x_in[1] * 1000.0).astype(np.int64)
        q2 = np.rint(x_in[2] * 1000.0).astype(np.int64)
        key = (q0 * 1000003 + q1) * 1000033 + q2
        _, _, inv, cnt = np.unique(key, return_index=True, return_inverse=True, return_counts=True)
        u_cnt = len(cnt)
        type_id_b[b] = inv
        cnt_init_b[b, :u_cnt] = cnt
        n_types_b[b] = u_cnt
    return type_id_b, cnt_init_b, n_types_b


def rollout_batch(
    objs_b: np.ndarray,
    base_b: np.ndarray,
    K_ems_b: np.ndarray,
    rollout_params: tuple,
    cfg: Config,
    deterministic: bool,
    u_pull: Optional[np.ndarray],
    u_place: Optional[np.ndarray],
    record_trace: bool,
    lam_bal: Optional[float] = None,
):
    qw1, qb1, qln_g, qln_b, qw2, qb2, place_logits, beta_place = rollout_params
    B, n = base_b.shape
    max_ori = 1 if cfg.rot_mode == 1 else (2 if cfg.rot_mode == 2 else 6)
    max_slots = cfg.buffer_size * max_ori
    pool = _get_scratch(cfg, n, B)
    lb = float(cfg.lam_bal if lam_bal is None else lam_bal) if deterministic else 0.0

    out = pool.b_out[:B] if B <= pool.max_batch else np.empty((B, 4), np.float64)
    if record_trace:
        rec_s = pool.b_recs[:B, :n]
        rec_pull = pool.b_recp[:B, :n]
        rec_terms = pool.b_rect[:B, :n, :max_slots]
        rec_valid = pool.b_recv[:B, :n, :max_slots]
        rec_choice = pool.b_recc[:B, :n]
    else:
        rec_s, rec_pull = pool.d_recs, pool.d_recp
        rec_terms, rec_valid, rec_choice = pool.d_rect, pool.d_recv, pool.d_recc

    if u_pull is None:
        u_pull = pool.du1.reshape(1, 1)
    if u_place is None:
        u_place = pool.du1.reshape(1, 1)

    if deterministic and lb != 0.0:
        type_id_b, cnt_init_b, n_types_b = _group_box_types_batch(objs_b, int(cfg.rot_mode))
    else:
        type_id_b, cnt_init_b, n_types_b = pool.d_tid, pool.d_cnt, pool.d_ntypes

    n_inst = objs_b.shape[0]
    m_rep = max(1, B // n_inst) if B > n_inst else 1
    ib_map = pool.ib_map[:B] if B <= len(pool.ib_map) else np.empty(B, np.int64)
    if B > n_inst:
        np.floor_divide(np.arange(B, dtype=np.int64), m_rep, out=ib_map)
    else:
        ib_map[:] = np.arange(B, dtype=np.int64)

    max_item_vol = float(cfg.box_max ** 3)
    args_common = (
        objs_b, ib_map, base_b, K_ems_b, type_id_b, cnt_init_b, n_types_b, lb, float(cfg.kappa_bal),
        qw1, qb1, qln_g, qln_b, qw2, qb2,
        place_logits, float(beta_place),
        float(cfg.bin_l), float(cfg.bin_w), float(cfg.bin_h), float(cfg.box_min),
        float(cfg.min_support), int(cfg.max_ems), max_item_vol, int(cfg.buffer_size),
        int(cfg.rot_mode), float(cfg.alpha), float(cfg.beta), float(cfg.logit_cap),
        bool(deterministic), u_pull, u_place, bool(record_trace),
        out, rec_s, rec_pull, rec_terms, rec_valid, rec_choice, pool.du1,
        pool.place, pool.ems, pool.nems, pool.placed, pool.pcount, pool.maxh, pool.vols,
        pool.b_ml, pool.b_mw, pool.b_mh, pool.b_mv,
        pool.tmp, pool.tvol, pool.keep, pool.tscore, pool.tidx,
        pool.xs_a, pool.ys_a, pool.buf_b, pool.lx, pool.ly, pool.ux, pool.uy,
        pool.ep_ivols, pool.ep_dims32, pool.ep_effl, pool.ep_effw, pool.ep_pflag, pool.ep_pulled, pool.ep_logits,
        pool.ep_sems, pool.ep_hid, pool.ep_qems, pool.ep_anch, pool.ep_orid, pool.ep_buf,
        pool.ep_cbpos, pool.ep_citem, pool.ep_cxyz, pool.ep_clwh, pool.ep_cterms, pool.ep_cJ, pool.ep_sprob,
        pool.ep_cnt_rem, pool.ep_tbonus,
    )

    nt = min(pool.max_threads, B)
    if nt <= 1:
        _rollout_chunk(0, B, 0, *args_common)
    else:
        tpool = _get_executor()
        if len(_rollout_chunk.signatures) == 0:
            _rollout_chunk(0, 1, 0, *args_common)
            if B > 1:
                rem = B - 1
                nt_r = min(nt, rem)
                futs = []
                for ti in range(nt_r):
                    s0 = 1 + (rem * ti) // nt_r
                    s1 = 1 + (rem * (ti + 1)) // nt_r
                    if s1 > s0:
                        futs.append(tpool.submit(_rollout_chunk, s0, s1, ti, *args_common))
                for f in futs:
                    f.result()
        else:
            futs = []
            for ti in range(nt):
                s0 = (B * ti) // nt
                s1 = (B * (ti + 1)) // nt
                if s1 > s0:
                    futs.append(tpool.submit(_rollout_chunk, s0, s1, ti, *args_common))
            for f in futs:
                f.result()

    if not record_trace:
        out = out.copy()
    return out, rec_s, rec_pull, rec_terms, rec_valid, rec_choice


class SetEncoderBlock(nn.Module):
    def __init__(self, d: int, heads: int, ffn_mult: int, seed: int, offset: int):
        super().__init__()
        self.heads = heads
        self.head_dim = d // heads
        seed_module(seed, offset)
        self.norm1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Linear(d, d)
        self.norm2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, ffn_mult * d),
            nn.GELU(approximate="tanh"),
            nn.Linear(ffn_mult * d, d),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        qkv = self.qkv(self.norm1(x)).reshape(b, n, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        att = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])
        h = x + self.out(att.transpose(1, 2).reshape(b, n, d))
        return h + self.ffn(self.norm2(h))


class ClosedLoopPacker(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        d = int(cfg.hidden_dim)
        self.d = d
        self.heads = int(cfg.num_heads)
        self.rot_mode = int(cfg.rot_mode)
        self.cap = float(cfg.logit_cap)
        self.scale = 1.0 / math.sqrt(d)
        self.cavity_scale = 1.0 / math.sqrt(float(cfg.cavity_dim))
        self.register_buffer(
            "inv_bin",
            torch.tensor([1.0 / cfg.bin_l, 1.0 / cfg.bin_w, 1.0 / cfg.bin_h], dtype=torch.float32).view(1, 3, 1),
            persistent=False,
        )

        seed = int(cfg.seed)
        seed_module(seed, 10)
        self.stem = nn.Sequential(
            nn.Linear(3, d),
            nn.LayerNorm(d),
            nn.GELU(approximate="tanh"),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )
        self.enc = nn.ModuleList(
            [SetEncoderBlock(d, self.heads, int(cfg.ffn_mult), seed, 100 + 20 * i) for i in range(int(cfg.num_layers))]
        )
        seed_module(seed, 200)
        self.key_proj = nn.Sequential(nn.Linear(d, d, bias=False), nn.LayerNorm(d))
        seed_module(seed, 300)
        self.global_query = nn.Sequential(
            nn.Linear(d, d),
            nn.LayerNorm(d),
            nn.GELU(approximate="tanh"),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )
        seed_module(seed, 400)
        self.cavity_key = nn.Sequential(
            nn.Linear(d, int(cfg.cavity_dim), bias=False),
            nn.LayerNorm(int(cfg.cavity_dim)),
        )
        seed_module(seed, 450)
        self.state_fc1 = nn.Linear(int(cfg.state_dim), int(cfg.state_hidden))
        self.state_ln1 = nn.LayerNorm(int(cfg.state_hidden))
        self.state_fc2 = nn.Linear(int(cfg.state_hidden), int(cfg.cavity_dim))
        with torch.no_grad():
            self.state_fc2.weight.normal_(0.0, 0.02)
            self.state_fc2.bias.zero_()

        self.place_logits = nn.Parameter(torch.tensor([math.log(0.70), math.log(0.30)], dtype=torch.float32))
        self.place_beta_raw = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

    def beta(self) -> torch.Tensor:
        return 1.0 + 29.0 * torch.sigmoid(self.place_beta_raw)

    def omega(self) -> np.ndarray:
        with torch.no_grad():
            w = F.softmax(self.place_logits, dim=-1).cpu().numpy()
        return w

    def export_rollout_params(self) -> tuple:
        qw1 = np.ascontiguousarray(self.state_fc1.weight.detach().cpu().numpy().T, dtype=np.float32)
        qb1 = np.ascontiguousarray(self.state_fc1.bias.detach().cpu().numpy(), dtype=np.float32)
        qln_g = np.ascontiguousarray(self.state_ln1.weight.detach().cpu().numpy(), dtype=np.float32)
        qln_b = np.ascontiguousarray(self.state_ln1.bias.detach().cpu().numpy(), dtype=np.float32)
        qw2 = np.ascontiguousarray(self.state_fc2.weight.detach().cpu().numpy().T, dtype=np.float32)
        qb2 = np.ascontiguousarray(self.state_fc2.bias.detach().cpu().numpy(), dtype=np.float32)
        pl = np.ascontiguousarray(self.place_logits.detach().cpu().numpy(), dtype=np.float64)
        beta_v = float(self.beta().detach().cpu().item())
        return qw1, qb1, qln_g, qln_b, qw2, qb2, pl, beta_v

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.rot_mode == 6:
            x = torch.sort(x, dim=1, descending=True).values
        dims_in = (x * self.inv_bin).transpose(1, 2).contiguous()
        h = self.stem(dims_in)
        for layer in self.enc:
            h = layer(h)
        g0 = h.mean(dim=1)
        keys = self.key_proj(h)
        q = self.global_query(g0)
        base = torch.einsum("bnd,bd->bn", keys, q) * self.scale
        cavity_keys = self.cavity_key(h)
        return base, cavity_keys

    def _pull_logp_entropy_core(
        self,
        base_flat: torch.Tensor,
        keys_flat: torch.Tensor,
        rec_s: torch.Tensor,
        rec_pull: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, n = base_flat.shape
        hid = F.gelu(self.state_ln1(self.state_fc1(rec_s)), approximate="tanh")
        q_live = self.state_fc2(hid) * self.cavity_scale
        raw = base_flat.unsqueeze(1) + torch.einsum("bnr,btr->btn", keys_flat, q_live)
        logits = self.cap * torch.tanh(raw)
        step_ids = torch.arange(n, device=base_flat.device, dtype=torch.long)
        inv_pos = torch.empty_like(rec_pull)
        inv_pos.scatter_(1, rec_pull, step_ids.unsqueeze(0).expand(b, n))
        valid = inv_pos.unsqueeze(1) >= step_ids.view(1, n, 1)
        masked_logits = logits.masked_fill(~valid, float("-inf"))
        logp = F.log_softmax(masked_logits, dim=-1)
        probs = logp.exp()
        chosen_lp = logp.gather(-1, rec_pull.unsqueeze(-1)).squeeze(-1).sum(dim=1)
        ent = -(probs * logp.masked_fill(~valid, 0.0)).sum(dim=-1).mean()
        return chosen_lp, ent

    def pull_logp_entropy(
        self,
        base_flat: torch.Tensor,
        keys_flat: torch.Tensor,
        rec_s: torch.Tensor,
        rec_pull: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        b, n = base_flat.shape
        if n > 220 and b > 64:
            lps, ents = [], []
            for b0 in range(0, b, 64):
                b1 = min(b, b0 + 64)
                lp_i, ent_i = self._pull_logp_entropy_core(
                    base_flat[b0:b1], keys_flat[b0:b1], rec_s[b0:b1], rec_pull[b0:b1]
                )
                lps.append(lp_i)
                ents.append(ent_i * float(b1 - b0))
            return torch.cat(lps, dim=0), torch.stack(ents).sum() / float(b)
        return self._pull_logp_entropy_core(base_flat, keys_flat, rec_s, rec_pull)

    def place_logp_entropy(
        self,
        rec_terms: torch.Tensor,
        rec_valid: torch.Tensor,
        rec_choice: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        omega = F.softmax(self.place_logits, dim=-1)
        J = torch.einsum("bnsf,f->bns", rec_terms, omega)
        beta_v = self.beta()
        v_f = rec_valid.float()
        mean_J = (J * v_f).sum(dim=-1, keepdim=True) / v_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
        logits = -self.cap * torch.tanh(beta_v * (J - mean_J) / self.cap)
        active = rec_choice >= 0
        safe_valid = rec_valid.clone()
        safe_valid[..., 0] = safe_valid[..., 0] | (~active)
        logits = logits.masked_fill(~safe_valid, float("-inf"))
        logp = F.log_softmax(logits, dim=-1)
        probs = logp.exp()
        chosen_lp = logp.gather(-1, rec_choice.clamp_min(0).unsqueeze(-1)).squeeze(-1) * active.float()
        ent_step = -(probs * logp.masked_fill(~safe_valid, 0.0)).sum(dim=-1) * active.float()
        return chosen_lp.sum(dim=1), ent_step.sum() / active.float().sum().clamp_min(1.0)


def _np_layer_norm(x: np.ndarray, g: np.ndarray, b: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    m = x.mean(-1, keepdims=True)
    v = ((x - m) ** 2).mean(-1, keepdims=True)
    return (x - m) / np.sqrt(v + np.float32(eps)) * g + b


def _np_gelu(x: np.ndarray) -> np.ndarray:
    return np.float32(0.5) * x * (np.float32(1.0) + np.tanh(SQRT_2_OVER_PI * (x + np.float32(0.044715) * x * x * x)))


class FastNumpyPacker:
    def __init__(self, model: ClosedLoopPacker):
        sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()}
        self.cfg = model.cfg
        self.d = int(model.d)
        self.heads = int(model.heads)
        self.rot_mode = int(model.rot_mode)
        self.scale = np.float32(1.0 / math.sqrt(self.d))
        self.inv_bin = np.array([1.0 / self.cfg.bin_l, 1.0 / self.cfg.bin_w, 1.0 / self.cfg.bin_h], dtype=np.float32)
        self.qw1, self.qb1, self.qln_g, self.qln_b, self.qw2, self.qb2, self.place_logits, self.beta_place = (
            model.export_rollout_params()
        )

        tr = lambda k: np.ascontiguousarray(sd[k].T)
        self.s0w, self.s0b = tr("stem.0.weight"), sd["stem.0.bias"]
        self.s1g, self.s1b = sd["stem.1.weight"], sd["stem.1.bias"]
        self.s3w, self.s3b = tr("stem.3.weight"), sd["stem.3.bias"]
        self.s4g, self.s4b = sd["stem.4.weight"], sd["stem.4.bias"]
        self.layers = []
        for i in range(len(model.enc)):
            p = f"enc.{i}."
            self.layers.append(
                (
                    sd[p + "norm1.weight"],
                    sd[p + "norm1.bias"],
                    tr(p + "qkv.weight"),
                    tr(p + "out.weight"),
                    sd[p + "out.bias"],
                    sd[p + "norm2.weight"],
                    sd[p + "norm2.bias"],
                    tr(p + "ffn.0.weight"),
                    sd[p + "ffn.0.bias"],
                    tr(p + "ffn.2.weight"),
                    sd[p + "ffn.2.bias"],
                )
            )
        self.kw, self.kg, self.kb = tr("key_proj.0.weight"), sd["key_proj.1.weight"], sd["key_proj.1.bias"]
        self.q0w, self.q0b = tr("global_query.0.weight"), sd["global_query.0.bias"]
        self.q1g, self.q1b = sd["global_query.1.weight"], sd["global_query.1.bias"]
        self.q3w, self.q3b = tr("global_query.3.weight"), sd["global_query.3.bias"]
        self.q4g, self.q4b = sd["global_query.4.weight"], sd["global_query.4.bias"]
        self.ck_w = tr("cavity_key.0.weight")
        self.ck_g, self.ck_b = sd["cavity_key.1.weight"], sd["cavity_key.1.bias"]

    def _encode_with_types(self, x1: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        n = x1.shape[1]
        x_in = -np.sort(-x1, axis=0) if self.rot_mode == 6 else x1
        d0 = (x_in[0] * self.inv_bin[0]).astype(np.float32)
        d1 = (x_in[1] * self.inv_bin[1]).astype(np.float32)
        d2 = (x_in[2] * self.inv_bin[2]).astype(np.float32)
        q0 = np.rint(x_in[0] * 1000.0).astype(np.int64)
        q1 = np.rint(x_in[1] * 1000.0).astype(np.int64)
        q2 = np.rint(x_in[2] * 1000.0).astype(np.int64)
        key = (q0 * 1000003 + q1) * 1000033 + q2
        _, first, inv, cnt = np.unique(key, return_index=True, return_inverse=True, return_counts=True)
        dims_u = np.ascontiguousarray(np.stack([d0[first], d1[first], d2[first]], axis=1))

        u_cnt = dims_u.shape[0]
        h_cnt = self.heads
        dh = self.d // h_cnt
        h = _np_gelu(_np_layer_norm(dims_u @ self.s0w + self.s0b, self.s1g, self.s1b))
        h = _np_layer_norm(h @ self.s3w + self.s3b, self.s4g, self.s4b)
        cntf = cnt.astype(np.float32)
        bias = np.log(cntf)[None, None, :]
        sa = np.float32(1.0 / math.sqrt(dh))
        for n1g, n1b, wqkv, wo, bo, n2g, n2b, f1w, f1b, f2w, f2b in self.layers:
            qkv = (_np_layer_norm(h, n1g, n1b) @ wqkv).reshape(u_cnt, 3, h_cnt, dh)
            qh = qkv[:, 0].transpose(1, 0, 2)
            kh = qkv[:, 1].transpose(1, 0, 2)
            vh = qkv[:, 2].transpose(1, 0, 2)
            att = (qh @ kh.transpose(0, 2, 1)) * sa + bias
            att -= att.max(axis=-1, keepdims=True)
            np.exp(att, out=att)
            att /= att.sum(axis=-1, keepdims=True)
            ctx = (att @ vh).transpose(1, 0, 2).reshape(u_cnt, self.d)
            h = h + (ctx @ wo + bo)
            h = h + (_np_gelu(_np_layer_norm(h, n2g, n2b) @ f1w + f1b) @ f2w + f2b)

        g0 = (h * cntf[:, None]).sum(axis=0) / np.float32(n)
        keys_u = _np_layer_norm(h @ self.kw, self.kg, self.kb)
        q_h = _np_gelu(_np_layer_norm(g0[None, :] @ self.q0w + self.q0b, self.q1g, self.q1b))
        q = _np_layer_norm(q_h @ self.q3w + self.q3b, self.q4g, self.q4b).reshape(-1)
        base_u = (keys_u @ q) * self.scale
        base = np.ascontiguousarray(base_u[inv], dtype=np.float32)
        k_u = _np_layer_norm(h @ self.ck_w, self.ck_g, self.ck_b)
        k_ems = np.ascontiguousarray(k_u[inv, :], dtype=np.float32)
        return base, k_ems, np.ascontiguousarray(inv, dtype=np.int64), np.ascontiguousarray(cnt, dtype=np.int64)

    def encode_instance(self, x1: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        base, k_ems, _, _ = self._encode_with_types(x1)
        return base, k_ems

    def pack(
        self,
        x1: np.ndarray,
        place_out: Optional[np.ndarray] = None,
        lam_bal: Optional[float] = None,
    ) -> Tuple[Dict[str, float], np.ndarray]:
        x64 = np.ascontiguousarray(x1, dtype=np.float64)
        base, k_ems, type_id, cnt_init = self._encode_with_types(x64)
        n = x64.shape[1]
        pool = _get_scratch(self.cfg, n, 1)
        pl = np.empty((n, 8), dtype=np.float64) if place_out is None else place_out
        lb = float(self.cfg.lam_bal if lam_bal is None else lam_bal)
        r, c, p_rat, kb = _rollout_episode(
            x64, base, k_ems, type_id, cnt_init, len(cnt_init), lb, float(self.cfg.kappa_bal),
            self.qw1, self.qb1, self.qln_g, self.qln_b, self.qw2, self.qb2,
            self.place_logits, float(self.beta_place),
            float(self.cfg.bin_l), float(self.cfg.bin_w), float(self.cfg.bin_h), float(self.cfg.box_min),
            float(self.cfg.min_support), int(self.cfg.max_ems), float(self.cfg.box_max ** 3),
            int(self.cfg.buffer_size), int(self.rot_mode), float(self.cfg.alpha), float(self.cfg.beta),
            float(self.cfg.logit_cap), True, pool.du1, pool.du1, False,
            pl, pool.d_recs[0], pool.d_recp[0], pool.d_rect[0], pool.d_recv[0], pool.d_recc[0],
            pool.ems[0], pool.nems[0], pool.placed[0], pool.pcount[0], pool.maxh[0], pool.vols[0],
            pool.b_ml[0], pool.b_mw[0], pool.b_mh[0], pool.b_mv[0],
            pool.tmp[0], pool.tvol[0], pool.keep[0], pool.tscore[0], pool.tidx[0],
            pool.xs_a[0], pool.ys_a[0], pool.buf_b[0], pool.lx[0], pool.ly[0], pool.ux[0], pool.uy[0],
            pool.ep_ivols[0], pool.ep_dims32[0], pool.ep_effl[0], pool.ep_effw[0],
            pool.ep_pflag[0], pool.ep_pulled[0], pool.ep_logits[0],
            pool.ep_sems[0], pool.ep_hid[0], pool.ep_qems[0], pool.ep_anch[0], pool.ep_orid[0], pool.ep_buf[0],
            pool.ep_cbpos[0], pool.ep_citem[0], pool.ep_cxyz[0], pool.ep_clwh[0],
            pool.ep_cterms[0], pool.ep_cJ[0], pool.ep_sprob[0], pool.ep_cnt_rem[0], pool.ep_tbonus[0],
        )
        return {"R": float(r), "C": float(c), "P": float(p_rat), "bins": int(round(kb))}, pl


def verify_placements(place: np.ndarray, orig_objs: np.ndarray, cfg: Config) -> int:
    L, W, H = float(cfg.bin_l), float(cfg.bin_w), float(cfg.bin_h)
    min_sup = float(cfg.min_support)
    rot_mode = int(cfg.rot_mode)
    viol = 0
    seen = set()
    for row in place:
        _, x, y, z, dx, dy, dz, j = row
        ji = int(round(j))
        seen.add(ji)
        if x < -EPS or y < -EPS or z < -EPS or x + dx > L + EPS or y + dy > W + EPS or z + dz > H + EPS:
            viol += 1
        l0, w0, h0 = orig_objs[0, ji], orig_objs[1, ji], orig_objs[2, ji]
        if rot_mode == 1:
            if abs(dx - l0) > 1e-5 or abs(dy - w0) > 1e-5 or abs(dz - h0) > 1e-5:
                viol += 1
        elif rot_mode == 2:
            sa, sb = sorted([dx, dy]), sorted([l0, w0])
            if abs(dz - h0) > 1e-5 or max(abs(sa[0] - sb[0]), abs(sa[1] - sb[1])) > 1e-5:
                viol += 1
        else:
            sa, sb = sorted([dx, dy, dz]), sorted([l0, w0, h0])
            if max(abs(sa[0] - sb[0]), abs(sa[1] - sb[1]), abs(sa[2] - sb[2])) > 1e-5:
                viol += 1
    if len(seen) != len(place):
        viol += 1
    for b_id in np.unique(place[:, 0]):
        sub = place[place[:, 0] == b_id]
        m = len(sub)
        for i in range(m):
            xi, yi, zi, dxi, dyi, dzi = sub[i, 1:7]
            for j2 in range(i):
                xj, yj, zj, dxj, dyj, dzj = sub[j2, 1:7]
                ox = min(xi + dxi, xj + dxj) - max(xi, xj)
                oy = min(yi + dyi, yj + dyj) - max(yi, yj)
                if ox > EPS and oy > EPS:
                    oz = min(zi + dzi, zj + dzj) - max(zi, zj)
                    if oz > EPS or zj >= zi + dzi - EPS:
                        viol += 1
            if zi > EPS:
                sup_a = 0.0
                for j2 in range(i):
                    xj, yj, zj, dxj, dyj, dzj = sub[j2, 1:7]
                    if abs((zj + dzj) - zi) <= EPS_TOP:
                        ox = min(xi + dxi, xj + dxj) - max(xi, xj)
                        oy = min(yi + dyi, yj + dyj) - max(yi, yj)
                        if ox > 0.0 and oy > 0.0:
                            sup_a += ox * oy
                if sup_a <= min_sup * dxi * dyi - 1e-5:
                    viol += 1
    return viol


def lr_schedule_fn(total_steps: int, warmup_steps: int = 1000, min_lr_ratio: float = 0.10):
    def fn(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = min(1.0, max(0.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))))
        return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * prog))
    return fn


def loo_advantage(rewards: torch.Tensor) -> torch.Tensor:
    _, m = rewards.shape
    mean_other = (rewards.sum(dim=1, keepdim=True) - rewards) / float(m - 1)
    adv = rewards - mean_other
    return (adv / (adv.std() + 1e-8)).reshape(-1)


@torch.no_grad()
def eval_dataset(
    model: ClosedLoopPacker,
    x_np: np.ndarray,
    device: torch.device,
    lam_bal: Optional[float] = None,
) -> np.ndarray:
    model.eval()
    rparams = model.export_rollout_params()
    outs = []
    bs = 128 if x_np.shape[2] <= 200 else 64
    for i in range(0, len(x_np), bs):
        xb = np.ascontiguousarray(x_np[i:i + bs], dtype=np.float64)
        xt = torch.from_numpy(xb.astype(np.float32)).to(device)
        base, ckeys = model.encode(xt)
        b_np = np.ascontiguousarray(base.cpu().numpy(), dtype=np.float32)
        k_np = np.ascontiguousarray(ckeys.cpu().numpy(), dtype=np.float32)
        out, *_ = rollout_batch(xb, b_np, k_np, rparams, model.cfg, True, None, None, False, lam_bal=lam_bal)
        outs.append(out)
    return np.concatenate(outs, axis=0)


def train(cfg: Config, out_dir: Path, resume: bool = True) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ClosedLoopPacker(cfg).to(device)

    place_names = {"place_logits", "place_beta_raw"}
    place_params = [p for n_, p in model.named_parameters() if p.requires_grad and n_ in place_names]
    net_params = [p for n_, p in model.named_parameters() if p.requires_grad and n_ not in place_names]
    opt = torch.optim.AdamW(
        [
            {"params": net_params, "lr": cfg.lr_net, "weight_decay": cfg.weight_decay},
            {"params": place_params, "lr": cfg.lr_place, "weight_decay": 0.0},
        ]
    )
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lr_schedule_fn(cfg.total_steps, warmup_steps=cfg.warmup_steps, min_lr_ratio=cfg.min_lr_ratio)
    )

    if cfg.continuous:
        x_val_cont = generate_benchmark("val", cfg.n_min, True, box_min=cfg.box_min, box_max=cfg.box_max)
    else:
        x_val_70 = generate_benchmark("val", 70, False, num=1000, box_min=cfg.box_min, box_max=cfg.box_max)
        x_val_150 = generate_benchmark("val", 150, False, num=1000, box_min=cfg.box_min, box_max=cfg.box_max)

    g_tr = torch.Generator(device=device)
    g_u = torch.Generator(device=device)
    rng_n = np.random.default_rng(cfg.seed + 999)

    start_step, best_val, best_step = 0, 1e18, 0
    elapsed_prev = 0.0
    last_ckpt = out_dir / "last.pth"
    best_ckpt = out_dir / "best.pth"
    if resume and last_ckpt.exists():
        ck = torch.load(last_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start_step = int(ck["step"])
        best_val = float(ck["best_val"])
        best_step = int(ck["best_step"])
        elapsed_prev = float(ck.get("elapsed", 0.0))
        if not cfg.continuous and cfg.n_min < cfg.n_max:
            for _ in range(start_step):
                rng_n.integers(cfg.n_min, cfg.n_max + 1)

    n_inst = int(cfg.batch_size)
    m_rep = int(cfg.num_rollouts)
    total_b = n_inst * m_rep
    t0 = time.perf_counter()

    for step in range(start_step + 1, cfg.total_steps + 1):
        model.train()
        if cfg.continuous:
            n_items = int(rng_n.integers(cfg.n_min, cfg.n_max + 1)) if cfg.n_min < cfg.n_max else int(cfg.n_min)
            g_tr.manual_seed(mix_seed(cfg.seed, step, 7))
            x = float(cfg.box_min) + float(cfg.box_max - cfg.box_min) * torch.rand(
                (n_inst, 3, n_items), generator=g_tr, device=device
            )
        else:
            n_items = int(rng_n.integers(cfg.n_min, cfg.n_max + 1)) if cfg.n_min < cfg.n_max else int(cfg.n_min)
            g_tr.manual_seed(mix_seed(cfg.seed, step, 7))
            x = torch.randint(
                int(cfg.box_min), int(cfg.box_max) + 1, (n_inst, 3, n_items), generator=g_tr, device=device
            ).float()

        base, ckeys = model.encode(x)
        base_flat = base.unsqueeze(1).expand(n_inst, m_rep, n_items).reshape(total_b, n_items)
        keys_flat = ckeys.unsqueeze(1).expand(n_inst, m_rep, n_items, cfg.cavity_dim).reshape(
            total_b, n_items, cfg.cavity_dim
        )

        x_np = np.ascontiguousarray(x.detach().cpu().numpy(), dtype=np.float64)
        base_np = np.ascontiguousarray(base_flat.detach().cpu().numpy(), dtype=np.float32)
        keys_np = np.ascontiguousarray(keys_flat.detach().cpu().numpy(), dtype=np.float32)
        rparams = model.export_rollout_params()

        g_u.manual_seed(mix_seed(cfg.seed, step, 71))
        u_gpu = torch.empty((2, total_b, n_items), device=device, dtype=torch.float32).uniform_(0.0, 1.0, generator=g_u)
        u_both = np.ascontiguousarray(u_gpu.cpu().numpy(), dtype=np.float64)

        out, rec_s, rec_pull, rec_terms, rec_valid, rec_choice = rollout_batch(
            x_np, base_np, keys_np, rparams, cfg, False, u_both[0], u_both[1], True, lam_bal=0.0
        )

        logp_pull, ent_pull = model.pull_logp_entropy(
            base_flat,
            keys_flat,
            torch.from_numpy(rec_s).to(device),
            torch.from_numpy(rec_pull).to(device),
        )
        logp_place, ent_place = model.place_logp_entropy(
            torch.from_numpy(rec_terms).to(device),
            torch.from_numpy(rec_valid).to(device),
            torch.from_numpy(rec_choice).to(device),
        )

        rewards = torch.from_numpy(out[:, 0].astype(np.float32)).to(device).view(n_inst, m_rep)
        adv = loo_advantage(rewards)
        frac = min(1.0, float(step) / float(max(1, cfg.total_steps)))
        ent_coef = cfg.ent_pull_init + (cfg.ent_pull_final - cfg.ent_pull_init) * frac
        loss = (adv.detach() * (logp_pull + logp_place)).mean() - ent_coef * ent_pull - cfg.ent_place * ent_place

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        sched.step()

        if step % 500 == 0 or step == 1 or step == cfg.total_steps:
            c_pct = float(out[:, 1].mean() * 100.0)
            p_pct = float(out[:, 2].mean() * 100.0)
            bins_m = float(out[:, 3].mean())
            print(
                f"step={step}/{cfg.total_steps} n={n_items} R={out[:, 0].mean():.4f} "
                f"C={c_pct:.2f}% P={p_pct:.2f}% bins={bins_m:.2f}",
                flush=True,
            )

        do_val = (
            (step >= int(0.75 * cfg.total_steps) and step % max(1, cfg.eval_interval // 2) == 0)
            or (step % max(1, cfg.eval_interval) == 0)
            or (step == cfg.total_steps)
        )
        if do_val:
            if cfg.continuous:
                xv_sub = x_val_cont if (step >= int(0.7 * cfg.total_steps) or step == cfg.total_steps or best_step == 0) else x_val_cont[:1000]
                mv = eval_dataset(model, xv_sub, device, lam_bal=0.0)
                if len(mv) < len(x_val_cont) and float(mv[:, 0].mean()) < best_val + 0.015:
                    mv = eval_dataset(model, x_val_cont, device, lam_bal=0.0)
                if len(mv) == len(x_val_cont):
                    vscore = float(mv[:, 0].mean())
                    if vscore < best_val:
                        best_val = vscore
                        best_step = step
                        tmp_b = out_dir / ".best.pth.tmp"
                        torch.save({"model": model.state_dict(), "config": asdict(cfg), "step": step}, tmp_b)
                        os.replace(tmp_b, best_ckpt)
                    print(f"val step={step} R={vscore:.4f} C={mv[:, 1].mean() * 100:.2f}% best={best_step}", flush=True)
            else:
                v70 = eval_dataset(model, x_val_70, device, lam_bal=0.0)
                v150 = eval_dataset(model, x_val_150, device, lam_bal=0.0)
                vscore = float(v70[:, 0].mean() + 0.5 * v150[:, 0].mean())
                if vscore < best_val:
                    best_val = vscore
                    best_step = step
                    tmp_b = out_dir / ".best.pth.tmp"
                    torch.save({"model": model.state_dict(), "config": asdict(cfg), "step": step}, tmp_b)
                    os.replace(tmp_b, best_ckpt)
                print(
                    f"val step={step} C70={v70[:, 1].mean() * 100:.2f}% "
                    f"C150={v150[:, 1].mean() * 100:.2f}% best={best_step}",
                    flush=True,
                )

            if step < cfg.total_steps:
                tmp_l = out_dir / ".last.pth.tmp"
                torch.save(
                    {
                        "model": model.state_dict(),
                        "opt": opt.state_dict(),
                        "sched": sched.state_dict(),
                        "step": step,
                        "best_val": best_val,
                        "best_step": best_step,
                        "elapsed": elapsed_prev + (time.perf_counter() - t0),
                    },
                    tmp_l,
                )
                os.replace(tmp_l, last_ckpt)

    if not best_ckpt.exists():
        torch.save({"model": model.state_dict(), "config": asdict(cfg), "step": cfg.total_steps}, best_ckpt)

    ck = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    runner = FastNumpyPacker(model)
    eval_scales = (cfg.n_min,) if cfg.continuous else (70, 100, 150, 200, 300, 400, 500)
    scales_out = {}
    violations = 0
    for n_eval in eval_scales:
        xs = generate_benchmark("test", n_eval, cfg.continuous, box_min=cfg.box_min, box_max=cfg.box_max)
        mt = eval_dataset(model, xs, device)
        for idx in range(min(20, len(xs))):
            _, pl = runner.pack(xs[idx])
            violations += verify_placements(pl, xs[idx], cfg)
        scales_out[str(n_eval)] = {
            "C_pct": round(float(mt[:, 1].mean() * 100.0), 3),
            "P_pct": round(float(mt[:, 2].mean() * 100.0), 3),
            "bins": round(float(mt[:, 3].mean()), 4),
            "R": round(float(mt[:, 0].mean()), 5),
        }

    result = {
        "config": asdict(cfg),
        "params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
        "best_step": best_step,
        "train_time_s": round(elapsed_prev + (time.perf_counter() - t0), 2),
        "omega": [round(float(v), 4) for v in model.omega()],
        "violations": int(violations),
        "scales": scales_out,
    }
    (out_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    if last_ckpt.exists():
        last_ckpt.unlink()
    return best_ckpt


def load_checkpoint(
    ckpt_path: Path,
    device: torch.device,
    rot_override: Optional[int] = None,
    cont_override: Optional[bool] = None,
    lam_bal_override: Optional[float] = None,
) -> Tuple[ClosedLoopPacker, Config]:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    raw_cfg = ck.get("config", {})
    cfg = Config(**raw_cfg) if raw_cfg else Config()
    if rot_override is not None:
        cfg.rot_mode = int(rot_override)
    if cont_override is not None:
        cfg.continuous = bool(cont_override)
    if lam_bal_override is not None:
        cfg.lam_bal = float(lam_bal_override)
    model = ClosedLoopPacker(cfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, cfg


def evaluate(
    ckpt_path: Path,
    scales: List[int],
    continuous: Optional[bool],
    rot_mode: Optional[int],
    lam_bal: Optional[float],
    audit_count: int,
    device: torch.device,
) -> Dict[str, dict]:
    model, cfg = load_checkpoint(
        ckpt_path, device, rot_override=rot_mode, cont_override=continuous, lam_bal_override=lam_bal
    )
    runner = FastNumpyPacker(model)
    results = {}
    tot_viol = 0
    for n_eval in scales:
        xs = generate_benchmark("test", n_eval, cfg.continuous, box_min=cfg.box_min, box_max=cfg.box_max)
        mt = eval_dataset(model, xs, device)
        viols = 0
        for idx in range(min(audit_count, len(xs))):
            _, pl = runner.pack(xs[idx])
            viols += verify_placements(pl, xs[idx], cfg)
        tot_viol += viols
        row = {
            "n_items": int(n_eval),
            "instances": int(len(xs)),
            "C_pct": float(mt[:, 1].mean() * 100.0),
            "P_pct": float(mt[:, 2].mean() * 100.0),
            "bins": float(mt[:, 3].mean()),
            "R": float(mt[:, 0].mean()),
            "violations": int(viols),
        }
        results[str(n_eval)] = row
        print(
            f"N={n_eval:<4d} n={len(xs):<4d} C={row['C_pct']:.2f}% P={row['P_pct']:.2f}% "
            f"bins={row['bins']:.3f} R={row['R']:.4f} viol={viols}",
            flush=True,
        )
    print(f"total_violations={tot_viol}", flush=True)
    return results


def _pin_single_cpu_core() -> None:
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.windll.kernel32.GetCurrentProcess(), 1)
        except Exception:
            pass
    elif hasattr(os, "sched_setaffinity"):
        try:
            os.sched_setaffinity(0, {0})
        except Exception:
            pass


def benchmark_latency(
    ckpt_path: Path,
    n_items: int,
    continuous: Optional[bool],
    rot_mode: Optional[int],
    lam_bal: Optional[float],
    num_instances: int,
    warmup: int,
) -> Dict[str, float]:
    _pin_single_cpu_core()
    model, cfg = load_checkpoint(
        ckpt_path, torch.device("cpu"), rot_override=rot_mode, cont_override=continuous, lam_bal_override=lam_bal
    )
    runner = FastNumpyPacker(model)
    xs = generate_benchmark("test", n_items, cfg.continuous, num=max(num_instances, warmup), box_min=cfg.box_min, box_max=cfg.box_max)
    for i in range(min(warmup, len(xs))):
        runner.pack(xs[i])
    lat_ms = []
    cs, ps, bns = [], [], []
    for i in range(min(num_instances, len(xs))):
        t0 = time.perf_counter()
        metrics, _ = runner.pack(xs[i])
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        cs.append(metrics["C"] * 100.0)
        ps.append(metrics["P"] * 100.0)
        bns.append(metrics["bins"])
    stats = {
        "median_ms": float(np.median(lat_ms)),
        "mean_ms": float(np.mean(lat_ms)),
        "p95_ms": float(np.percentile(lat_ms, 95)),
        "C_pct": float(np.mean(cs)),
        "P_pct": float(np.mean(ps)),
        "bins": float(np.mean(bns)),
    }
    print(json.dumps(stats, indent=2), flush=True)
    return stats


def run_demo(
    ckpt_path: Optional[Path],
    n_items: int,
    continuous: Optional[bool],
    rot_mode: Optional[int],
    lam_bal: Optional[float],
    seed: int,
) -> Dict[str, object]:
    if ckpt_path is not None:
        model, cfg = load_checkpoint(
            ckpt_path, torch.device("cpu"), rot_override=rot_mode, cont_override=continuous, lam_bal_override=lam_bal
        )
    else:
        cfg = Config(
            rot_mode=1 if rot_mode is None else int(rot_mode),
            continuous=bool(continuous),
            lam_bal=0.20 if lam_bal is None else float(lam_bal),
            seed=seed,
        )
        model = ClosedLoopPacker(cfg)
        model.eval()
    runner = FastNumpyPacker(model)
    order = generate_orders(1, n_items, cfg.continuous, seed, box_min=cfg.box_min, box_max=cfg.box_max)[0]
    runner.pack(order)
    t0 = time.perf_counter()
    metrics, pl = runner.pack(order)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    viols = verify_placements(pl, order, cfg)
    out = {
        "n_items": int(n_items),
        "rot_mode": int(cfg.rot_mode),
        "continuous": bool(cfg.continuous),
        "C_pct": round(metrics["C"] * 100.0, 2),
        "P_pct": round(metrics["P"] * 100.0, 2),
        "bins": int(metrics["bins"]),
        "latency_ms": round(dt_ms, 3),
        "violations": int(viols),
        "sample_placements": pl[:5].tolist(),
    }
    print(json.dumps(out, indent=2), flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_tr = sub.add_parser("train")
    p_tr.add_argument("--out", type=Path, required=True)
    p_tr.add_argument("--seed", type=int, default=42)
    p_tr.add_argument("--steps", type=int, default=20000)
    p_tr.add_argument("--rot", type=int, default=1, choices=[1, 2, 6])
    p_tr.add_argument("--continuous", action="store_true")
    p_tr.add_argument("--n-min", type=int, default=None)
    p_tr.add_argument("--n-max", type=int, default=None)
    p_tr.add_argument("--buffer-size", type=int, default=4)
    p_tr.add_argument("--lam-bal", type=float, default=0.20)
    p_tr.add_argument("--batch-size", type=int, default=64)
    p_tr.add_argument("--rollouts", type=int, default=8)
    p_tr.add_argument("--eval-interval", type=int, default=2000)
    p_tr.add_argument("--no-resume", action="store_true")

    p_ev = sub.add_parser("eval")
    p_ev.add_argument("--checkpoint", type=Path, required=True)
    p_ev.add_argument("--scales", type=int, nargs="+", default=None)
    p_ev.add_argument("--rot", type=int, default=None, choices=[1, 2, 6])
    p_ev.add_argument("--continuous", action="store_true")
    p_ev.add_argument("--lam-bal", type=float, default=None)
    p_ev.add_argument("--audit", type=int, default=20)

    p_lat = sub.add_parser("latency")
    p_lat.add_argument("--checkpoint", type=Path, required=True)
    p_lat.add_argument("--n", type=int, default=200)
    p_lat.add_argument("--rot", type=int, default=None, choices=[1, 2, 6])
    p_lat.add_argument("--continuous", action="store_true")
    p_lat.add_argument("--lam-bal", type=float, default=None)
    p_lat.add_argument("--instances", type=int, default=200)
    p_lat.add_argument("--warmup", type=int, default=10)

    p_dm = sub.add_parser("demo")
    p_dm.add_argument("--checkpoint", type=Path, default=None)
    p_dm.add_argument("--n", type=int, default=70)
    p_dm.add_argument("--rot", type=int, default=None, choices=[1, 2, 6])
    p_dm.add_argument("--continuous", action="store_true")
    p_dm.add_argument("--lam-bal", type=float, default=None)
    p_dm.add_argument("--seed", type=int, default=42)

    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.cmd == "train":
        n_min = args.n_min if args.n_min is not None else 70
        n_max = args.n_max if args.n_max is not None else (70 if args.continuous else 200)
        cfg = Config(
            seed=args.seed,
            total_steps=args.steps,
            rot_mode=args.rot,
            continuous=args.continuous,
            n_min=n_min,
            n_max=n_max,
            buffer_size=args.buffer_size,
            lam_bal=args.lam_bal,
            batch_size=args.batch_size,
            num_rollouts=args.rollouts,
            eval_interval=args.eval_interval,
        )
        train(cfg, args.out, resume=not args.no_resume)
    elif args.cmd == "eval":
        scales = args.scales
        if scales is None:
            ck_meta = torch.load(args.checkpoint, map_location="cpu", weights_only=False).get("config", {})
            is_cont = bool(args.continuous or ck_meta.get("continuous", False))
            scales = [70] if is_cont else [70, 100, 150, 200, 300, 400, 500]
        evaluate(
            args.checkpoint,
            scales,
            True if args.continuous else None,
            args.rot,
            args.lam_bal,
            args.audit,
            device,
        )
    elif args.cmd == "latency":
        benchmark_latency(
            args.checkpoint,
            args.n,
            True if args.continuous else None,
            args.rot,
            args.lam_bal,
            args.instances,
            args.warmup,
        )
    elif args.cmd == "demo":
        run_demo(
            args.checkpoint,
            args.n,
            True if args.continuous else (False if args.checkpoint is None else None),
            args.rot,
            args.lam_bal,
            args.seed,
        )


if __name__ == "__main__":
    main()
