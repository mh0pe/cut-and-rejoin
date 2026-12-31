"""Turn joined sheets into tifxyz meshes that VC3D and the ink programs open.

  python3 to_tifxyz.py SHEETS.npz OUT --roll rolls.json --scroll PHerc0332 [--least-cm2 3]

Every sheet becomes a grid with one position each 8 voxels: a row is 8 slices, a column 8 voxels of way along the papyrus. Small holes (6 cells) are
bridged from the papyrus around them; larger ones stay empty (-1). Where two layers of one sheet lie on the same cell, the cell stays empty. The grid is
turned so that its positive side points away from the middle of the roll. SHEETS.csv lists the size, place and turns of each one.
"""
import argparse, csv, json, os
import numba as nb
import numpy as np
import tifffile
from scipy import ndimage as ndi
from traces import Roll, TWO

STEP, HOLE, DEGREES = 8, 6, 360


@nb.njit(cache=True)
def gather(a, b, y, x, r, H, W):
    n, Y, X = np.zeros((H, W), np.int32), np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)
    lo, hi = np.full((H, W), 1e9, np.float32), np.zeros((H, W), np.float32)
    for i in range(len(a)):
        p, q = a[i], b[i]
        n[p, q] += 1
        Y[p, q] += y[i]
        X[p, q] += x[i]
        lo[p, q] = min(lo[p, q], r[i])
        hi[p, q] = max(hi[p, q], r[i])
    return n, Y, X, lo, hi


def smooth(V, w, s):
    return ndi.gaussian_filter(V * w, s, truncate=3) / np.maximum(ndi.gaussian_filter(w, s, truncate=3), 1e-6)


def grid(P, turns, r, roll, outward):
    """positions (rows, columns, z y x; nan: no papyrus) and the turn of each column"""
    a = (P[:, 0] // STEP).astype(np.int64)
    top = int(a.min())
    H, t0 = int(a.max() - top + 1), float(turns.min())
    # the way along the papyrus is measured on the middle radius of each degree
    k = np.floor((turns - t0) * DEGREES).astype(np.int64)
    o = np.argsort(k, kind='stable')
    u, i = np.unique(k[o], return_index=True)
    i = np.r_[i, len(k)]
    mid = np.array([np.median(r[o[x:y]]) for x, y in zip(i[:-1], i[1:])])
    n = int(k.max()) + 2
    mid = ndi.gaussian_filter1d(np.interp(np.arange(n) + .5, u + .5, mid), 2., mode='nearest')
    way = np.r_[0, np.cumsum(np.hypot(TWO * mid / DEGREES, np.gradient(mid)))]
    b = (np.interp((turns - t0) * DEGREES, np.arange(len(way)), way) // STEP).astype(np.int64)
    W = int(b.max() + 1)
    n, Y, X, lo, hi = gather(a - top, b, P[:, 1], P[:, 2], r, H, W)
    ok = (n > 0) & (hi - lo <= 10)
    double = (n > 0) & ~ok
    z = (np.arange(H) + top) * STEP + STEP / 2.
    cy, cx = roll.middle(z)
    R = np.where(ok, np.hypot(np.where(ok, Y / np.maximum(n, 1), 0) - cy[:, None], np.where(ok, X / np.maximum(n, 1), 0) - cx[:, None]), 0).astype('f4')
    turn = np.interp((np.arange(W) + .5) * STEP, way, np.arange(len(way))) / DEGREES + t0
    base = np.interp(turn, (np.arange(len(mid)) + .5) / DEGREES + t0, mid).astype('f4')
    w, D = ok.astype('f4'), np.where(ok, R - base[None], 0).astype('f4')
    closed = ndi.binary_closing(np.pad(ok, HOLE + 1), ndi.generate_binary_structure(2, 1), iterations=HOLE // 2 + 1)[HOLE + 1:-HOLE - 1, HOLE + 1:-HOLE - 1]
    full = ok | closed & ~double
    R = np.where(ndi.gaussian_filter(w, 1.) > .15, smooth(D, w, 1.), smooth(D, w, 3.)) + base[None]
    th = outward * turn * TWO
    V = np.stack([np.repeat(z[:, None], W, 1), cy[:, None] + R * np.sin(th)[None], cx[:, None] + R * np.cos(th)[None]], -1)
    V[~full] = np.nan
    V, turn = V[:, ::-1], turn[::-1]
    N = np.cross(np.gradient(V, axis=0), np.gradient(V, axis=1))
    out = np.nanmedian(N[..., 1] * (V[..., 1] - cy[:, None]) + N[..., 2] * (V[..., 2] - cx[:, None]))
    return (V[:, ::-1], turn[::-1]) if out < 0 else (V, turn)


def write(V, folder, name, voxel, scan=''):
    meta = dict(uuid=name, type='seg', format='tifxyz', scale=[1 / STEP, 1 / STEP], voxelsize_um=voxel, scan=scan)
    try:
        from vesuvius_core.surfaces import save_tifxyz
        save_tifxyz(folder, V, meta)
        return
    except ImportError:
        pass
    os.makedirs(folder, exist_ok=True)
    ok = np.isfinite(V).all(-1)
    for i, c in enumerate('zyx'):
        tifffile.imwrite(f'{folder}/{c}.tif', np.where(ok, V[..., i], -1).astype('f4'))
    box = [f(V[ok], 0)[::-1].tolist() for f in (np.min, np.max)]
    meta['bbox'] = box
    json.dump(meta, open(f'{folder}/meta.json', 'w'), indent=1)


def main(file, out, roll, name, least_cm2):
    f = np.load(file)
    outward, sheet = int(f['outward']), f['sheet']
    P, T = f['P'].astype('f4') / 8, outward * f['phi'].astype('f8') / TWO
    T -= np.floor(np.percentile(T, .05))
    r, c = roll.radius(P), np.bincount(sheet)
    o, st = np.argsort(sheet, kind='stable'), np.r_[0, np.cumsum(c)]
    rows = []
    for k, g in enumerate(np.argsort(-c)):
        if c[g] * roll.cm2_a_point() < least_cm2:
            break
        m = o[st[g]:st[g + 1]]
        V, turn = grid(P[m], T[m], r[m], roll, outward)
        ok = np.isfinite(V).all(-1)
        cm = STEP * roll.voxel / 1e4
        write(V, f'{out}/{name}_sheet{k + 1:03d}', f'{name}_sheet{k + 1:03d}', roll.voxel, roll.scan)
        rows.append([f'{name}_sheet{k + 1:03d}', round(ok.sum() * cm * cm, 1), round(float(ok.mean()), 2), int(V[ok][:, 0].min()), int(V[ok][:, 0].max()), round(V.shape[0] * cm, 1), round(V.shape[1] * cm, 1), round(float(turn.min()), 2), round(float(turn.max()), 2)])
    os.makedirs(out, exist_ok=True)
    w = csv.writer(open(f'{out}/SHEETS.csv', 'w'))
    w.writerow('sheet,papyrus_cm2,share_of_grid_filled,first_slice,last_slice,height_cm,length_cm,first_turn,last_turn'.split(','))
    w.writerows(rows)
    print('meshes', len(rows), 'cm2', round(sum(x[1] for x in rows)), 'in', out)


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('sheets'); a.add_argument('out'); a.add_argument('--roll', required=True); a.add_argument('--scroll', required=True); a.add_argument('--least-cm2', type=float, default=3.)
    a = a.parse_args()
    main(a.sheets, a.out, Roll(a.roll, a.scroll), a.scroll, a.least_cm2)
