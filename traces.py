"""Reading and writing traced slabs and joined sheets, and the small helpers that cut.py, join.py, to_tifxyz.py and count_jumps.py share.

A trace is a cloud of points on the papyrus, 8 voxels apart, as HerculeX's `unroll-trace --save-graph` writes it (`surfels.bin` in a folder named
unit_z<first slice>_<last slice>). Every point has a position (z, y, x in voxels), a turn number and the number of the traced part it belongs to.
Here a point's turn is kept as one angle, phi = theta + 2 pi x turn, so that two points on the same sheet and side by side have nearly the same phi.
"""
import json, os
import numba as nb
import numpy as np

TWO = 2 * np.pi
SURFEL = np.dtype([(a, '<f4') for a in 'x y z nx ny nz score cosw sinw spacing theta'.split()]
                  + [(a, '<i4') for a in 'cell count component winding'.split()])


class Roll:
    """what the programs need to know of a scroll: the middle line of the roll (z, y, x), which way the turns run (the tracer's --curl), the voxel in um"""

    def __init__(s, file, name=None):
        d = json.load(open(file))
        d = d[name] if name else d
        s.axis, s.curl, s.voxel, s.scan = np.array(d['axis'], float), int(d['curl']), float(d['voxel_um']), d.get('scan', '')

    def middle(s, z):
        return np.interp(z, s.axis[:, 0], s.axis[:, 1]), np.interp(z, s.axis[:, 0], s.axis[:, 2])

    def theta(s, P):
        y, x = s.middle(P[:, 0])
        return np.arctan2(P[:, 1] - y, P[:, 2] - x)

    def radius(s, P):
        y, x = s.middle(P[:, 0])
        return np.hypot(P[:, 1] - y, P[:, 2] - x)

    def cm2_a_point(s):
        """papyrus a traced point stands for: a square of 8 voxels, over 1.22, because a trace holds 1.22 points a square"""
        return (8 * s.voxel / 1e4) ** 2 / 1.22


def slices(path):
    """first and last slice of a slab, from its name"""
    n = os.path.basename(path.rstrip('/')).replace('.npz', '')
    return tuple(int(t) for t in n.split('_z')[-1].split('_')[:2])


def load(path, roll, mirrored=False):
    """points (z, y, x), phi, part of a slab. path: a HerculeX trace folder, or a slab that cut.py wrote.
    mirrored: the trace was made with the opposite --curl, so its turns are counted backwards"""
    if path.endswith('.npz'):
        f = np.load(path)
        P = np.stack([(f['z'] / 8.0 + int(f['lowest'])).astype('f4'), (f['y'] / 8.0).astype('f4'), (f['x'] / 8.0).astype('f4')], 1)
        phi, part = (roll.theta(P) + roll.curl * TWO * f['turn']).astype('f4'), f['part'].astype(np.int32)
    else:
        n, _ = np.fromfile(path + '/surfels.bin', '<i8', 2)
        s = np.fromfile(path + '/surfels.bin', SURFEL, n, offset=16)
        part = np.fromfile(path + '/surfels.bin', '<i4', n, offset=16 + 60 * n)
        k = part >= 0
        P = np.stack([s['z'], s['y'], s['x']], 1).astype('f4')[k]
        phi, part = (s['theta'] + roll.curl * TWO * s['winding']).astype('f4')[k], part[k].astype(np.int32)
        d = np.abs(np.angle(np.exp(1j * (phi[::max(1, len(phi) // 50)] - roll.theta(P[::max(1, len(phi) // 50)])))))
        assert np.median(d) < .01, 'the trace was made around another middle line than the one given'
    if mirrored:
        t = roll.theta(P)
        phi = (t - TWO * np.rint((phi - t) / TWO)).astype('f4')
    return P, phi, part


def save(path, P, phi, part, roll, lowest, **more):
    """a slab as whole numbers: positions in eighths of a voxel, z counted from `lowest`"""
    q = [np.rint((P[:, a].astype('f8') - l) * 8) for a, l in ((0, lowest), (1, 0), (2, 0))]
    assert all(v.min() >= 0 and v.max() < 65536 for v in q), 'position out of range'
    turn = np.rint((phi - roll.theta(P)) / TWO * roll.curl).astype('<i2')
    np.savez_compressed(path, z=q[0].astype('<u2'), y=q[1].astype('<u2'), x=q[2].astype('<u2'), turn=turn, part=part.astype('<i4'), lowest=lowest, **more)


# Points are looked up by the 8-voxel cell they lie in. A cell's number holds z, y and x, 20 bits each.
@nb.njit(cache=True)
def cell(z, y, x):
    return np.int64(z) << 40 | np.int64(y) << 20 | np.int64(x)


@nb.njit(parallel=True, cache=True)
def cells(P):
    k = np.empty(len(P), np.int64)
    for i in nb.prange(len(P)):
        k[i] = cell(int(P[i, 0]) // 8, int(P[i, 1]) // 8, int(P[i, 2]) // 8)
    return k


@nb.njit(parallel=True, cache=True)
def nearest(Q, P, K, I, reach=5.5):
    """for each point of Q the nearest point of P within `reach` voxels, or -1. K: the sorted cells of P, I: their order"""
    out = np.full(len(Q), -1, np.int64)
    for i in nb.prange(len(Q)):
        b0, b1, b2 = int(Q[i, 0]) // 8, int(Q[i, 1]) // 8, int(Q[i, 2]) // 8
        best = reach * reach
        for a in range(-1, 2):
            for b in range(-1, 2):
                for e in range(-1, 2):
                    if b0 + a < 0 or b1 + b < 0 or b2 + e < 0:
                        continue
                    k = cell(b0 + a, b1 + b, b2 + e)
                    j = np.searchsorted(K, k)
                    while j < len(K) and K[j] == k:
                        w = I[j]
                        j += 1
                        r = (P[w, 0] - Q[i, 0]) ** 2 + (P[w, 1] - Q[i, 1]) ** 2 + (P[w, 2] - Q[i, 2]) ** 2
                        if r < best:
                            best = r
                            out[i] = w
    return out
