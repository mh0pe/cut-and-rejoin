"""Join the parts of all slabs of a scroll into sheets.

  python3 join.py OUT.npz SLAB SLAB ... --roll rolls.json --scroll PHerc0332 [--least-cm2 3] [--unjoined] [--jobs 4]

SLABs are the .npz files of cut.py, in order from the first slice on, each overlapping the next. (Uncut traces, as HerculeX folders, can be joined
too; there are no bridging votes then.) --unjoined keeps every part as a sheet of its own, to compare with. No scan is needed. OUT holds the points of all sheets; to_tifxyz.py turns it into meshes.

How it works
 1. Links: in the overlap of two slabs a part of one and a part of the other that lie on each other are linked, with the turns between them and the
    number of points that say so. The votes of cut.py link parts inside a slab. A link counts from 20 points on, and when 80 in 100 agree on the turn.
 2. The links are tried from the strongest to the weakest. Two sheets become one only if the result can be rolled papyrus: the same turn at the same
    angle and slice may lie at one place only, and a later turn must lie further out. At most 2 in 100 cells may break that, plus 3.
 3. Nothing is moved: every point stays where the tracer put it.
"""
import argparse, multiprocessing as mp, os, time
from concurrent.futures import ThreadPoolExecutor
import numba as nb
import numpy as np
from numba import types
from numba.typed import Dict
from traces import Roll, load, slices, TWO

try:
    from native_neighbors import cells, nearest
except ImportError:
    from traces import cells, nearest

ANGLES, LEAST_VOTES, AGREE, BREAK, SPARE = 1024, 20, .8, .02, 3
KEY, STATE = types.UniTuple(types.int64, 3), types.UniTuple(types.int64, 2)


# Keep these kernels process-local. Reusing a disk-cached join can crash a later run.
@nb.njit(cache=False)
def fits(x0, x1, shift, sheet, col, turn, near, far, cs, cpart, cturn, cnear, cfar, R, O, out):
    """cells x0 to x1 of one part, moved by `shift` turns, against the cells of a sheet in the same columns: right place, wrong place, wrong order"""
    good = bad = order = 0
    for x in range(x0, x1):
        c, t, lo, hi = col[x], turn[x] + shift, near[x], far[x]
        for y in range(cs[c], cs[c + 1]):
            q = cpart[y]
            if R[q] != sheet:
                continue
            dt = t - (cturn[y] + O[q])
            gap = max(lo - cfar[y], 0.0) + min(hi - cnear[y], 0.0)
            if dt == 0:
                if abs(gap) > 6:
                    bad += 1
                else:
                    good += 1
            elif dt * (lo + hi - cnear[y] - cfar[y]) * out <= 0:
                order += 1
    return good, bad, order


@nb.njit(cache=False, parallel=True)
def fits_many(J, k, sheet, col, turn, near, far, cs, cpart, cturn, cnear, cfar, R, O, out, res):
    for j in nb.prange(k):
        res[j, 0], res[j, 1], res[j, 2] = fits(J[j, 0], J[j, 1], J[j, 2], sheet, col, turn, near, far, cs, cpart, cturn, cnear, cfar, R, O, out)


@nb.njit(cache=False)
def unite(A, B, D, n, ps, pe, col, turn, near, far, cs, cpart, cturn, cnear, cfar, out):
    """step 2. A, B, D: the links, strongest first. Returns the sheet of every part, its shift in turns, and counts of what became of the links"""
    ROOM = 20000
    R, O = np.arange(n).astype(np.int32), np.zeros(n, np.int64)
    after, tail, size, version = np.full(n, -1, np.int64), np.arange(n), pe - ps, np.zeros(n, np.int64)
    J, res = np.zeros((ROOM, 4), np.int64), np.zeros((ROOM, 3), np.int64)
    refused = Dict.empty(KEY, STATE)
    st = np.zeros(4, np.int64)
    for e in range(len(A)):
        a, b = R[A[e]], R[B[e]]
        d = O[A[e]] + D[e] - O[B[e]]
        if a == b:
            st[0 if d == 0 else 1] += 1
            continue
        if size[b] > size[a]:
            a, b, d = b, a, -d
        key = (np.int64(a), np.int64(b), np.int64(d))
        if key in refused and refused[key] == (version[a], version[b]):
            st[2] += 1
            continue
        good = bad = order = 0
        m, most, go = np.int64(b), 1500, True
        while go and m >= 0 and bad + order <= BREAK * good + SPARE * 4:        # a hopeless link is given up early
            if size[b] < 1500 or (pe[m] - ps[m] < 300 and most == 1500 and after[m] >= 0):
                g_, b_, o_ = fits(ps[m], pe[m], O[m] + d, a, col, turn, near, far, cs, cpart, cturn, cnear, cfar, R, O, out)
                good += g_
                bad += b_
                order += o_
                m = after[m]
                most = 1501
                continue
            k = w = 0
            while m >= 0 and w < most and k + (pe[m] - ps[m]) // 256 + 2 < ROOM:
                for x in range(ps[m], pe[m], 256):
                    J[k, 0], J[k, 1], J[k, 2], J[k, 3] = x, min(x + 256, pe[m]), O[m] + d, m
                    k += 1
                w += pe[m] - ps[m]
                m = after[m]
            fits_many(J, k, a, col, turn, near, far, cs, cpart, cturn, cnear, cfar, R, O, out, res)
            most = min(most * 3, 2000000)
            j = 0
            while j < k:
                if not bad + order <= BREAK * good + SPARE * 4:
                    go = False
                    break
                t = J[j, 3]
                while j < k and J[j, 3] == t:
                    good += res[j, 0]
                    bad += res[j, 1]
                    order += res[j, 2]
                    j += 1
        if bad + order > BREAK * good + SPARE:
            st[2] += 1
            refused[key] = (version[a], version[b])
            continue
        m = np.int64(b)
        while m >= 0:
            R[m] = a
            O[m] += d
            m = after[m]
        after[tail[a]] = b
        tail[a] = tail[b]
        size[a] += size[b]
        version[a] += 1
        st[3] += 1
    return R.astype(np.int64), O, st


def table(a):
    """one slab as cells (part, column, turn, nearest and farthest radius), a column being 16 slices by a 1,024th of a turn; and its links to the slab before"""
    nb.set_num_threads(2)
    P, phi, part = load(SLABS[a], ROLL)
    F = phi.astype('f8')
    r = ROLL.radius(P).astype('f4')
    T = np.floor(F / TWO).astype(np.int64)
    angle = np.minimum(((F / TWO - T) * ANGLES).astype(np.int64), ANGLES - 1)
    col = ((P[:, 0] - Z[0][0] + 40) // 16).astype(np.int64) * ANGLES + angle
    low = int(T.min())
    assert T.max() - low < 4096
    k = (part.astype(np.int64) << 40) + (col << 12) + (T - low)
    o = np.argsort(k, kind='stable')
    k, rr = k[o], r[o]
    i = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
    k, lo, hi = k[i], np.minimum.reduceat(rr, i), np.maximum.reduceat(rr, i)
    cpart, ccol, cturn = (k >> 40).astype(np.int32), (k >> 12 & (1 << 28) - 1).astype(np.int32), ((k & 4095) + low).astype(np.int32)
    q = np.argsort(ccol, kind='stable')
    x, y = q[:-1], q[1:]
    m = (ccol[x] == ccol[y]) & (cturn[x] != cturn[y])
    s = np.sign((cturn[x] - cturn[y])[m] * (lo[x] - lo[y])[m])
    links = None
    if a:
        links = np.zeros((0, 4), np.int64)
        P0, phi0, part0 = load(SLABS[a - 1], ROLL)
        i, j = np.flatnonzero(P0[:, 0] >= Z[a][0]), np.flatnonzero(P[:, 0] < Z[a - 1][1])
        if len(i) and len(j):
            K = cells(P[j])
            I = np.argsort(K, kind='stable')
            h = nearest(P0[i], P[j], K[I], I)
            i, j = i[h >= 0], j[h[h >= 0]]
            e, c = np.unique(np.stack([part0[i], part[j], np.round((phi0[i].astype('f8') - F[j]) / TWO).astype(int)], 1), axis=0, return_counts=True)
            links = np.c_[e, c].astype(np.int64)
    return cpart, ccol, cturn, lo, hi, np.bincount(part), (int((s > 0).sum()), int((s < 0).sum())), links


def points(k):
    """the points of a slab that belong to a sheet that is kept, up to the middle of its overlap with the slabs beside it"""
    P, phi, part = load(SLABS[k], ROLL)
    g = part + FIRST[k]
    m = KEEP[SHEET[g]]
    if k:
        m &= P[:, 0] >= (Z[k][0] + Z[k - 1][1]) / 2
    if k < len(SLABS) - 1:
        m &= P[:, 0] < (Z[k + 1][0] + Z[k][1]) / 2
    P, g = P[m], g[m]
    return (P * 8).round().astype(np.int32), (phi[m].astype('f8') + TWO * SHIFT[g]).astype('f4'), SHEET[g].astype(np.int32)


def join(slabs, out, roll, least_cm2=0., jobs=4, unjoined=False):
    global SLABS, ROLL, Z, FIRST, SHEET, SHIFT, KEEP
    t0 = time.time()
    SLABS, ROLL, Z = slabs, roll, [slices(u) for u in slabs]
    assert all(a[0] < b[0] <= a[1] for a, b in zip(Z, Z[1:])), 'the slabs must follow each other and overlap'
    FIRST, size, tab, links, way, usual, n = [], [], [], [], [0, 0], [0], 0
    with mp.get_context('fork').Pool(min(jobs, len(slabs))) as pool:
        for a, (p, c, t, lo, hi, s, w, e) in enumerate(pool.imap(table, range(len(slabs)))):
            FIRST.append(n)
            size.append(s)
            tab.append((p + n, c, t, lo, hi))
            way = [way[0] + w[0], way[1] + w[1]]
            if e is not None:
                usual.append(usual[-1] + (int(np.argmax(np.bincount(e[:, 2] - e[:, 2].min(), e[:, 3]))) + int(e[:, 2].min()) if len(e) else 0))
                links.append(np.c_[e[:, 0] + FIRST[a - 1], e[:, 1] + n, e[:, 2:]])
            n += len(s)
    for f, u in zip(FIRST, slabs):
        if u.endswith('.npz'):
            v = np.load(u)
            if 'votes' in v.files and len(v['votes']):
                v = v['votes']
                links.append(np.c_[v[:, 0] + f, v[:, 1] + f, v[:, 2:]].astype(np.int64))
    E = np.concatenate(links + [np.zeros((0, 4), np.int64)])
    E = E[E[:, 3] >= LEAST_VOTES]
    E = E[np.lexsort((-E[:, 3], E[:, 1], E[:, 0]))]
    _, f, inv = np.unique(E[:, 0] * n + E[:, 1], return_index=True, return_inverse=True)
    E = E[f][E[f][:, 3] >= AGREE * np.bincount(inv, E[:, 3])]
    E = E[np.argsort(-E[:, 3], kind='stable')][:0 if unjoined else None]
    part, col, turn, near, far = [np.concatenate([x[i] for x in tab]) for i in range(5)]
    part, col, turn = part.astype(np.int64), col.astype(np.int64), turn.astype(np.int64)
    ps, pe = np.searchsorted(part, np.arange(n)), np.searchsorted(part, np.arange(n), 'right')
    o = np.argsort(col, kind='stable')
    cs = np.searchsorted(col[o], np.arange(int(col.max()) + 2))
    outward = 1 if way[0] > way[1] else -1
    print('parts', n, '| turns rise', 'outward' if outward > 0 else 'inward', 'in', round(max(way) / max(sum(way), 1), 3), '| links', len(E), round(time.time() - t0), 's', flush=True)
    SHEET, shift, st = unite(E[:, 0], E[:, 1], E[:, 2], n, ps, pe, col, turn, near, far, cs, part[o], turn[o], near[o], far[o], outward)
    print('links that close a ring rightly', st[0], 'wrongly', st[1], '| refused', st[2], '| joined', st[3], round(time.time() - t0), 's', flush=True)
    # the turn number that most of a sheet's points had in the trace stays its own
    w = np.concatenate(size)
    had = np.concatenate([np.full(len(s), h) for s, h in zip(size, usual)]) - shift
    total, own, top = np.bincount(SHEET, w, minlength=n), np.zeros(n, np.int64), np.zeros(n)
    uq, inv = np.unique(np.stack([SHEET, had], 1), axis=0, return_inverse=True)
    for (a, b), x in zip(uq, np.bincount(inv.ravel(), w)):
        if x > top[a]:
            top[a], own[a] = x, b
    SHIFT, KEEP = shift + own[SHEET], total * roll.cm2_a_point() >= least_cm2
    with ThreadPoolExecutor(min(jobs, len(slabs))) as pool:
        Q = list(pool.map(points, range(len(slabs))))
    S = np.concatenate([q[2] for q in Q])
    uq, inv = np.unique(S, return_inverse=True)
    cm2 = np.sort(np.bincount(inv))[::-1] * roll.cm2_a_point()
    print('sheets', len(cm2), '| cm2: all', round(cm2.sum()), 'largest', cm2[:6].round(1).tolist(), '| in sheets of 3 cm2 and more:', round(cm2[cm2 >= 3].sum()), '| half of the area in sheets of at least', round(float(cm2[np.searchsorted(np.cumsum(cm2), cm2.sum() / 2)]), 2), '|', round(time.time() - t0), 's', flush=True)
    np.savez(out, P=np.concatenate([q[0] for q in Q]), phi=np.concatenate([q[1] for q in Q]), sheet=inv.astype(np.int32), outward=outward, slices=(Z[0][0], Z[-1][1]))


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('out'); a.add_argument('slabs', nargs='+')
    a.add_argument('--roll', required=True); a.add_argument('--scroll'); a.add_argument('--least-cm2', type=float, default=0.); a.add_argument('--unjoined', action='store_true'); a.add_argument('--jobs', type=int, default=min(4, os.cpu_count()))
    a = a.parse_args()
    join(a.slabs, a.out, Roll(a.roll, a.scroll), a.least_cm2, a.jobs, a.unjoined)
