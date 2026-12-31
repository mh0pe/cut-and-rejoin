"""Count how often sheets change layer, on known pieces of papyrus, with the raw scan as judge, and compare sets of sheets at equal area.

  python3 count_jumps.py FIRST.npz OTHER.npz ... --roll rolls.json --scroll PHerc0332 --known known/PHerc0332.npz [--scan LOCAL.zarr/2]

FIRST and OTHERs are files of join.py from the same slabs; every one is compared with FIRST. KNOWN holds pieces of papyrus that were traced
independently (we used ATLAS-30K), as grids of positions 8 voxels apart: name, grid (rows and columns of each piece) and zyx (all positions, one piece
after the other, 0 or less where there is none), in voxels of the scan level in rolls.json. This is the only program here that reads the scan.

How it counts
 1. A step is 40 voxels along a known piece. It counts when one sheet of ours lies on the piece at its start (4 voxels off at most).
 2. The step is good if that sheet lies on the piece at its end too, and disputed if it ends more than 6 voxels off it.
 3. The raw scan judges up to 1,500 disputed steps: the two ways, ours and the piece's, are straightened, and the one along which the layers of the
    scan stay in line is right. The judge is tested on 400 steps where the answer is known; it should be right on 85 in 100 of them or more.
 4. Jumps in 100 steps: disputed steps that end on another turn of the known piece or on nothing we know, times the share where ours is at fault.
    Steps that merely drift away by less than 10 voxels are left out of the jumps.
Equal area: each set keeps its largest sheets until it holds the area of the smallest set. The range comes from drawing the known pieces anew 2,000 times.
"""
import argparse, json
from concurrent.futures import ThreadPoolExecutor
import numba as nb
import numpy as np
from scipy.ndimage import map_coordinates
from scans import Scan
from traces import TWO, Roll, cell, cells

STEP, ON, OFF, JUDGED, CONTROLS = 5, 4., 6., 1500, 400


@nb.njit(cache=True)
def unwind(t, ok):
    """the angle carried from node to node over a known piece, so that it doesn't break at half a turn; and a number for each connected part"""
    h, w = t.shape
    o, L, Q, n = np.full((h, w), np.nan), np.zeros((h, w), np.int32), np.empty(h * w, np.int64), 0
    for s in range(h * w):
        if not ok[s // w, s % w] or L[s // w, s % w]:
            continue
        n += 1
        a, b = 0, 1
        Q[0], L[s // w, s % w], o[s // w, s % w] = s, n, t[s // w, s % w]
        while a < b:
            i, j = Q[a] // w, Q[a] % w
            a += 1
            for di, dj in ((0, 1), (1, 0), (0, -1), (-1, 0)):
                y, x = i + di, j + dj
                if 0 <= y < h and 0 <= x < w and ok[y, x] and L[y, x] == 0:
                    d = t[y, x] - o[i, j]
                    o[y, x], L[y, x], Q[b] = o[i, j] + d - TWO * np.round(d / TWO), n, y * w + x
                    b += 1
    return o, L


def known_pieces(file, roll, z0, z1):
    f = np.load(file)
    grid = f['grid'].astype(int)
    n, P, out = np.r_[0, np.cumsum(grid.prod(1))], f['zyx'].astype(float), []
    for a in range(len(grid)):
        M = P[n[a]:n[a + 1]].reshape(*grid[a], 3)
        ok = np.isfinite(M).all(-1) & (M > 0).all(-1)
        if ok.sum() < 50 or M[ok][:, 0].max() < z0 or M[ok][:, 0].min() > z1:
            continue
        cy, cx = roll.middle(M[..., 0])
        inner, N = np.zeros(ok.shape, bool), np.zeros_like(M)
        inner[1:-1, 1:-1] = ok[1:-1, 1:-1] & ok[2:, 1:-1] & ok[:-2, 1:-1] & ok[1:-1, 2:] & ok[1:-1, :-2]
        m = np.cross(M[2:, 1:-1] - M[:-2, 1:-1], M[1:-1, 2:] - M[1:-1, :-2])
        N[1:-1, 1:-1] = m / np.maximum(np.linalg.norm(m, axis=-1, keepdims=True), 1e-9)
        psi, _ = unwind(np.nan_to_num(np.arctan2(M[..., 1] - cy, M[..., 2] - cx)), ok)
        i = np.nonzero(inner & (M[..., 0] >= z0) & (M[..., 0] < z1))
        if len(i[0]) > 50:
            out.append(dict(P=M[i], N=N[i], psi=psi[i], ij=np.stack(i, 1)))
    return out


@nb.njit(parallel=True, cache=True)
def beside(Q, N, K, I, P, far=40., along=6., most=160):
    """for each node of a known piece the points of ours within 6 voxels along the sheet, and how far off each lies along the normal"""
    n = len(Q)
    o, d, c, r = np.full((n, most), -1, np.int64), np.zeros((n, most), np.float32), np.zeros(n, np.int32), int(np.ceil((far + along) / 8))
    for i in nb.prange(n):
        q, v = Q[i], N[i]
        b0, b1, b2 = int(q[0]) // 8, int(q[1]) // 8, int(q[2]) // 8
        for a in range(-r, r + 1):
            for b in range(-r, r + 1):
                for e in range(-r, r + 1):
                    m0, m1, m2 = (b0 + a + .5) * 8 - q[0], (b1 + b + .5) * 8 - q[1], (b2 + e + .5) * 8 - q[2]
                    f = m0 * v[0] + m1 * v[1] + m2 * v[2]
                    if m0 * m0 + m1 * m1 + m2 * m2 - f * f > (along + 7) ** 2 or abs(f) > far + 7 or b0 + a < 0 or b1 + b < 0 or b2 + e < 0:
                        continue
                    k = cell(b0 + a, b1 + b, b2 + e)
                    j = np.searchsorted(K, k)
                    while j < len(K) and K[j] == k:
                        p = P[I[j]]
                        m0, m1, m2 = p[0] - q[0], p[1] - q[1], p[2] - q[2]
                        f = m0 * v[0] + m1 * v[1] + m2 * v[2]
                        if m0 * m0 + m1 * m1 + m2 * m2 - f * f <= along * along and abs(f) <= far and c[i] < most:
                            o[i, c[i]], d[i, c[i]] = I[j], f
                            c[i] += 1
                        j += 1
    return o, d


def match(S, P, phi, sheet):
    """for each known piece: node, our sheet, turns apart, offset; the nearest point of each sheet and turn only"""
    k = cells(P)
    I = np.argsort(k, kind='stable')
    out = []
    for v in S:
        o, d = beside(v['P'], v['N'], k[I], I, P)
        i, j = np.nonzero(o >= 0)
        a, f = o[i, j], d[i, j]
        t, g = np.round((phi[a] - v['psi'][i]) / TWO).astype(int), sheet[a]
        q = np.lexsort((np.abs(f), t, g, i))
        i, t, g, f = i[q], t[q], g[q], f[q]
        u = np.ones(len(i), bool)
        u[1:] = (i[1:] != i[:-1]) | (t[1:] != t[:-1]) | (g[1:] != g[:-1])
        out.append((i[u], g[u], t[u], f[u]))
    return out


def steps(S, R):
    """every step: piece, node at the start and end, disputed, our sheet, turns apart; and the offsets at start and end"""
    E, F = [], []
    for n, (i, g, t, f) in enumerate(R):
        if len(i) < 20:
            continue
        ij = S[n]['ij']
        h, w = ij.max(0) + 3
        at = np.full((h + STEP, w + STEP), -1)
        at[tuple(ij.T)] = np.arange(len(ij))
        key = lambda a, b, c: (a.astype(np.int64) << 34) + (b.astype(np.int64) << 12) + (c.astype(np.int64) + 2048)
        k = key(i, g, t)
        o = np.argsort(k)
        ks, on = k[o], np.abs(f) <= ON
        for way in ([STEP, 0], [-STEP, 0], [0, STEP], [0, -STEP]):
            p = i[on]
            m = ij[p] + np.array(way)
            q = np.where((m >= 0).all(1), at[np.maximum(m[:, 0], 0), np.maximum(m[:, 1], 0)], -1)
            m = q >= 0
            p, gg, tt, fp, q = p[m], g[on][m], t[on][m], f[on][m], q[m]
            kq = key(q, gg, tt)
            j = np.minimum(np.searchsorted(ks, kq), len(ks) - 1)
            fq = np.where(ks[j] == kq, f[o][j], np.nan)
            bad = np.abs(fq) > OFF
            m = (np.abs(fq) <= ON) | bad
            E.append(np.c_[np.full(m.sum(), n), p[m], q[m], bad[m], gg[m], tt[m]].astype(np.int64))
            F.append(np.c_[fp[m], fq[m]].astype('f4'))
    if not E:
        raise SystemExit("No overlapping sheet points found on the supplied known pieces.")
    return np.concatenate(E), np.concatenate(F)


def in_line(scan, p, q, n, s=np.arange(-12, 13.), side=(-6, -3, 0, 3, 6)):
    """how well the layers of the scan stay in line along the way from p to q, 0 to 1"""
    t = np.linspace(0, 1, int(np.linalg.norm(q - p)) + 1)
    b = np.cross(q - p, n)
    b /= np.linalg.norm(b) + 1e-9
    G = (p + (q - p) * t[:, None])[:, None, None] + s[None, :, None, None] * n + np.array(side)[None, None, :, None] * b
    lo, hi = np.floor(G.reshape(-1, 3).min(0)).astype(int) - 1, np.ceil(G.reshape(-1, 3).max(0)).astype(int) + 2
    if (lo < 0).any():
        return np.nan
    V = scan.box(lo, hi - lo).astype('f4')
    I = map_coordinates(V, (G - lo).reshape(-1, 3).T, order=1).reshape(G.shape[:3]).mean(2)
    I = I - I.mean(1, keepdims=True)
    return float((I.mean(0) ** 2).mean() / max((I ** 2).mean(), 1e-6))


def judge(S, scan, E, F, other=None):
    """how much better the scan stays in line along the known piece than along our way. other: a wrong end, for the test of the judge"""
    def one(x):
        v, a, b, (fp, fq) = S[E[x, 0]], E[x, 1], E[x, 2], F[x].astype(float)
        n = v['N'][a] + v['N'][b] * np.sign((v['N'][a] * v['N'][b]).sum())
        n, p = n / np.linalg.norm(n), v['P'][a] + fp * v['N'][a]
        right, wrong = (0., fq) if other is None else (fq, other[x])
        return in_line(scan, p, v['P'][b] + right * v['N'][b], n) - in_line(scan, p, v['P'][b] + wrong * v['N'][b], n)
    y = np.full(len(E), np.nan)
    order = sorted(range(len(E)), key=lambda x: tuple(S[E[x, 0]]['P'][E[x, 1]] // 128))
    with ThreadPoolExecutor(12) as t:
        for a in range(0, len(order), 200):
            y[order[a:a + 200]] = list(t.map(one, order[a:a + 200]))
            scan.forget()
    return y


def count(file, S, scan):
    f = np.load(file)
    P, sheet = f['P'].astype('f4') / 8, f['sheet']
    R = match(S, P, f['phi'], sheet)
    E, F = steps(S, R)
    rng = np.random.default_rng(0)
    bad = np.flatnonzero(E[:, 3] == 1)
    pick = rng.permutation(bad)[:JUDGED]
    C, wrong = [], []
    for x in rng.permutation(np.flatnonzero(E[:, 3] == 0)):
        i, g, t, o = R[E[x, 0]]
        m = (i == E[x, 2]) & (np.abs(o - F[x, 1]) > 6) & (np.abs(o - F[x, 1]) <= 30)
        if m.any():
            C.append(x)
            wrong.append(float(o[m][np.argmin(np.abs(o[m] - F[x, 1]))]))
        if len(C) >= CONTROLS:
            break
    test = judge(S, scan, E[C], F[C], wrong)
    y = np.full(len(E), np.nan)
    y[pick] = judge(S, scan, E[pick], F[pick])
    # what a disputed step ends on: another turn of ours beside the piece (a jump), nothing near (open), or the same sheet a little off (drift)
    kind, off, other = np.zeros(len(E), np.int8), np.abs(F[bad, 1]), np.full(len(bad), np.inf)
    for s in np.unique(E[bad, 0]):
        i, g, t, o = R[s]
        for x in np.flatnonzero(E[bad, 0] == s):
            r = np.arange(np.searchsorted(i, E[bad[x], 2]), np.searchsorted(i, E[bad[x], 2], 'right'))
            r = r[t[r] != E[bad[x], 5]]
            if len(r):
                other[x] = np.abs(o[r]).min()
    jump = (other < off) & (other <= 6)
    kind[bad] = np.where(jump, 1, np.where(~jump & (other >= off) & (off < 10), 2, 3))
    return dict(piece=E[:, 0], sheet=E[:, 4], kind=kind, y=y, judge=float((test[np.isfinite(test)] > 0).mean()), points=np.bincount(sheet))


def jumps(c, m, weight=None):
    """jumps and open ends that are our fault, in 100 steps, over the steps m"""
    v = np.ones(len(m)) if weight is None else weight[c['piece']]
    r = 0.
    for k in (1, 3):
        q = m & (c['kind'] == k)
        ours, theirs = float(v[q & (c['y'] > .1)].sum()), float(v[q & (c['y'] < -.1)].sum())
        r += float(v[q].sum()) * (ours / (ours + theirs) if ours + theirs else 1.)
    return 100 * r / max(float(v[m].sum()), 1)


def half(a):
    """half of the area lies in sheets of at least this size"""
    a = np.sort(a)[::-1]
    return float(a[np.searchsorted(np.cumsum(a), a.sum() / 2)])


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('sheets', nargs='+'); a.add_argument('--roll', required=True); a.add_argument('--scroll'); a.add_argument('--known', required=True); a.add_argument('--scan'); a.add_argument('--out')
    a = a.parse_args()
    roll = Roll(a.roll, a.scroll)
    path, level = (a.scan or roll.scan).rstrip('/').rsplit('/', 1)
    scan = Scan(path, int(level))
    z0, z1 = np.load(a.sheets[0])['slices']
    S = known_pieces(a.known, roll, z0 + 8, z1 - 8)
    C = [count(f, S, scan) for f in a.sheets]
    area = [c['points'] * roll.cm2_a_point() for c in C]
    T, keep, res = min(x.sum() for x in area), [], []
    for f, c, x in zip(a.sheets, C, area):
        o, big = np.argsort(-x, kind='stable'), np.zeros(len(x), bool)
        big[o[:np.searchsorted(np.cumsum(x[o]), T) + 1]] = True
        keep.append(big[c['sheet']])
        res.append(dict(file=f, judge_right=round(c['judge'], 3), cm2=round(float(x.sum()), 1), half_in_cm2=round(half(x), 2), steps=len(c['kind']), jumps=round(jumps(c, np.ones(len(c['kind']), bool)), 3),
                        equal_area=dict(cm2=round(float(x[big].sum()), 1), half_in_cm2=round(half(x[big]), 2), steps=int(keep[-1].sum()), jumps=round(jumps(c, keep[-1]), 3))))
    n, rng = max(int(c['piece'].max()) for c in C) + 1, np.random.default_rng(1)
    W = [np.bincount(rng.integers(n, size=n), minlength=n).astype(float) for _ in range(2000)]
    B = [np.array([jumps(c, m, w) for w in W]) for c, m in zip(C, keep)]
    for r, b in zip(res[1:], B[1:]):
        r['equal_area']['jumps_against_the_first_set_range'] = np.percentile(b - B[0], [2.5, 97.5]).round(3).tolist()
    for r in res:
        print(json.dumps(r))
    if a.out:
        json.dump(res, open(a.out, 'w'), indent=1)
