"""Cut a traced slab wherever a second, independent trace disagrees with it.

  python3 cut.py FIRST SECOND OUT --roll rolls.json --scroll PHerc0332 [--mirrored]

FIRST and SECOND are two HerculeX traces of the same slab (folders unit_z<from>_<to>), made from two different pictures of the papyrus, so that they
don't slip from one sheet to the next at the same places. OUT gets unit_z<from>_<to>.npz (the parts that both traces agree on, and the votes that
join.py uses to bridge the cuts) and a .json with the counts. No scan is needed. --mirrored: SECOND was traced with the opposite --curl.

How it works
 1. A point of the first trace gets as witness the part and turn of the second trace that lies on it (4 voxels off at most, 9 along the sheet).
 2. Two neighbours on one traced sheet without a shared witness: one of the two traces changes sheet between them. Both are marked.
 3. Everything within 3 neighbour steps of a mark is taken out. What still hangs together through shared witnesses, 130 points or more, is a sound part.
 4. The sound parts grow back 3 steps.
 5. Votes: every part is carried 8 steps further along each uncut trace. Where two parts meet, that is one vote for "these are one sheet, so many turns apart".
The numbers 3, 3, 8 and 130 were chosen on PHerc. 814 alone.
"""
import argparse, json, os, time
import numba as nb
import numpy as np
from traces import TWO, Roll, load, save, slices

try:
    from native_neighbors import cells, nearest
except ImportError:
    from traces import cells, nearest

WIDEN, GROW, CARRY, LEAST = 3, 3, 8, 130


@nb.njit(cache=True, parallel=True)
def neighbours(P, phi, part, K, I, reach=11.5, most=10):
    """the points beside each point on the same traced part and turn (8 or 11 voxels off)"""
    n = len(P)
    o = np.full((n, most), -1, np.int32)
    for i in nb.prange(n):
        c = 0
        b0, b1, b2 = int(P[i, 0]) // 8, int(P[i, 1]) // 8, int(P[i, 2]) // 8
        for a in range(-2, 3):
            for b in range(-2, 3):
                z, y = b0 + a, b1 + b
                if z < 0 or y < 0 or b2 + 2 < 0:
                    continue
                k1 = np.int64(z) << 40 | np.int64(y) << 20 | np.int64(max(b2 - 2, 0))
                k2 = np.int64(z) << 40 | np.int64(y) << 20 | np.int64(b2 + 2)
                j = np.searchsorted(K, k1)
                while j < len(K) and K[j] <= k2:
                    q = I[j]
                    j += 1
                    if q == i or part[q] != part[i] or abs(phi[q] - phi[i]) > 0.8:
                        continue
                    d = (P[q, 0] - P[i, 0]) ** 2 + (P[q, 1] - P[i, 1]) ** 2 + (P[q, 2] - P[i, 2]) ** 2
                    if d <= reach * reach and c < most:
                        o[i, c] = q
                        c += 1
    return o


def beside(P, phi, part):
    K = cells(P)
    return neighbours(P, phi, part, np.sort(K), np.argsort(K, kind='stable'))


@nb.njit(parallel=True, cache=True)
def normals(P, o, cy, cx):
    """the sheet's normal at each point, from its neighbours, pointing away from the middle of the roll"""
    n = len(P)
    N = np.zeros((n, 3), np.float32)
    for i in nb.prange(n):
        C = np.zeros((3, 3))
        m = 0
        s = np.zeros(3)
        for q in o[i]:
            if q < 0:
                break
            s += P[q] - P[i]
            m += 1
        if m < 3:
            continue
        s /= m + 1
        for q in o[i]:
            if q < 0:
                break
            d = (P[q] - P[i]).astype(np.float64) - s
            C += np.outer(d, d)
        C += np.outer(s, s)
        w, V = np.linalg.eigh(C)
        v = V[:, 0]
        r = v[1] * (P[i, 1] - cy[i]) + v[2] * (P[i, 2] - cx[i])
        N[i] = (v if r >= 0 else -v).astype(np.float32)
    return N


@nb.njit(parallel=True, cache=True)
def witnesses(P, N, phi, K, I, P2, phi2, part2, along=9.0, off=4.0, most=4):
    """step 1: for each point of the first trace the parts and turns of the second one that lie on it, each as part x 256 + turns apart + 128"""
    n = len(P)
    out = np.full((n, most), -1, np.int64)
    for i in nb.prange(n):
        q, v = P[i], N[i]
        b0, b1, b2 = int(q[0]) // 8, int(q[1]) // 8, int(q[2]) // 8
        c = 0
        if v[0] * v[0] + v[1] * v[1] + v[2] * v[2] < 0.5:
            continue
        for a in range(-2, 3):
            for b in range(-2, 3):
                for e in range(-2, 3):
                    if b0 + a < 0 or b1 + b < 0 or b2 + e < 0:
                        continue
                    k = np.int64(b0 + a) << 40 | np.int64(b1 + b) << 20 | np.int64(b2 + e)
                    j = np.searchsorted(K, k)
                    while j < len(K) and K[j] == k:
                        w = I[j]
                        j += 1
                        p = P2[w]
                        m0, m1, m2 = p[0] - q[0], p[1] - q[1], p[2] - q[2]
                        f = m0 * v[0] + m1 * v[1] + m2 * v[2]
                        t = m0 * m0 + m1 * m1 + m2 * m2 - f * f
                        if abs(f) > off or t > along * along:
                            continue
                        l = np.int64(part2[w]) * 256 + int(np.floor((phi[i] - phi2[w]) / (2 * np.pi) + 0.5)) + 128
                        new = True
                        for x in range(c):
                            if out[i, x] == l:
                                new = False
                        if new and c < most:
                            out[i, c] = l
                            c += 1
    return out


@nb.njit(cache=True)
def share(a, b):
    for x in a:
        if x < 0:
            break
        for y in b:
            if y < 0:
                break
            if x == y:
                return True
    return False


@nb.njit(cache=True)
def disagree(W, o):
    """step 2: 1 where a neighbour on the same traced sheet goes with another witness, 2 where there is no witness, 3 where there are two"""
    s = np.zeros(len(W), np.int8)
    for i in range(len(W)):
        if W[i, 0] < 0:
            s[i] = 2
            continue
        if W[i, 1] >= 0:
            s[i] = 3
            continue
        for q in o[i]:
            if q < 0:
                break
            if W[q, 0] >= 0 and not share(W[i], W[q]):
                s[i] = 1
                s[q] = 1 if s[q] != 3 else 3
    return s


@nb.njit(cache=True)
def widen(b, o, steps):
    for _ in range(steps):
        c = b.copy()
        for i in range(len(b)):
            if b[i]:
                continue
            for q in o[i]:
                if q < 0:
                    break
                if b[q]:
                    c[i] = True
                    break
        b = c
    return b


@nb.njit(cache=True)
def hang_together(W, o, least):
    """step 3: number the parts; neighbours stay together when they share a witness"""
    n = len(W)
    L = np.full(n, -1, np.int32)
    Q = np.empty(n, np.int64)
    c = 0
    for s in range(n):
        if L[s] != -1 or W[s, 0] < 0:
            continue
        a, b = 0, 1
        Q[0] = s
        L[s] = c
        while a < b:
            i = Q[a]
            a += 1
            for q in o[i]:
                if q < 0:
                    break
                if L[q] == -1 and share(W[i], W[q]):
                    L[q] = c
                    Q[b] = q
                    b += 1
        if b < least:
            for x in range(b):
                L[Q[x]] = -2
        else:
            c += 1
    for i in range(n):
        if L[i] < 0:
            L[i] = -1
    return L


@nb.njit(cache=True)
def grow(L, o, steps):
    """step 4: the sound parts grow over the points that were taken out, at most `steps` neighbour steps, last found first"""
    n = len(L)
    node, who, dist, nxt = np.empty(n * 2 + 16, np.int64), np.empty(n * 2 + 16, np.int32), np.zeros(n * 2 + 16, np.int32), np.empty(n * 2 + 16, np.int64)
    out, head, c = L.copy(), -1, 0
    for i in range(n):
        if L[i] < 0:
            continue
        for q in o[i]:
            if q < 0:
                break
            if out[q] < 0 and c < len(nxt):
                node[c], who[c], dist[c], nxt[c] = q, L[i], 1, head
                head = c
                c += 1
    while head >= 0:
        e = head
        head = nxt[e]
        i = node[e]
        if out[i] >= 0:
            continue
        out[i] = who[e]
        if dist[e] >= steps:
            continue
        for q in o[i]:
            if q < 0:
                break
            if out[q] < 0 and c < len(nxt):
                node[c], who[c], dist[c], nxt[c] = q, out[i], dist[e] + 1, head
                head = c
                c += 1
    return out


@nb.njit(cache=True)
def carry(L, T, o, steps):
    """step 5: part number and turn carried further along the uncut trace"""
    n = len(L)
    L, T = L.copy(), T.copy()
    front = np.flatnonzero(L >= 0)
    for _ in range(steps):
        nx = np.empty(n, np.int64)
        c = 0
        for i in front:
            for q in o[i]:
                if q < 0:
                    break
                if L[q] < 0:
                    L[q], T[q] = L[i], T[i]
                    nx[c] = q
                    c += 1
        front = nx[:c].copy()
        if c == 0:
            break
    return L, T


@nb.njit(cache=True)
def meet(L, T, o):
    """step 5: every place where two carried parts touch: part, part, turns apart"""
    out = []
    for i in range(len(L)):
        if L[i] < 0:
            continue
        for q in o[i]:
            if q < 0:
                break
            if q > i and L[q] >= 0 and L[q] != L[i]:
                a, b, d = np.int64(L[i]), np.int64(L[q]), np.int64(T[i] - T[q])
                out.append((a, b, d) if a < b else (b, a, -d))
    r = np.empty((len(out), 3), np.int64)
    for i in range(len(out)):
        r[i, 0], r[i, 1], r[i, 2] = out[i]
    return r


def votes(P, phi, L, o, P2, phi2, part2):
    V = [meet(*carry(L.astype(np.int64), np.zeros(len(L), np.int64), o, CARRY), o)]
    j = np.flatnonzero(L >= 0)
    K = cells(P[j])
    I = np.argsort(K, kind='stable')
    h = nearest(P2, P[j], K[I], I)
    ok = h >= 0
    l, k = np.full(len(P2), -1, np.int64), np.zeros(len(P2), np.int64)
    w = j[h[ok]]
    l[ok], k[ok] = L[w], np.round((phi[w].astype('f8') - phi2[ok]) / TWO).astype(np.int64)
    o2 = beside(P2, phi2, part2)
    V.append(meet(*carry(l, k, o2, CARRY), o2))
    q, c = np.unique(np.concatenate(V), axis=0, return_counts=True)
    return np.c_[q, c]


def cut(first, second, out, roll, mirrored=False):
    t0 = time.time()
    os.makedirs(out, exist_ok=True)
    name = os.path.basename(first.rstrip('/')).replace('.npz', '')
    P, phi, part = load(first, roll)
    P2, phi2, part2 = load(second, roll, mirrored)
    o = beside(P, phi, part)
    N = normals(P, o, *roll.middle(P[:, 0]))
    K = cells(P2)
    I = np.argsort(K, kind='stable')
    W = witnesses(P, N, phi, K[I], I, P2, phi2, part2)
    s = disagree(W, o)
    W[widen(s == 1, o, WIDEN)] = -1
    L = grow(hang_together(W, o, LEAST), o, GROW)
    c = np.bincount(L[L >= 0], minlength=1)
    big = c >= LEAST
    L = np.where((L >= 0) & big[np.maximum(L, 0)], (np.cumsum(big) - 1)[np.maximum(L, 0)], -1).astype(np.int32)
    k = np.flatnonzero(L >= 0)
    assert len(k), 'the two traces agree nowhere: is --mirrored right?'
    save(f'{out}/{name}.npz', P[k], phi[k], L[k], roll, slices(first)[0] - 40, votes=votes(P, phi, L, o, P2, phi2, part2))
    z = np.sort(np.bincount(L[k]))[::-1]
    r = dict(slab=name, points=len(P), traces_disagree=round(float((s == 1).mean()), 4), no_second_trace=round(float((s == 2).mean()), 4), kept=round(len(k) / len(P), 4),
             parts=len(z), largest_cm2=(z[:5] * roll.cm2_a_point()).round(2).tolist(), seconds=round(time.time() - t0))
    json.dump(r, open(f'{out}/{name}.json', 'w'))
    print(json.dumps(r), flush=True)


if __name__ == '__main__':
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('first'); a.add_argument('second'); a.add_argument('out')
    a.add_argument('--roll', required=True); a.add_argument('--scroll'); a.add_argument('--mirrored', action='store_true')
    a = a.parse_args()
    cut(a.first, a.second, a.out, Roll(a.roll, a.scroll), a.mirrored)
