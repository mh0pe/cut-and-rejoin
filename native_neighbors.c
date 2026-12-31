/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 mh0pe
 *
 * Eight-voxel cell keys and nearest-point lookups for traced surfaces.
 * cc -std=c99 -O3 -ffp-contract=off -fPIC -shared native_neighbors.c -o libnative_neighbors.so
 * Add -fopenmp for parallel lookups. Keep floating point contraction off.
 */
#include <stdint.h>

static inline int64_t py_floordiv8(int64_t v) {
    return v >= 0 ? (v / 8) : ((v - 7) / 8);
}

static inline int64_t make_cell_key(int64_t b0, int64_t b1, int64_t b2) {
    return (int64_t)(((uint64_t)b0 << 40) | ((uint64_t)b1 << 20) | (uint64_t)b2);
}

static inline int64_t lower_bound_i64(const int64_t *arr, int64_t n, int64_t key) {
    int64_t lo = 0, hi = n;
    while (lo < hi) {
        int64_t mid = lo + ((hi - lo) >> 1);
        if (arr[mid] < key) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

void keys_cpu_f32(const float * restrict P, int64_t n, int64_t * restrict out) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(n >= 4096)
#endif
    for (int64_t i = 0; i < n; ++i) {
        int64_t b0 = py_floordiv8((int64_t)P[i * 3 + 0]);
        int64_t b1 = py_floordiv8((int64_t)P[i * 3 + 1]);
        int64_t b2 = py_floordiv8((int64_t)P[i * 3 + 2]);
        out[i] = make_cell_key(b0, b1, b2);
    }
}

void keys_cpu_f64(const double * restrict P, int64_t n, int64_t * restrict out) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(n >= 4096)
#endif
    for (int64_t i = 0; i < n; ++i) {
        int64_t b0 = py_floordiv8((int64_t)P[i * 3 + 0]);
        int64_t b1 = py_floordiv8((int64_t)P[i * 3 + 1]);
        int64_t b2 = py_floordiv8((int64_t)P[i * 3 + 2]);
        out[i] = make_cell_key(b0, b1, b2);
    }
}

/* Search cells in z, y, x order, then in the supplied order within each cell.
 * Strict comparison keeps the first point in a tie and excludes the radius
 * itself. Keep float32 arithmetic for coordinates loaded from a trace. */
void nearest_hash_cpu_f32(
    const float * restrict Q, int64_t n_q,
    const float * restrict P,
    const int64_t * restrict K_sorted,
    const int64_t * restrict I_sorted,
    int64_t n_k,
    double rad,
    int64_t * restrict out
) {
    const double rad2 = rad * rad;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(n_q >= 1024)
#endif
    for (int64_t i = 0; i < n_q; ++i) {
        const float q0 = Q[i * 3 + 0];
        const float q1 = Q[i * 3 + 1];
        const float q2 = Q[i * 3 + 2];
        const int64_t b0 = py_floordiv8((int64_t)q0);
        const int64_t b1 = py_floordiv8((int64_t)q1);
        const int64_t b2 = py_floordiv8((int64_t)q2);
        double best = rad2;
        int64_t best_idx = -1;

        for (int a = -1; a <= 1; ++a) {
            const int64_t c0 = b0 + a;
            if (c0 < 0) continue;
            for (int b = -1; b <= 1; ++b) {
                const int64_t c1 = b1 + b;
                if (c1 < 0) continue;
                for (int e = -1; e <= 1; ++e) {
                    const int64_t c2 = b2 + e;
                    if (c2 < 0) continue;
                    const int64_t kk = make_cell_key(c0, c1, c2);
                    int64_t j = lower_bound_i64(K_sorted, n_k, kk);
                    while (j < n_k && K_sorted[j] == kk) {
                        const int64_t w = I_sorted[j];
                        ++j;
                        const float d0 = P[w * 3 + 0] - q0;
                        const float d1 = P[w * 3 + 1] - q1;
                        const float d2 = P[w * 3 + 2] - q2;
                        const float r = (d0 * d0 + d1 * d1) + d2 * d2;
                        if ((double)r < best) {
                            best = (double)r;
                            best_idx = w;
                        }
                    }
                }
            }
        }
        out[i] = best_idx;
    }
}

void nearest_hash_cpu_f64(
    const double * restrict Q, int64_t n_q,
    const double * restrict P,
    const int64_t * restrict K_sorted,
    const int64_t * restrict I_sorted,
    int64_t n_k,
    double rad,
    int64_t * restrict out
) {
    const double rad2 = rad * rad;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if(n_q >= 1024)
#endif
    for (int64_t i = 0; i < n_q; ++i) {
        const double q0 = Q[i * 3 + 0];
        const double q1 = Q[i * 3 + 1];
        const double q2 = Q[i * 3 + 2];
        const int64_t b0 = py_floordiv8((int64_t)q0);
        const int64_t b1 = py_floordiv8((int64_t)q1);
        const int64_t b2 = py_floordiv8((int64_t)q2);
        double best = rad2;
        int64_t best_idx = -1;

        for (int a = -1; a <= 1; ++a) {
            const int64_t c0 = b0 + a;
            if (c0 < 0) continue;
            for (int b = -1; b <= 1; ++b) {
                const int64_t c1 = b1 + b;
                if (c1 < 0) continue;
                for (int e = -1; e <= 1; ++e) {
                    const int64_t c2 = b2 + e;
                    if (c2 < 0) continue;
                    const int64_t kk = make_cell_key(c0, c1, c2);
                    int64_t j = lower_bound_i64(K_sorted, n_k, kk);
                    while (j < n_k && K_sorted[j] == kk) {
                        const int64_t w = I_sorted[j];
                        ++j;
                        const double d0 = P[w * 3 + 0] - q0;
                        const double d1 = P[w * 3 + 1] - q1;
                        const double d2 = P[w * 3 + 2] - q2;
                        const double r = (d0 * d0 + d1 * d1) + d2 * d2;
                        if (r < best) {
                            best = r;
                            best_idx = w;
                        }
                    }
                }
            }
        }
        out[i] = best_idx;
    }
}
