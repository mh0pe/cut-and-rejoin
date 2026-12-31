/* SPDX-License-Identifier: MIT
 * Copyright (c) 2026 mh0pe
 *
 * Eight-voxel cell keys and nearest-point lookups for traced surfaces.
 * cc -std=c99 -O3 -ffp-contract=off -fPIC -shared native_neighbors.c -o libnative_neighbors.so
 * Add -fopenmp for parallel lookups. Keep floating point contraction off.
 */
#include "vesuvius_spatial_core.h"

void keys_cpu_f32(const float * restrict P, int64_t n, int64_t * restrict out) {
    VESUVIUS_KEYS_CPU_F32_BODY(P, n, out);
}

void keys_cpu_f64(const double * restrict P, int64_t n, int64_t * restrict out) {
    VESUVIUS_KEYS_CPU_F64_BODY(P, n, out);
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
    VESUVIUS_NEAREST_HASH_F32_BODY(Q, n_q, P, K_sorted, I_sorted, n_k, rad, out);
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
    VESUVIUS_NEAREST_HASH_F64_BODY(Q, n_q, P, K_sorted, I_sorted, n_k, rad, out);
}
