# Contributing to `cut-and-rejoin`

Contributions that improve correctness, performance, documentation clarity, or test coverage are welcome via GitHub Issues and Pull Requests.

## Local Setup & Native Build

Install Python dependencies (`Python >= 3.10`) and compile the optional C99/OpenMP neighbor library from [`native_neighbors.c`](native_neighbors.c):

```bash
pip install -r requirements.txt pytest pytest-cov Pillow
cc -std=c99 -O3 -ffp-contract=off -fopenmp -fPIC -shared native_neighbors.c -o libnative_neighbors.so
```

## Running Tests & Coverage (`>= 95%`)

Run the unit and equivalence test suite:

```bash
OMP_WAIT_POLICY=PASSIVE python3 -m pytest -q
```

Because Numba compiles `@njit` kernels to machine code outside CPython's line tracer, measure statement coverage across all repository modules with `NUMBA_DISABLE_JIT=1` (configured via [`.coveragerc`](.coveragerc)). Pull requests must keep total coverage at or above **95%**:

```bash
NUMBA_DISABLE_JIT=1 OMP_WAIT_POLICY=PASSIVE python3 -m pytest \
  --cov=. \
  --cov-config=.coveragerc \
  --cov-report=term-missing \
  --cov-fail-under=95
```

If you update CSV benchmark summaries or [`results/charts.py`](results/charts.py), verify deterministic figure generation:

```bash
python3 results/charts.py
```

## Docker Verification

Verify the clean containerized build and test environment using [`Dockerfile`](Dockerfile):

```bash
docker build -t cut-and-rejoin:ci .
docker run --rm cut-and-rejoin:ci
```

## Data Hygiene & Synthetic-Fixture Policy

- **Synthetic fixtures only:** All new unit and integration tests must construct deterministic synthetic trace clouds, meshes, or Zarr volumes in temporary directories (`tmp_path`) without live network requests.
- **No restricted or unpublished material:** Never commit or post unpublished papyrus readings, coordinates or crops from sealed or restricted scrolls (including embargoed scroll specimens or `PHerc. 1447`), neural network weights, downloaded CT volumes, or raw `CC BY-NC 4.0` scan slices beyond the documented open-data extracts listed in [`DATA.md`](DATA.md).
- **Licensing:** Code contributions are licensed under MIT ([`LICENSE`](LICENSE)). See [`README.md`](README.md) and [`DATA.md`](DATA.md) for data attribution rules.
