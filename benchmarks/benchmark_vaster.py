#!/usr/bin/env python3
"""VASTER-style I/O benchmark: Lustre FITS vs. Lustre Zarr vs. DAOS Zarr."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import zarr
from astropy.io import fits
from zarr.codecs import BloscCodec
from zarr.storage import LocalStore

# Add vast-fastdetection to path
VASTER_SRC = "/lustre/home/nx01/nx01/adrianj/vast-fastdetection/src"
if VASTER_SRC not in sys.path:
    sys.path.insert(0, VASTER_SRC)

from vaster.vastfast.cube import Filter  # noqa: E402


def make_synthetic_cube(t: int, ny: int, nx: int, seed: int = 42) -> np.ndarray:
    """Generate a fast synthetic VASTER residual cube with injected transient pulses."""
    cube = np.full((t, ny, nx), np.float32(1e-4 + (seed % 17) * 1e-6), dtype=np.float32)
    # Inject a few bright transient pulses
    for k in range(5):
        cy = int(ny * (0.2 + 0.15 * k))
        cx = int(nx * (0.2 + 0.15 * k))
        ct = (k * 7) % t
        cube[ct, cy - 2 : cy + 3, cx - 2 : cx + 3] += 5e-3
    return cube


def candidate_coords(ny: int, nx: int, n_cand: int = 15, half: int = 64) -> list[tuple[int, int]]:
    rng = np.random.default_rng(123)
    ys = rng.integers(half, ny - half, size=n_cand)
    xs = rng.integers(half, nx - half, size=n_cand)
    return list(zip(ys.tolist(), xs.tolist()))


def open_zarr_store(backend: str, lustre_dir: str, pool: str, cont: str, prefix: str):
    if backend == "lustre_zarr":
        path = Path(lustre_dir) / prefix
        path.mkdir(parents=True, exist_ok=True)
        return LocalStore(path)
    if backend == "daos_zarr":
        from zarr_daos import DAOSArrayStore

        return DAOSArrayStore(pool=pool, cont=cont, prefix=prefix)
    raise ValueError(backend)


def run_write(args) -> None:
    t, ny, nx = args.steps, args.size, args.size
    cube = make_synthetic_cube(t, ny, nx, seed=42 + args.beam)
    size_mib = cube.nbytes / (1024**2)
    prefix = f"{args.run_id}_beam{args.beam:02d}"

    if args.backend == "lustre_fits":
        out_dir = Path(args.lustre_dir) / f"{prefix}_fits"
        out_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        for i in range(t):
            fits.PrimaryHDU(data=cube[i]).writeto(out_dir / f"slice_{i:04d}.fits", overwrite=True)
        dt = time.perf_counter() - t0
    else:
        store = open_zarr_store(args.backend, args.lustre_dir, args.pool, args.cont, prefix)
        compressors = (
            [BloscCodec(cname="lz4", clevel=1, shuffle="shuffle")]
            if args.compress
            else []
        )
        chunks = (min(t, args.time_chunk), args.spatial_chunk, args.spatial_chunk)
        t0 = time.perf_counter()
        arr = zarr.create_array(
            store=store,
            name="residual_cube",
            shape=cube.shape,
            chunks=chunks,
            dtype=cube.dtype,
            compressors=compressors,
            overwrite=True,
        )
        arr[:] = cube
        dt = time.perf_counter() - t0
        if hasattr(store, "close"):
            store.close()

    print(
        f"[WRITE] backend={args.backend:11s} | beam={args.beam:02d} | "
        f"shape={cube.shape} ({size_mib:.1f} MiB) | wall={dt:.3f}s | {size_mib/dt:.1f} MiB/s"
    )


def run_read(args) -> None:
    t, ny, nx = args.steps, args.size, args.size
    prefix = f"{args.run_id}_beam{args.beam:02d}"
    cands = candidate_coords(ny, nx, n_cand=args.candidates, half=64)

    # 1. Full-cube cold read
    if args.backend == "lustre_fits":
        in_dir = Path(args.lustre_dir) / f"{prefix}_fits"
        files = [in_dir / f"slice_{i:04d}.fits" for i in range(t)]
        t0 = time.perf_counter()
        cube = np.empty((t, ny, nx), dtype=np.float32)
        for i, fp in enumerate(files):
            with fits.open(fp, memmap=False) as hdul:
                cube[i] = hdul[0].data
        t_full = time.perf_counter() - t0
    else:
        store = open_zarr_store(args.backend, args.lustre_dir, args.pool, args.cont, prefix)
        t0 = time.perf_counter()
        arr = zarr.open_array(store=store, path="residual_cube", mode="r")
        cube = arr[:]
        t_full = time.perf_counter() - t0

    size_mib = cube.nbytes / (1024**2)

    # 2. VASTER Filter compute (optional)
    t_filter = 0.0
    if not args.skip_filter:
        tf0 = time.perf_counter()
        flt = Filter(cube)
        _ = flt.fmap("chisquare")
        _ = flt.fmap("peak")
        _ = flt.fmap("std")
        t_filter = time.perf_counter() - tf0

    # 3. Candidate cutouts + light curves (15 candidates x [T, 128, 128])
    tc0 = time.perf_counter()
    if args.backend == "lustre_fits":
        for cy, cx in cands:
            cut = np.empty((t, 128, 128), dtype=np.float32)
            for i, fp in enumerate(files):
                with fits.open(fp, memmap=True) as hdul:
                    cut[i] = hdul[0].data[cy - 64 : cy + 64, cx - 64 : cx + 64]
            _ = cut[:, 64, 64]
    else:
        for cy, cx in cands:
            cut = arr[:, cy - 64 : cy + 64, cx - 64 : cx + 64]
            _ = cut[:, 64, 64]
        if hasattr(store, "close"):
            store.close()
    t_cands = time.perf_counter() - tc0

    print(
        f"[READ ] backend={args.backend:11s} | beam={args.beam:02d} | "
        f"full={t_full:.3f}s ({size_mib/t_full:.1f} MiB/s) | "
        f"filter={t_filter:.3f}s | "
        f"cands({args.candidates})={t_cands:.3f}s"
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=["lustre_fits", "lustre_zarr", "daos_zarr"], required=True)
    p.add_argument("--mode", choices=["write", "read"], required=True)
    p.add_argument("--steps", type=int, default=40, help="Time slices (40 = 15-min, 360 = 100-s)")
    p.add_argument("--size", type=int, default=3584, help="Spatial pixels per side (VASTER = 3584)")
    p.add_argument("--time-chunk", type=int, default=40)
    p.add_argument("--spatial-chunk", type=int, default=256)
    p.add_argument("--candidates", type=int, default=15)
    p.add_argument("--beam", type=int, default=0)
    p.add_argument("--compress", action="store_true", help="Enable Blosc(lz4, clevel=1)")
    p.add_argument("--skip-filter", action="store_true", help="Skip VASTER Filter compute")
    p.add_argument("--lustre-dir", default="/newlust/zarr_lustre_tmp/vaster_bench")
    p.add_argument("--pool", default="tutorial")
    p.add_argument("--cont", default="vaster_bench")
    p.add_argument("--run-id", default="vaster01")
    args = p.parse_args()

    if args.mode == "write":
        run_write(args)
    else:
        run_read(args)


if __name__ == "__main__":
    main()
