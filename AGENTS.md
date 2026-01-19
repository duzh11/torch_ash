# torch-ash: Agent Guide (ASH Engine + Sparse-Dense Voxels)

This repo provides a collision-free, extendable, GPU-first spatial hashing engine ("ASH") and a sparse-dense voxel grid representation for fast scene reconstruction (SDF/TSDF fusion, differentiable querying, ray sampling, marching cubes).

This document is written for coding agents to quickly understand where to change code, what invariants to preserve, and how to run/debug the demos.

## Repo map (high-signal)

- `ash/`: Python API surface (engine wrappers, sparse-dense grids, autograd).
- `ash/src/`: CUDA/C++ extension sources (`__ash`), exposed through pybind.
- `ext/stdgpu/`: external dependency built via CMake during install.
- `demo/`: reconstruction scripts (fusion + SDF refinement / rendering).
- `unittests/`: correctness tests + autograd gradchecks (GPU-heavy).

## Mental model (data flow)

ASH is a **collision-free** hash map from integer coordinates to indices.

1. **Allocate sparse blocks** (grid coords, `int32`) into `ASHEngine`.
2. **Lookup** integer grid keys: `indices, masks = engine.find(keys)`.
3. **Use `indices` to index external tensors** (e.g., voxel embeddings).
4. **Always respect `masks`**: lookups can fail (unlike collision-allowed hashing).

For `SparseDenseGrid`-style voxel grids:

- Space is partitioned into **sparse grids** (blocks) and **dense cells** per grid.
- A query point `x` (float) is decomposed into:
  - `x_sparse = floor(x / grid_dim)` (sparse grid coord, integer)
  - `x_dense = x - x_sparse * grid_dim` (dense coord inside the block)
  - `cell_index = linearize(floor(x_dense))` and `offset = frac(x_dense)`
- Interpolation uses precomputed neighbor LUTs (dense cell neighbors + sparse grid neighbors).

## Coordinate and dtype conventions (do not break)

- **World coords**: float (meters for `UnBoundedSparseDenseGrid`, normalized for `BoundedSparseDenseGrid`).
- **Cell-space coords**: float (in units of one dense cell).
- **Hash keys**: `torch.int32` (critical).
- **Indices**: `torch.int64` (`long`).
- **Mask**: `torch.bool`.

If you pass non-`int32` keys, code will cast but may warn and can lose precision.

## Core modules and what they do

### ASH engine and wrappers

- `ash/core.py`
  - `ASHEngine`: collision-free hash map from `int32` coords → `long` indices.
  - `state_dict()` / load hook: serializes active keys/indices so maps can be reconstructed.
  - Returns masks on `find()` because queries may fail.
- `ash/hashmap.py`
  - `HashSet`: uses `ASHEngine` to implement set-like membership (for dedup/unique).
  - `HashMap`: uses `ASHEngine` + internal value buffers to store key→value(s).
- `ash/embedding.py`
  - `HashEmbedding`: `ASHEngine` + `nn.Parameter` embedding table (static capacity).

### Sparse-Dense voxel grid (scene representation)

- `ash/grid.py`
  - `SparseDenseGrid`: sparse blocks + dense cells + `embeddings` tensor.
  - `UnBoundedSparseDenseGrid`: metric `cell_size`; world↔cell transforms are `x/cell_size` and `x*cell_size`.
  - `BoundedSparseDenseGrid`: fixed bbox normalization; `grids_in_bound()` clips sparse coords.
  - Key methods:
    - `spatial_init_()`: allocates sparse blocks around input points (with dilation).
    - `query()` / `forward()`: maps points to `(grid_indices, cell_indices, offsets, masks)` and interpolates.
    - `construct_grid_neighbor_lut_()`: MUST be refreshed after topology changes (erase/prune).
    - `ray_find_near_far()`, `ray_sample()`: ray traversal helpers (nerfacc-friendly).
    - `marching_cubes()`: surface extraction using SDF/TSDF + weight thresholding.

- `ash/grid_query.py`
  - `SparseDenseGridQuery`: autograd function calling CUDA kernels for interpolation.
  - Supports double backward (important for eikonal-style losses).

### CUDA/C++ extension API surface (what Python calls)

- `ash/src/pybind.cpp` exposes:
  - `HashMap` backend for `ASHEngine`
  - `query_forward`, `query_backward_forward`, `query_backward_backward`
  - `ray_find_near_far`, `ray_sample`
  - `marching_cubes`, `isosurface_extraction`
  - `convolution_forward`

If `__ash` fails to load, see `ash/common.py` (`_get_c_extension()`).

## Hard invariants / constraints

- `SparseDenseGrid` currently supports **3D only** (`in_dim == 3`).
- `SparseDenseGrid` enforces **`embedding_dim <= 16`** in Python.
  - CUDA uses fixed-size vectorization (`MiniVec<..., 16>` in `ash/src/grid.cu`).
  - Increasing beyond 16 requires coordinated changes in Python asserts and CUDA kernels.

## Demos: what they assume (very important)

### Channel layout in current demos

Both `demo/rgbd_fusion.py` and `demo/train_scene_recon_dev.py` commonly assume `embedding_dim = 5`:

- channel `0`: SDF/TSDF value
- channels `1:4`: RGB
- channel `4`: fusion weight / occupancy confidence

If you add extra features (e.g., semantic, albedo, density params), update every place that slices these channels.

### Fusion initialization (TSDF/SDF-style)

- `demo/rgbd_fusion.py`
  - `TSDFFusion.fuse_frame()`:
    - unproject depth → points
    - `grid.spatial_init_()` to allocate blocks
    - compute per-cell observations by projecting back into RGBD
    - fuse into `grid.embeddings` via weighted averaging
  - pruning:
    - `prune_by_weight_()` removes sparse blocks with low mean weight
    - connected-component pruning by extracting a mesh and keeping surface-adjacent blocks

### Differentiable refinement (volume rendering)

- `demo/train_scene_recon_dev.py`
  - Uses `UnBoundedSparseDenseGrid` + `nerfacc`:
    - `grid.ray_find_near_far()` and `grid.ray_sample()` to get samples
    - `grid(x, interpolation="linear")` for differentiable embedding query
    - converts SDF→density (`SDFToDensity`) and renders RGB/depth/normals
    - losses include RGB, depth, normal consistency, and eikonal (ray + uniform samples)

## Build / install (extension + stdgpu)

This project builds a CUDA extension and also builds `ext/stdgpu` via CMake during install.

- Recommended (editable install):
  - `pip install -e . --verbose`

Notes:

- `setup.py` runs CMake to build and install `ext/stdgpu` locally, then compiles the CUDA extension.
- If CUDA toolkit is < 11, you may need `CUB_HOME` set (see warning in `setup.py`).
- `pyproject.toml` and `uv.lock` are present; if you use `uv`, keep it consistent with your environment.

## How to run (common entrypoints)

- Fusion (sensor depth, unbounded metric):
  - `python demo/rgbd_fusion.py --path /path/to/dataset --voxel_size 0.015 --depth_type sensor`

- Refinement / training debug:
  - `python demo/train_scene_recon_dev.py --path /path/to/dataset --voxel_size 0.015 --depth_type learned`

Dataset layout expectations (see `demo/data_provider.py`):

- `image/` (RGB images)
- `depth/` (sensor depth images) OR `omni_depth/` (learned depth arrays)
- `poses.txt`, `intrinsic.txt`
- optional normals (repo code currently looks for `normal/` or modified paths)

## Testing and debugging

GPU tests live in `unittests/` and include gradchecks for the custom autograd ops.

- Typical pytest entrypoints:
  - `pytest -q unittests/test_engine.py`
  - `pytest -q unittests/test_sparsedense_grid.py`

Common failure modes:

- Extension not loaded (`__ash` missing): verify install/build succeeded; check `ash/common.py`.
- Mask misuse: treating missing keys as valid values leads to corrupted training signals.
- LUT staleness: after `engine.erase()`/pruning, call `construct_grid_neighbor_lut_()` before interpolation/marching cubes.
- BBox not computed (unbounded): ray ops rely on `get_bbox()`; ensure grid was initialized and bbox computed.
- Capacity overflow: inserting more unique sparse blocks than `num_embeddings` can produce undefined behavior.

## Safe extension points for sparse voxel SDF research

- **Add per-voxel features**:
  - Increase `embedding_dim` (≤16 without CUDA changes).
  - Define a single, documented channel schema and update:
    - fusion scripts (`demo/rgbd_fusion.py`)
    - training/rendering scripts (`demo/train_scene_recon_dev.py`)
    - any marching cubes inputs (SDF + weight channel indices).

- **Change interpolation behavior**:
  - Python side: `SparseDenseGrid.forward()` chooses `"nearest" | "linear" | "smooth_step"`.
  - CUDA side: implement or modify interpolation in `ash/src/grid.cu` and keep autograd consistent.

- **Change allocation policy**:
  - Modify `SparseDenseGrid.spatial_init_()` (dilation strategy, bounds checks, dedup logic).
  - Preserve key dtype and make sure new allocations respect `BoundedSparseDenseGrid.grids_in_bound()`.

- **Ray traversal / sampling changes**:
  - Modify `ash/src/sampler.cu` and interface in `ash/grid.py` (`ray_*` methods).

## Integration notes (e.g., VoxelGS_dev)

Recommended integration boundary:

- Treat `UnBoundedSparseDenseGrid` as the learnable sparse voxel field (parameters + query API).
- Keep camera models, dataset parsing, and rendering orchestration in your host repo.

To keep the interface stable:

- Expose a single function for your pipeline:
  - `query_world(points_world) -> (features, mask)` where `features` includes SDF (+ optional extras).
- Keep the channel layout in one place (a constant or a small dataclass) to avoid “magic indices” spread across files.

