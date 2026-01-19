"""
Multi-resolution sparse-dense grid using multiple independent ASH grids.

Each level is an independent UnBoundedSparseDenseGrid with its own engine and embeddings.
SDF values are combined across levels; RGB/weight/topology operations use the finest level.
"""

from typing import List, Literal, Optional, Tuple, Union
import math

import torch
import torch.nn as nn

from .grid import UnBoundedSparseDenseGrid


class MultiResUnBoundedSparseDenseGrid(nn.Module):
    """
    Multi-resolution wrapper over multiple UnBoundedSparseDenseGrid levels.

    - `levels[0]` is the finest (smallest cell_size).
    - Coarser levels have cell_size scaled by `scale_factor` each step.
    - Query: combines SDF from all valid levels; RGB/weight from finest only.
    - Ray sampling, marching cubes, etc. delegate to the finest level.
    """

    def __init__(
        self,
        in_dim: int,
        num_embeddings: int,
        embedding_dim: int,
        grid_dim: int,
        cell_size: float,
        num_levels: int = 3,
        scale_factor: float = 2.0,
        sdf_weights: Optional[List[float]] = None,
        device: Optional[Union[str, torch.device]] = torch.device("cpu"),
    ):
        """
        Args:
            in_dim: spatial dimension (must be 3)
            num_embeddings: capacity for the finest level
            embedding_dim: features per cell (SDF + RGB + weight = 5 typical)
            grid_dim: dense cells per sparse block edge
            cell_size: voxel size at the finest level
            num_levels: number of resolution levels (default 3)
            scale_factor: cell_size multiplier between levels (default 2.0)
            sdf_weights: fixed weights for SDF combination (default [1, 0.5, 0.25])
            device: torch device
        """
        super().__init__()

        self.in_dim = in_dim
        self.num_levels = num_levels
        self.scale_factor = scale_factor
        self.embedding_dim = embedding_dim
        self.grid_dim = grid_dim
        self.device = torch.device(device) if isinstance(device, str) else device

        # Fixed SDF combination weights (finest -> coarsest)
        if sdf_weights is None:
            sdf_weights = [1.0 / (scale_factor ** i) for i in range(num_levels)]
        assert len(sdf_weights) == num_levels
        self.register_buffer(
            "sdf_weights", torch.tensor(sdf_weights, dtype=torch.float32, device=self.device)
        )

        # Build levels: finest first, coarsest last
        self.levels = nn.ModuleList()
        for i in range(num_levels):
            level_cell_size = cell_size * (scale_factor ** i)
            # Capacity shrinks with coarser levels (volume scales as scale_factor^i)
            level_capacity = math.ceil(num_embeddings / (scale_factor ** i))
            level_grid = UnBoundedSparseDenseGrid(
                in_dim=in_dim,
                num_embeddings=level_capacity,
                embedding_dim=embedding_dim,
                grid_dim=grid_dim,
                cell_size=level_cell_size,
                device=device,
            )
            self.levels.append(level_grid)

        # Expose finest level attributes for compatibility
        self.cell_size = self.levels[0].cell_size

    # -------------------------------------------------------------------------
    # Delegation to finest level (topology, ray ops, meshing, bbox)
    # -------------------------------------------------------------------------
    @property
    def finest(self) -> UnBoundedSparseDenseGrid:
        """Return the finest (level 0) grid."""
        return self.levels[0]

    @property
    def embeddings(self) -> nn.Parameter:
        """Finest level embeddings (for direct access in fusion/marching cubes)."""
        return self.finest.embeddings

    @property
    def engine(self):
        """Finest level engine."""
        return self.finest.engine

    @property
    def num_embeddings(self) -> int:
        return self.finest.num_embeddings

    @property
    def num_cells_per_grid(self) -> int:
        return self.finest.num_cells_per_grid

    def transform_world_to_cell(self, x: torch.Tensor) -> torch.Tensor:
        return self.finest.transform_world_to_cell(x)

    def transform_cell_to_world(self, x: torch.Tensor) -> torch.Tensor:
        return self.finest.transform_cell_to_world(x)

    def spatial_init_(self, points: torch.Tensor, dilation: int = 1, bidirectional: bool = False):
        """Initialize finest level from points. Coarse levels synced separately."""
        return self.finest.spatial_init_(points, dilation, bidirectional)

    def construct_grid_neighbor_lut_(self, radius: int = 1, bidirectional: bool = False):
        """Build neighbor LUT for all levels."""
        for level in self.levels:
            level.construct_grid_neighbor_lut_(radius, bidirectional)

    def items(self):
        """Return items from finest level."""
        return self.finest.items()

    def cell_to_world(self, grid_coords: torch.Tensor, cell_coords: torch.Tensor) -> torch.Tensor:
        return self.finest.cell_to_world(grid_coords, cell_coords)

    @torch.no_grad()
    def get_bbox(self, force_recompute: bool = False):
        return self.finest.get_bbox(force_recompute)

    @torch.no_grad()
    def compute_bbox_(self):
        self.finest.compute_bbox_()

    def ray_find_near_far(
        self,
        rays_o: torch.Tensor,
        rays_d: torch.Tensor,
        t_min: float,
        t_max: float,
        t_step: float,
    ):
        return self.finest.ray_find_near_far(rays_o, rays_d, t_min, t_max, t_step)

    def ray_sample(
        self,
        rays_o: torch.Tensor,
        rays_d: torch.Tensor,
        rays_near: torch.Tensor,
        rays_far: torch.Tensor,
        max_samples_per_ray: int,
    ):
        return self.finest.ray_sample(rays_o, rays_d, rays_near, rays_far, max_samples_per_ray)

    def uniform_sample(self, num_samples: int, space: Literal["occupied", "empty"] = "occupied"):
        return self.finest.uniform_sample(num_samples, space)

    def marching_cubes(
        self,
        tsdfs: torch.Tensor,
        weights: torch.Tensor,
        color_fn,
        normal_fn,
        iso_value: float = 0.0,
        weight_thr: float = 1.0,
        vertices_only: bool = False,
    ):
        return self.finest.marching_cubes(
            tsdfs, weights, color_fn, normal_fn, iso_value, weight_thr, vertices_only
        )

    def gaussian_filter_(self, size: int, sigma: float):
        """Apply gaussian filter to finest level only."""
        self.finest.gaussian_filter_(size, sigma)

    def check_validity(self, x: torch.Tensor) -> torch.Tensor:
        """Check validity on finest level."""
        return self.finest.check_validity(x)

    # -------------------------------------------------------------------------
    # Topology synchronization: allocate coarse levels from finest active blocks
    # -------------------------------------------------------------------------
    @torch.no_grad()
    def sync_coarse_from_finest_(self, dilation: int = 1) -> None:
        """
        Allocate coarse level sparse blocks to cover the same scene region as finest.

        Call this after TSDF fusion/pruning on the finest level.
        Coarse embeddings are initialized to zero (will learn during training).
        """
        # Get world-space block centers from finest level
        finest_grid_coords, _ = self.finest.engine.items()
        if len(finest_grid_coords) == 0:
            return

        # Convert to world coordinates (block center)
        block_size_finest = self.finest.cell_size * self.finest.grid_dim
        finest_world_centers = finest_grid_coords.float() * block_size_finest + block_size_finest / 2

        # For each coarser level, allocate blocks around these world points
        for i in range(1, self.num_levels):
            coarse_grid = self.levels[i]
            coarse_grid.spatial_init_(finest_world_centers, dilation=dilation, bidirectional=True)
            coarse_grid.construct_grid_neighbor_lut_(radius=1, bidirectional=False)

    # -------------------------------------------------------------------------
    # Multi-resolution query / forward
    # -------------------------------------------------------------------------
    def query(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Query finest level (for compatibility)."""
        return self.finest.query(self.finest.transform_world_to_cell(x))

    def forward(
        self,
        x: torch.Tensor,
        interpolation: Literal["nearest", "linear", "smooth_step"] = "smooth_step",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Multi-resolution query at world points.

        Returns:
            features: (N, embedding_dim) with layout [SDF_combined, RGB_finest, weight_finest]
            masks: (N, 1) valid if finest level is valid
        """
        N = x.shape[0]

        # Query finest level (always needed for RGB/weight and final mask)
        finest_feats, finest_masks = self.finest(x, interpolation=interpolation)
        # NOTE: base grid returns masks as 1D (N,), normalize to (N, 1) here.
        finest_masks = finest_masks.view(-1, 1)
        # finest_feats: (N, embedding_dim), finest_masks: (N, 1)

        if self.num_levels == 1:
            return finest_feats, finest_masks

        # Collect SDF from all levels
        sdf_values: List[torch.Tensor] = []  # [(N, 1)]
        sdf_valid: List[torch.Tensor] = []   # [(N, 1)] bool

        sdf_values.append(finest_feats[..., 0:1])
        sdf_valid.append(finest_masks)

        for i in range(1, self.num_levels):
            coarse_feats, coarse_masks = self.levels[i](x, interpolation=interpolation)
            coarse_masks = coarse_masks.view(-1, 1)
            sdf_values.append(coarse_feats[..., 0:1])
            sdf_valid.append(coarse_masks)

        # Stack: (N, num_levels)
        sdf_stack = torch.cat(sdf_values, dim=-1)  # (N, num_levels)
        valid_stack = torch.cat(sdf_valid, dim=-1).float()  # (N, num_levels)

        # Weighted combination with per-point renormalization
        weights = self.sdf_weights.view(1, -1) * valid_stack  # (N, num_levels)
        weight_sum = weights.sum(dim=-1, keepdim=True).clamp(min=1e-8)  # (N, 1)
        weights_normalized = weights / weight_sum  # (N, num_levels)

        sdf_combined = (sdf_stack * weights_normalized).sum(dim=-1, keepdim=True)  # (N, 1)

        # Assemble output: [SDF_combined, RGB_finest, weight_finest]
        output = finest_feats.clone()
        output[..., 0:1] = sdf_combined

        return output, finest_masks

    # -------------------------------------------------------------------------
    # Parameter access
    # -------------------------------------------------------------------------
    def parameters(self, recurse: bool = True):
        """Return parameters from all levels."""
        for level in self.levels:
            yield from level.parameters(recurse=recurse)

    def named_parameters(self, prefix: str = "", recurse: bool = True):
        for i, level in enumerate(self.levels):
            level_prefix = f"{prefix}levels.{i}." if prefix else f"levels.{i}."
            yield from level.named_parameters(prefix=level_prefix, recurse=recurse)
