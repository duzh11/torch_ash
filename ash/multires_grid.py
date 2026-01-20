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

    @property
    def finest(self) -> UnBoundedSparseDenseGrid:
        """Return the finest (level 0) grid."""
        return self.levels[0]

    def __getattr__(self, name: str):
        """
        Delegate unknown attributes/methods to the finest level.

        This keeps the wrapper thin and largely compatible with UnBoundedSparseDenseGrid
        while preserving explicit multi-resolution behaviors (forward/meshing/params).
        """
        try:
            return super().__getattr__(name)
        except AttributeError:
            # Avoid recursion by reading `levels` directly.
            levels = object.__getattribute__(self, "levels")
            if len(levels) == 0:
                raise
            return getattr(levels[0], name)

    @torch.no_grad()
    def combined_tsdf_for_marching_cubes(
        self, interpolation: Literal["nearest", "linear", "smooth_step"] = "linear"
    ) -> torch.Tensor:
        """Combine multi-level SDF on finest grid topology for meshing."""
        grid_coords, cell_coords, grid_indices, _ = self.finest.items()
        world_coords = self.finest.cell_to_world(grid_coords, cell_coords)

        sdf_values: List[torch.Tensor] = []
        sdf_valid: List[torch.Tensor] = []

        for level in self.levels:
            feats, masks = level(world_coords, interpolation=interpolation)
            sdf_values.append(feats[..., 0:1])
            sdf_valid.append(masks.view(-1, 1))

        sdf_stack = torch.cat(sdf_values, dim=-1)
        valid_stack = torch.cat(sdf_valid, dim=-1).float()

        weights = self.sdf_weights.view(1, -1) * valid_stack
        weight_sum = weights.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        weights_normalized = weights / weight_sum
        sdf_combined = (sdf_stack * weights_normalized).sum(dim=-1, keepdim=True)

        num_cells = self.finest.num_cells_per_grid
        sdf_combined = sdf_combined.view(-1, num_cells)
        tsdfs = torch.zeros(
            (self.finest.num_embeddings, num_cells),
            device=sdf_combined.device,
            dtype=sdf_combined.dtype,
        )
        tsdfs[grid_indices.view(-1)] = sdf_combined
        return tsdfs

    def marching_cubes(
        self,
        tsdfs: torch.Tensor,
        weights: torch.Tensor,
        color_fn,
        normal_fn,
        iso_value: float = 0.0,
        weight_thr: float = 1.0,
        vertices_only: bool = False,
        combine_tsdf: bool = True,
    ):
        if combine_tsdf and self.num_levels > 1:
            tsdfs = self.combined_tsdf_for_marching_cubes(interpolation="linear")
        return self.finest.marching_cubes(
            tsdfs, weights, color_fn, normal_fn, iso_value, weight_thr, vertices_only
        )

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
