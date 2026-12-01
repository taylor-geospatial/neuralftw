# Copyright (c) Taylor Geospatial. All rights reserved.
# Licensed under the MIT License.

"""NeRF-Earth spherical hash-grid SIREN location encoder."""

import math
import os
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as fn

from .._types import Path
from ._base import LocationEncoder, Weights, WeightsEnum
from ._utils import load_safetensors

_ZOO_REPO = 'taylor-geospatial/neuralftw-zoo'
_PRIMES: tuple[int, int, int] = (1, 2_654_435_761, 805_459_861)
_CORNERS: tuple[tuple[int, int, int], ...] = tuple(
    ((corner & 1), ((corner >> 1) & 1), ((corner >> 2) & 1)) for corner in range(8)
)


def _tree_cat(tensors: list[Tensor], *, dim: int = -1, max_arity: int = 4) -> Tensor:
    """Concatenate *tensors* via a balanced tree with bounded ONNX ``Concat`` arity."""
    current = list(tensors)
    while len(current) > 1:
        next_level: list[Tensor] = []
        for idx in range(0, len(current), max_arity):
            chunk = current[idx : idx + max_arity]
            next_level.append(
                chunk[0] if len(chunk) == 1 else torch.cat(chunk, dim=dim)
            )
        current = next_level
    return current[0]


class SphericalHashGrid(nn.Module):
    """Multiresolution hash grid evaluated at unit-sphere Cartesian points."""

    _corners: Tensor

    def __init__(
        self,
        num_levels: int = 12,
        features_per_level: int = 2,
        log2_hashmap_size: int = 15,
        base_resolution: int = 8,
        finest_resolution: int = 512,
        include_input: bool = True,
    ) -> None:
        """Initialize a new SphericalHashGrid instance.

        Args:
            num_levels: Number of multiresolution hash-grid levels.
            features_per_level: Feature dimensionality stored per hash entry.
            log2_hashmap_size: Base-2 logarithm of entries per level hash table.
            base_resolution: Coarsest spatial grid resolution.
            finest_resolution: Finest spatial grid resolution.
            include_input: Whether to prepend unit-sphere ``(x, y, z)`` coordinates.
        """
        super().__init__()
        growth = math.exp(
            math.log(finest_resolution / base_resolution) / max(1, num_levels - 1)
        )
        self.resolutions: list[int] = [
            max(2, round(base_resolution * growth**level))
            for level in range(num_levels)
        ]
        self.table_size = 1 << log2_hashmap_size
        self.include_input = include_input
        self.tables = nn.ParameterList(
            nn.Parameter(torch.zeros(self.table_size, features_per_level))
            for _ in range(num_levels)
        )
        self.output_dim = num_levels * features_per_level + 3 * int(include_input)
        self.register_buffer(
            '_corners', torch.tensor(_CORNERS, dtype=torch.int64), persistent=False
        )

    def forward(self, coords: Tensor) -> Tensor:
        """Encode ``(lon, lat)`` degrees via trilinear spherical hash lookup.

        Args:
            coords: Coordinate tensor of shape ``(..., 2)`` in ``(lon, lat)``
                WGS84 degrees.

        Returns:
            Float32 feature tensor of shape ``(..., output_dim)``.
        """
        lon = torch.deg2rad(coords[..., 0])
        lat = torch.deg2rad(coords[..., 1])
        cos_lat = torch.cos(lat)
        xyz = torch.stack(
            (cos_lat * torch.cos(lon), cos_lat * torch.sin(lon), torch.sin(lat)), dim=-1
        )
        unit = (xyz + 1.0) * 0.5
        corners = self._corners.to(device=xyz.device)
        batch_shape = xyz.shape[:-1]

        outputs: list[Tensor] = [xyz] if self.include_input else []
        for resolution, table in zip(self.resolutions, self.tables, strict=True):
            position = unit * float(resolution - 1)
            base = torch.floor(position).to(torch.int64)
            fraction = position - base.to(dtype=position.dtype)

            corners_xyz = base.unsqueeze(-2) + corners
            x = corners_xyz[..., 0]
            y = corners_xyz[..., 1]
            z = corners_xyz[..., 2]
            indices = torch.remainder(
                (x * _PRIMES[0]) ^ (y * _PRIMES[1]) ^ (z * _PRIMES[2]), self.table_size
            )
            gathered = fn.embedding(indices, table).to(dtype=torch.float32)

            fx = fraction[..., 0]
            fy = fraction[..., 1]
            fz = fraction[..., 2]
            wx = torch.stack((1.0 - fx, fx), dim=-1)
            wy = torch.stack((1.0 - fy, fy), dim=-1)
            wz = torch.stack((1.0 - fz, fz), dim=-1)
            weights = (
                wz.unsqueeze(-1).unsqueeze(-1)
                * wy.unsqueeze(-2).unsqueeze(-1)
                * wx.unsqueeze(-2).unsqueeze(-2)
            ).reshape(*batch_shape, 8, 1)
            outputs.append((gathered * weights).sum(dim=-2))

        return _tree_cat(outputs, dim=-1, max_arity=4)


class SirenTower(nn.Module):
    """Sine-activated MLP with a linear output layer."""

    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        out_features: int,
        depth: int,
        w0_first: float = 30.0,
        w0: float = 1.0,
    ) -> None:
        """Initialize a new SirenTower instance.

        Args:
            in_features: Input feature dimensionality.
            hidden_features: Hidden layer width.
            out_features: Output embedding dimensionality.
            depth: Number of sine-activated hidden layers.
            w0_first: Frequency scaling factor for the first hidden layer.
            w0: Frequency scaling factor for subsequent hidden layers.
        """
        super().__init__()
        self.w0: list[float] = [w0_first] + [w0] * (depth - 1)
        self.hidden_layers = nn.ModuleList(
            nn.Linear(in_features if i == 0 else hidden_features, hidden_features)
            for i in range(depth)
        )
        self.output_layer = nn.Linear(hidden_features, out_features)

    def forward(self, x: Tensor) -> Tensor:
        """Apply the SIREN MLP layers and linear output projection.

        Args:
            x: Input feature tensor of shape ``(..., in_features)``.

        Returns:
            Output tensor of shape ``(..., out_features)``.
        """
        for w0, layer in zip(self.w0, self.hidden_layers, strict=True):
            x = torch.sin(w0 * layer(x))
        return self.output_layer(x)


def _normalize_nerf_earth_state_dict(
    state_dict: dict[str, Tensor],
) -> dict[str, Tensor]:
    """Validate and filter a NeRF-Earth checkpoint state dictionary.

    Args:
        state_dict: Raw state dictionary loaded from disk.

    Returns:
        Dictionary containing ``encoding.tables.*`` and ``location_tower.*``
        tensors.

    Raises:
        KeyError: If required NeRF-Earth hash-grid or SIREN tensors are missing.
    """
    filtered = {
        k: v
        for k, v in state_dict.items()
        if k.startswith(('encoding.tables.', 'location_tower.'))
    }
    has_tables = any(k.startswith('encoding.tables.') for k in filtered)
    has_output = (
        'location_tower.output_layer.weight' in filtered
        and 'location_tower.output_layer.bias' in filtered
    )
    if not (has_tables and has_output):
        raise KeyError(
            'Could not find NeRF-Earth encoding.tables and location_tower weights.'
        )
    return filtered


class NeRFEarth_Weights(WeightsEnum):  # noqa: N801
    """Pretrained NeRF-Earth location encoder weights.

    Trained by Caleb Robinson (``calebrob6/nerf-earth``, MIT license, no
    accompanying paper) on geotagged Wikipedia articles and Overture Maps
    (OSM-derived) labels.
    """

    N10 = Weights(
        repo_id=_ZOO_REPO,
        filename='nerf-earth-n10/model.safetensors',
        meta={
            'embed_dim': 1023,
            'num_levels': 16,
            'features_per_level': 4,
            'log2_hashmap_size': 24,
            'base_resolution': 8,
            'finest_resolution': 16384,
            'include_input': True,
            'hidden_features': 4096,
            'depth': 4,
            'w0_first': 30.0,
            'w0': 1.0,
            'source_repo': 'calebrob6/nerf-earth',
            'source_model': 'n10',
            'sha256': (
                '5f0a8298c913aabcb20fd12b1c6e7c2e13b09facdd696ac42da13b5635a422e3'
            ),
            'onnx_sha256': (
                'a21ea29e5f62804cb524b826b241d7ddb5e84e449beed8e6b4aeaa4c9e1814dd'
            ),
            'license': 'MIT',
        },
    )
    SMOOTH_GLOBAL = Weights(
        repo_id=_ZOO_REPO,
        filename='nerf-earth-smooth-global/model.safetensors',
        meta={
            'embed_dim': 256,
            'num_levels': 12,
            'features_per_level': 2,
            'log2_hashmap_size': 15,
            'base_resolution': 8,
            'finest_resolution': 512,
            'include_input': True,
            'hidden_features': 512,
            'depth': 3,
            'w0_first': 30.0,
            'w0': 1.0,
            'source_repo': 'calebrob6/nerf-earth',
            'source_model': 'smooth_global_seed65',
            'sha256': (
                'e8a65e1651d716c84c7b58ba31f2ddaf40b341397544aee63c9d3fd1511feec2'
            ),
            'onnx_sha256': (
                '87e5f8b3fb760be80f31266e1fcd012e9fd679885e2119f67f8704674f2b4b7b'
            ),
            'license': 'MIT',
        },
    )
    HASHGRID_DEPTH4 = Weights(
        repo_id=_ZOO_REPO,
        filename='nerf-earth-hashgrid-depth4/model.safetensors',
        meta={
            'embed_dim': 256,
            'num_levels': 12,
            'features_per_level': 2,
            'log2_hashmap_size': 15,
            'base_resolution': 8,
            'finest_resolution': 512,
            'include_input': True,
            'hidden_features': 512,
            'depth': 4,
            'w0_first': 30.0,
            'w0': 1.0,
            'source_repo': 'calebrob6/nerf-earth',
            'source_model': 'hashgrid_depth4_seed54',
            'sha256': (
                '1187ee3cde5f8c779d716d4ab241ebbf73dbb478cbf11bcb6b0742d1c11561f7'
            ),
            'onnx_sha256': (
                'cee48b0e5b29f33158cfe7b74ece1b17be90e7d50534b46bd6c27c9b9f224e4c'
            ),
            'license': 'MIT',
        },
    )


class NeRFEarthLocationEncoder(LocationEncoder):
    """NeRF-Earth spherical multiresolution hash-grid + SIREN location encoder.

    Trained by Caleb Robinson (``calebrob6/nerf-earth``, MIT license, no
    accompanying paper) using ~12.7M geotagged Wikipedia articles (320
    languages), GeoCLIP distillation (``smooth_global_seed65``), and Overture
    Maps labels + teacher distillation (``n10``). Accepts universal ``(lon,
    lat)`` WGS84 coordinates in degrees (handling the upstream ``(lat, lon)``
    convention internally), returns unit-length L2-normalized float32
    embeddings, and ignores optional *year* and *month* inputs.
    """

    name: str = 'nerf-earth'

    def __init__(
        self,
        embed_dim: int = 256,
        num_levels: int = 12,
        features_per_level: int = 2,
        log2_hashmap_size: int = 15,
        base_resolution: int = 8,
        finest_resolution: int = 512,
        include_input: bool = True,
        hidden_features: int = 512,
        depth: int = 3,
        w0_first: float = 30.0,
        w0: float = 1.0,
        *,
        weights: NeRFEarth_Weights | str | None = None,
        checkpoint: Path | None = None,
        device: str | torch.device = 'cpu',
        batch_size: int = 8192,
    ) -> None:
        """Initialize a new NeRFEarthLocationEncoder instance.

        Args:
            embed_dim: Output embedding dimensionality.
            num_levels: Number of multiresolution hash-grid levels.
            features_per_level: Feature channels stored per hash entry.
            log2_hashmap_size: Base-2 logarithm of entries per level hash table.
            base_resolution: Coarsest spatial grid resolution.
            finest_resolution: Finest spatial grid resolution.
            include_input: Whether to concatenate unit-sphere ``(x, y, z)``.
            hidden_features: Width of the SIREN MLP hidden layers.
            depth: Number of sine-activated hidden layers in :class:`SirenTower`.
            w0_first: Frequency scaling for the first SIREN hidden layer.
            w0: Frequency scaling for subsequent SIREN hidden layers.
            weights: Pretrained :class:`NeRFEarth_Weights` enum member or name.
            checkpoint: Local path to a NeRF-Earth ``.safetensors`` or ``.pt``
                checkpoint.
            device: Target device for inference.
            batch_size: Batch size used by :meth:`encode`.

        Raises:
            ValueError: If both *weights* and *checkpoint* are specified.
        """
        super().__init__(device=device, batch_size=batch_size)
        if weights is not None and checkpoint is not None:
            raise ValueError('Specify at most one of weights or checkpoint.')

        raw_state: dict[str, Tensor] | None = None
        if weights is not None:
            resolved = NeRFEarth_Weights.verify(weights)
            embed_dim = int(resolved.meta['embed_dim'])
            num_levels = int(resolved.meta['num_levels'])
            features_per_level = int(resolved.meta['features_per_level'])
            log2_hashmap_size = int(resolved.meta['log2_hashmap_size'])
            base_resolution = int(resolved.meta['base_resolution'])
            finest_resolution = int(resolved.meta['finest_resolution'])
            include_input = bool(resolved.meta['include_input'])
            hidden_features = int(resolved.meta['hidden_features'])
            depth = int(resolved.meta['depth'])
            w0_first = float(resolved.meta['w0_first'])
            w0 = float(resolved.meta['w0'])
            raw_state = load_safetensors(resolved.download(), device=self.device)
        elif checkpoint is not None:
            raw_state = self._load_checkpoint(checkpoint)

        self.embed_dim = embed_dim
        if raw_state is not None:
            normalized = _normalize_nerf_earth_state_dict(raw_state)
            # Build on meta device before assign=True to avoid doubling peak RAM
            # for the 4.5 GB n10 hash tables.
            with torch.device('meta'):
                self.encoding = SphericalHashGrid(
                    num_levels=num_levels,
                    features_per_level=features_per_level,
                    log2_hashmap_size=log2_hashmap_size,
                    base_resolution=base_resolution,
                    finest_resolution=finest_resolution,
                    include_input=include_input,
                )
                self.location_tower = SirenTower(
                    in_features=self.encoding.output_dim,
                    hidden_features=hidden_features,
                    out_features=embed_dim,
                    depth=depth,
                    w0_first=w0_first,
                    w0=w0,
                )
            self.load_state_dict(normalized, strict=True, assign=True)
            self.encoding.register_buffer(
                '_corners',
                torch.tensor(_CORNERS, dtype=torch.int64, device=self.device),
                persistent=False,
            )
            self.to(self.device)
        else:
            self.encoding = SphericalHashGrid(
                num_levels=num_levels,
                features_per_level=features_per_level,
                log2_hashmap_size=log2_hashmap_size,
                base_resolution=base_resolution,
                finest_resolution=finest_resolution,
                include_input=include_input,
            )
            self.location_tower = SirenTower(
                in_features=self.encoding.output_dim,
                hidden_features=hidden_features,
                out_features=embed_dim,
                depth=depth,
                w0_first=w0_first,
                w0=w0,
            )
            self.to(self.device)
        self.eval()

    @staticmethod
    def _load_checkpoint(path: Path) -> dict[str, Tensor]:
        """Load a local safetensors or PyTorch checkpoint payload."""
        if os.path.splitext(os.fspath(path))[1] == '.safetensors':
            return load_safetensors(path, device='cpu')
        payload = torch.load(os.fspath(path), map_location='cpu', weights_only=True)
        if isinstance(payload, dict) and 'state_dict' in payload:
            return payload['state_dict']
        return payload

    def forward(
        self, coords: Tensor, year: Tensor | None = None, month: Tensor | None = None
    ) -> Tensor:
        """Encode ``(lon, lat)`` coordinates in degrees into unit embeddings.

        Args:
            coords: Coordinate tensor of shape ``(B, 2)`` in ``(lon, lat)`` WGS84
                degrees.
            year: Unused temporal parameter.
            month: Unused temporal parameter.

        Returns:
            L2-normalized float32 embedding tensor of shape ``(B, embed_dim)``.
        """
        features = self.location_tower(self.encoding(coords.to(dtype=torch.float32)))
        return fn.normalize(features, p=2, dim=-1).to(dtype=torch.float32)


def nerf_earth(
    weights: NeRFEarth_Weights | str | None = NeRFEarth_Weights.N10,
    *,
    device: str | torch.device = 'cpu',
    batch_size: int = 8192,
    **kwargs: Any,
) -> NeRFEarthLocationEncoder:
    """Create a NeRF-Earth spherical hash-grid SIREN location encoder.

    Pretrained by Caleb Robinson (``calebrob6/nerf-earth``, MIT license, no
    accompanying paper) on geotagged Wikipedia articles and Overture Maps.

    Args:
        weights: Pretrained weights enum member, member name, or ``None``.
        device: Target device for inference.
        batch_size: Batch size used by :meth:`~LocationEncoder.encode`.
        **kwargs: Additional keyword arguments forwarded to
            :class:`NeRFEarthLocationEncoder`.

    Returns:
        Configured :class:`NeRFEarthLocationEncoder` instance.
    """
    return NeRFEarthLocationEncoder(
        weights=weights, device=device, batch_size=batch_size, **kwargs
    )


__all__ = (
    'NeRFEarthLocationEncoder',
    'NeRFEarth_Weights',
    'SirenTower',
    'SphericalHashGrid',
    'nerf_earth',
)
