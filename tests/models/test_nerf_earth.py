# Copyright (c) Taylor Geospatial. All rights reserved.
# Licensed under the MIT License.

from pathlib import Path

import numpy as np
import pytest
import safetensors.torch
import torch

from neuralftw.models.nerf_earth import (
    _CORNERS,
    _PRIMES,
    NeRFEarth_Weights,
    NeRFEarthLocationEncoder,
    SphericalHashGrid,
    _normalize_nerf_earth_state_dict,
    _tree_cat,
    nerf_earth,
)


def _reference_hash_grid(grid: SphericalHashGrid, coords: torch.Tensor) -> torch.Tensor:
    """Reference upstream loop implementation for exact parity verification."""
    lon = torch.deg2rad(coords[..., 0])
    lat = torch.deg2rad(coords[..., 1])
    cos_lat = torch.cos(lat)
    xyz = torch.stack(
        (cos_lat * torch.cos(lon), cos_lat * torch.sin(lon), torch.sin(lat)), dim=-1
    )
    unit = (xyz + 1.0) * 0.5
    corners = torch.tensor(_CORNERS, dtype=torch.int64, device=xyz.device)
    outputs = [xyz] if grid.include_input else []
    for resolution, table in zip(grid.resolutions, grid.tables, strict=True):
        position = unit * (resolution - 1)
        base = torch.floor(position).to(torch.int64)
        fraction = position - base
        level = torch.zeros(*position.shape[:-1], table.shape[1], device=xyz.device)
        for bits in corners:
            weight = torch.where(bits.bool(), fraction, 1.0 - fraction).prod(
                -1, keepdim=True
            )
            x, y, z = (base + bits).unbind(-1)
            index = torch.remainder(
                x * _PRIMES[0] ^ y * _PRIMES[1] ^ z * _PRIMES[2], grid.table_size
            )
            level = level + weight * table[index].float()
        outputs.append(level)
    return torch.cat(outputs, dim=-1)


class TestNeRFEarthLocationEncoder:
    def test_tree_cat_and_hash_grid_parity(self) -> None:
        # Single-element and remainder-1 chunk branches in _tree_cat
        single = [torch.ones(2, 3)]
        assert torch.equal(_tree_cat(single), single[0])
        five = [torch.full((2, 2), float(i)) for i in range(5)]
        assert torch.equal(_tree_cat(five, max_arity=4), torch.cat(five, dim=-1))

        coords = torch.tensor(
            [[-122.4194, 37.7749], [0.0, 0.0], [180.0, 89.9], [-180.0, -89.9]],
            dtype=torch.float32,
        )
        for include_input in (True, False):
            grid = SphericalHashGrid(
                num_levels=5,
                features_per_level=2,
                log2_hashmap_size=6,
                base_resolution=4,
                finest_resolution=32,
                include_input=include_input,
            )
            gen = torch.Generator().manual_seed(42)
            with torch.no_grad():
                for table in grid.tables:
                    table.copy_(torch.randn(table.shape, generator=gen))
            got = grid(coords)
            ref = _reference_hash_grid(grid, coords)
            assert got.shape == (4, grid.output_dim)
            assert torch.allclose(got, ref, atol=1e-6)

    @pytest.mark.parametrize('batch_size', [1, 7])
    def test_untrained_dynamic_batch(self, batch_size: int) -> None:
        enc = NeRFEarthLocationEncoder(
            embed_dim=16,
            num_levels=3,
            features_per_level=2,
            log2_hashmap_size=5,
            base_resolution=4,
            finest_resolution=16,
            hidden_features=32,
            depth=2,
        )
        assert enc.name == 'nerf-earth'
        assert enc.embed_dim == 16

        coords = torch.linspace(-60.0, 60.0, batch_size * 2).reshape(batch_size, 2)
        original = coords.clone()
        out = enc(
            coords,
            year=torch.full((batch_size,), 2024.0),
            month=torch.full((batch_size,), 6.0),
        )
        assert torch.equal(coords, original)
        assert out.shape == (batch_size, 16)
        assert out.dtype == torch.float32
        assert torch.isfinite(out).all()
        norms = torch.linalg.norm(out, dim=-1)
        assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

        encoded = enc.encode(coords[:, 0].numpy(), coords[:, 1].numpy())
        assert encoded.shape == (batch_size, 16)
        assert np.allclose(encoded, out.detach().numpy(), atol=1e-6)

    def test_load_safetensors_and_pt_checkpoints(self, tmp_path: Path) -> None:
        ref = NeRFEarthLocationEncoder(
            embed_dim=12,
            num_levels=2,
            features_per_level=2,
            log2_hashmap_size=5,
            base_resolution=4,
            finest_resolution=8,
            hidden_features=16,
            depth=2,
        )
        with torch.no_grad():
            for table in ref.encoding.tables:
                table.uniform_(-0.1, 0.1)

        coords = torch.tensor([[13.40, 52.52], [-122.42, 37.77]])
        ref_out = ref(coords)

        raw = {k: v.clone() for k, v in ref.state_dict().items()}
        raw['unused_head.weight'] = torch.zeros(2, 2)

        st_path = tmp_path / 'nerf_earth.safetensors'
        safetensors.torch.save_file(raw, st_path)
        loaded_st = NeRFEarthLocationEncoder(
            embed_dim=12,
            num_levels=2,
            features_per_level=2,
            log2_hashmap_size=5,
            base_resolution=4,
            finest_resolution=8,
            hidden_features=16,
            depth=2,
            checkpoint=st_path,
        )
        assert torch.allclose(ref_out, loaded_st(coords), atol=1e-6)

        raw_pt = tmp_path / 'raw.pt'
        torch.save(ref.state_dict(), raw_pt)
        loaded_raw = NeRFEarthLocationEncoder(
            embed_dim=12,
            num_levels=2,
            features_per_level=2,
            log2_hashmap_size=5,
            base_resolution=4,
            finest_resolution=8,
            hidden_features=16,
            depth=2,
            checkpoint=raw_pt,
        )
        assert torch.allclose(ref_out, loaded_raw(coords), atol=1e-6)

        wrapped_pt = tmp_path / 'wrapped.pt'
        torch.save({'state_dict': ref.state_dict()}, wrapped_pt)
        loaded_wrapped = NeRFEarthLocationEncoder(
            embed_dim=12,
            num_levels=2,
            features_per_level=2,
            log2_hashmap_size=5,
            base_resolution=4,
            finest_resolution=8,
            hidden_features=16,
            depth=2,
            checkpoint=wrapped_pt,
        )
        assert torch.allclose(ref_out, loaded_wrapped(coords), atol=1e-6)

    def test_weights_enum_and_factory(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        expected = [
            ('N10', 'nerf-earth-n10/model.safetensors', 1023, 16, 4),
            ('SMOOTH_GLOBAL', 'nerf-earth-smooth-global/model.safetensors', 256, 12, 3),
            (
                'HASHGRID_DEPTH4',
                'nerf-earth-hashgrid-depth4/model.safetensors',
                256,
                12,
                4,
            ),
        ]
        for member, filename, dim, levels, depth in expected:
            w = NeRFEarth_Weights.verify(member)
            assert w.repo_id == 'taylor-geospatial/neuralftw-zoo'
            assert w.filename == filename
            assert w.meta['embed_dim'] == dim
            assert w.meta['num_levels'] == levels
            assert w.meta['depth'] == depth
            assert w.meta['license'] == 'MIT'
            assert len(w.meta['sha256']) == 64
            assert len(w.meta['onnx_sha256']) == 64

        ref = NeRFEarthLocationEncoder(
            embed_dim=256,
            num_levels=12,
            features_per_level=2,
            log2_hashmap_size=15,
            base_resolution=8,
            finest_resolution=512,
            include_input=True,
            hidden_features=512,
            depth=3,
        )
        ckpt = tmp_path / 'smooth_global.safetensors'
        safetensors.torch.save_file(ref.state_dict(), ckpt)
        monkeypatch.setattr(NeRFEarth_Weights, 'download', lambda self: str(ckpt))

        model = nerf_earth(weights='SMOOTH_GLOBAL')
        coords = torch.tensor([[13.40, 52.52], [-0.13, 51.51]])
        assert model.embed_dim == 256
        assert torch.allclose(ref(coords), model(coords), atol=1e-6)

    def test_errors(self, tmp_path: Path) -> None:
        bad_ckpt = tmp_path / 'bad.safetensors'
        safetensors.torch.save_file({'other.weight': torch.zeros(2, 2)}, bad_ckpt)

        with pytest.raises(ValueError, match='at most one'):
            NeRFEarthLocationEncoder(
                weights=NeRFEarth_Weights.SMOOTH_GLOBAL, checkpoint=bad_ckpt
            )
        with pytest.raises(KeyError, match='NeRF-Earth'):
            _normalize_nerf_earth_state_dict({'encoding.tables.0': torch.zeros(4, 2)})
        with pytest.raises(KeyError, match='NeRF-Earth'):
            _normalize_nerf_earth_state_dict(
                {
                    'location_tower.output_layer.weight': torch.zeros(2, 2),
                    'location_tower.output_layer.bias': torch.zeros(2),
                }
            )
        with pytest.raises(KeyError, match='NeRF-Earth'):
            _normalize_nerf_earth_state_dict(
                {
                    'encoding.tables.0': torch.zeros(4, 2),
                    'location_tower.output_layer.weight': torch.zeros(2, 2),
                }
            )
        with pytest.raises(ValueError, match='Invalid weights'):
            nerf_earth(weights='DOES_NOT_EXIST')
