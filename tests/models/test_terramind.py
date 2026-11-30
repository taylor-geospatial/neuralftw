# Copyright (c) Taylor Geospatial. All rights reserved.
# Licensed under the MIT License.

from pathlib import Path

import numpy as np
import pytest
import torch

from neuralftw.models.terramind import (
    TerraMind_Weights,
    TerraMindLocationEncoder,
    terramind,
)


def _fake_tm_ckpt(
    ref: TerraMindLocationEncoder, *, wrap_model: bool = False
) -> dict[str, object]:
    sd: dict[str, object] = {}
    for k, v in ref.backbone.state_dict().items():
        if k in {'token_emb.weight', 'mod_emb', 'pos_emb'}:
            sd[f'encoder_embeddings.coords.{k}'] = v.detach().clone()
        else:
            sd[k] = v.detach().clone()
    sd['decoder.0.norm1.weight'] = torch.ones(4)
    sd['non_tensor_meta'] = 'ignored'
    return {'model': sd} if wrap_model else sd


class TestTerraMindLocationEncoder:
    @pytest.mark.parametrize('gated_mlp', [False, True])
    @pytest.mark.parametrize('batch_size', [1, 5])
    def test_untrained_dynamic_batch(self, gated_mlp: bool, batch_size: int) -> None:
        enc = TerraMindLocationEncoder(
            dim=16,
            depth=1,
            num_heads=2,
            mlp_ratio=4,
            qkv_bias=not gated_mlp,
            proj_bias=not gated_mlp,
            mlp_bias=not gated_mlp,
            gated_mlp=gated_mlp,
            vocab_size=7000,
            max_pos_len=8,
        )
        assert enc.name == 'terramind-base'
        assert enc.embed_dim == 16

        # Includes -0.05 to verify the -0.00 edge case encodes cleanly
        coords = torch.tensor(
            [
                [-0.05, -0.05],
                [-89.0, 35.75],
                [180.0, 90.0],
                [-180.0, -90.0],
                [13.4, 52.52],
            ][:batch_size],
            dtype=torch.float32,
        )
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

        encoded = enc.encode(coords[:, 0].numpy(), coords[:, 1].numpy())
        assert encoded.shape == (batch_size, 16)
        assert np.allclose(encoded, out.detach().numpy(), atol=1e-6)

    @pytest.mark.parametrize('wrap_model', [False, True])
    def test_load_local_checkpoint(self, tmp_path: Path, wrap_model: bool) -> None:
        ref = TerraMindLocationEncoder(
            dim=16,
            depth=1,
            num_heads=2,
            mlp_ratio=4,
            qkv_bias=False,
            proj_bias=False,
            mlp_bias=False,
            gated_mlp=True,
            vocab_size=7000,
            max_pos_len=8,
        )
        ckpt = tmp_path / f'tm_{wrap_model}.pt'
        torch.save(_fake_tm_ckpt(ref, wrap_model=wrap_model), ckpt)

        loaded = TerraMindLocationEncoder(
            checkpoint=ckpt,
            dim=16,
            depth=1,
            num_heads=2,
            mlp_ratio=4,
            qkv_bias=False,
            proj_bias=False,
            mlp_bias=False,
            gated_mlp=True,
            vocab_size=7000,
            max_pos_len=8,
        )
        coords = torch.tensor([[-89.0, 35.75], [-0.05, -0.05]])
        assert torch.allclose(ref(coords), loaded(coords), atol=1e-6)

    def test_weights_enum_and_factory(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        w = TerraMind_Weights.verify('DEFAULT')
        assert w is TerraMind_Weights.BASE
        assert w.repo_id == 'ibm-esa-geospatial/TerraMind-1.0-base'
        assert w.filename == 'TerraMind_v1_base.pt'
        assert w.meta['dim'] == 768
        assert w.meta['gated_mlp'] is True
        assert w.meta['license'] == 'Apache-2.0'

        ref = TerraMindLocationEncoder(
            dim=192,
            depth=12,
            num_heads=3,
            mlp_ratio=4,
            qkv_bias=True,
            proj_bias=True,
            mlp_bias=True,
            gated_mlp=False,
        )
        ckpt = tmp_path / 'tm_tiny.pt'
        torch.save(_fake_tm_ckpt(ref, wrap_model=True), ckpt)
        monkeypatch.setattr(TerraMind_Weights, 'download', lambda self: str(ckpt))

        model = terramind(weights='TINY')
        assert model.name == 'terramind-tiny'
        assert model.embed_dim == 192
        coords = torch.tensor([[-89.0, 35.75], [0.0, 0.0]])
        assert torch.allclose(ref(coords), model(coords), atol=1e-6)

    def test_errors(self, tmp_path: Path) -> None:
        bad = tmp_path / 'bad.pt'
        torch.save([1, 2, 3], bad)

        with pytest.raises(ValueError, match='at most one'):
            TerraMindLocationEncoder(weights=TerraMind_Weights.BASE, checkpoint=bad)
        with pytest.raises(TypeError, match='Expected state dict mapping'):
            TerraMindLocationEncoder(checkpoint=bad)
        with pytest.raises(ValueError, match='Invalid weights'):
            terramind(weights='DOES_NOT_EXIST')
