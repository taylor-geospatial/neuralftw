# Copyright (c) Taylor Geospatial. All rights reserved.
# Licensed under the MIT License.

from pathlib import Path

import numpy as np
import pytest
import torch

import neuralftw.models.galileo as galileo_mod
from neuralftw.models.galileo import Galileo_Weights, GalileoLocationEncoder, galileo


def _fake_encoder_ckpt(
    ref: GalileoLocationEncoder, *, backbone_prefix: bool
) -> dict[str, object]:
    pfx = '.backbone' if backbone_prefix else ''
    sd: dict[str, object] = {
        'static_embed.location.weight': ref.encoder.loc_proj.weight.detach().clone(),
        'static_embed.location.bias': ref.encoder.loc_proj.bias.detach().clone(),
        'st_channel_embed': ref.encoder.st_channel_embed.detach().clone(),
        'norm.weight': ref.encoder.norm.weight.detach().clone(),
        'norm.bias': ref.encoder.norm.bias.detach().clone(),
        'unused_meta': 'ignored',
        'space_embed.S2.weight': torch.zeros(2, 2),
    }
    for k, v in ref.encoder.state_dict().items():
        if k.startswith('blocks.'):
            key = k.replace('blocks.', f'blocks{pfx}.', 1) if backbone_prefix else k
            sd[key] = v.detach().clone()
    return sd


def _fake_decoder_ckpt(ref: GalileoLocationEncoder) -> dict[str, object]:
    assert ref.decoder is not None
    sd: dict[str, object] = {
        k: v.detach().clone()
        for k, v in ref.decoder.state_dict().items()
        if k not in {'month_table', 'spatial_zero'}
    }
    sd['month_embed.weight'] = torch.zeros(12, 4)
    return sd


class TestGalileoLocationEncoder:
    @pytest.mark.parametrize('use_decoder', [False, True])
    @pytest.mark.parametrize('batch_size', [1, 5])
    def test_untrained_dynamic_batch(self, use_decoder: bool, batch_size: int) -> None:
        enc = GalileoLocationEncoder(
            use_decoder=use_decoder,
            months=(1, 7),
            embed_dim=16,
            depth=1,
            num_heads=2,
            mlp_ratio=2,
            decoder_depth=1,
            decoder_num_heads=2,
            decoder_mlp_ratio=2,
        )
        expected_name = 'galileo-tiny-dec' if use_decoder else 'galileo-tiny'
        expected_dim = 64 if use_decoder else 16
        assert enc.name == expected_name
        assert enc.embed_dim == expected_dim

        coords = torch.linspace(-60.0, 60.0, batch_size * 2).reshape(batch_size, 2)
        original = coords.clone()
        out = enc(
            coords,
            year=torch.full((batch_size,), 2024.0),
            month=torch.full((batch_size,), 6.0),
        )
        assert torch.equal(coords, original)
        assert out.shape == (batch_size, expected_dim)
        assert out.dtype == torch.float32
        assert torch.isfinite(out).all()

        encoded = enc.encode(coords[:, 0].numpy(), coords[:, 1].numpy())
        assert encoded.shape == (batch_size, expected_dim)
        assert np.allclose(encoded, out.detach().numpy(), atol=1e-6)

    @pytest.mark.parametrize('backbone_prefix', [False, True])
    def test_load_local_checkpoints(
        self, tmp_path: Path, backbone_prefix: bool
    ) -> None:
        ref = GalileoLocationEncoder(
            use_decoder=True,
            embed_dim=16,
            depth=1,
            num_heads=2,
            mlp_ratio=2,
            decoder_depth=1,
            decoder_num_heads=2,
            decoder_mlp_ratio=2,
        )
        enc_path = tmp_path / f'encoder_{backbone_prefix}.pt'
        dec_path = tmp_path / f'decoder_{backbone_prefix}.pt'
        torch.save(_fake_encoder_ckpt(ref, backbone_prefix=backbone_prefix), enc_path)
        torch.save(_fake_decoder_ckpt(ref), dec_path)

        loaded = GalileoLocationEncoder(
            checkpoint=enc_path,
            decoder_checkpoint=dec_path,
            use_decoder=True,
            embed_dim=16,
            depth=1,
            num_heads=2,
            mlp_ratio=2,
            decoder_depth=1,
            decoder_num_heads=2,
            decoder_mlp_ratio=2,
        )
        coords = torch.tensor([[-89.0, 35.75], [13.4, 52.52]])
        assert torch.allclose(ref(coords), loaded(coords), atol=1e-6)

    @pytest.mark.parametrize('use_decoder', [False, True])
    def test_weights_enum_and_factory(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_decoder: bool
    ) -> None:
        w = Galileo_Weights.verify('DEFAULT')
        assert w is Galileo_Weights.TINY
        assert w.repo_id == 'nasaharvest/galileo'
        assert w.filename == 'models/tiny/encoder.pt'
        assert w.meta['embed_dim'] == 192
        assert w.meta['license'] == 'Apache-2.0'

        # Use NANO dimensions (128, depth=4, dec_depth=2) for fast full-path load test
        ref = GalileoLocationEncoder(
            use_decoder=use_decoder,
            embed_dim=128,
            depth=4,
            num_heads=8,
            mlp_ratio=4,
            decoder_depth=2,
            decoder_num_heads=8,
            decoder_mlp_ratio=2,
        )
        enc_path = tmp_path / 'nano_encoder.pt'
        dec_path = tmp_path / 'nano_decoder.pt'
        torch.save(_fake_encoder_ckpt(ref, backbone_prefix=False), enc_path)
        if use_decoder:
            torch.save(_fake_decoder_ckpt(ref), dec_path)

        monkeypatch.setattr(Galileo_Weights, 'download', lambda self: str(enc_path))
        monkeypatch.setattr(
            galileo_mod,
            'hf_download',
            lambda repo_id, filename, revision=None: str(dec_path),
        )

        model = galileo(weights='NANO', use_decoder=use_decoder)
        assert model.name == ('galileo-nano-dec' if use_decoder else 'galileo-nano')
        assert model.embed_dim == (512 if use_decoder else 128)
        coords = torch.tensor([[-89.0, 35.75], [151.21, -33.87]])
        assert torch.allclose(ref(coords), model(coords), atol=1e-6)

    def test_errors(self, tmp_path: Path) -> None:
        bad_ckpt = tmp_path / 'bad.pt'
        torch.save([1, 2, 3], bad_ckpt)

        with pytest.raises(ValueError, match='at most one'):
            GalileoLocationEncoder(weights=Galileo_Weights.TINY, checkpoint=bad_ckpt)
        with pytest.raises(ValueError, match='decoder_checkpoint requires use_decoder'):
            GalileoLocationEncoder(decoder_checkpoint=bad_ckpt, use_decoder=False)
        with pytest.raises(ValueError, match='months must be'):
            GalileoLocationEncoder(months=())
        with pytest.raises(ValueError, match='months must be'):
            GalileoLocationEncoder(months=(12,))
        with pytest.raises(TypeError, match='Expected state dict mapping'):
            GalileoLocationEncoder(checkpoint=bad_ckpt)
        with pytest.raises(ValueError, match='Invalid weights'):
            galileo(weights='DOES_NOT_EXIST')
