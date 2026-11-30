# Copyright (c) Taylor Geospatial. All rights reserved.
# Licensed under the MIT License.

"""Galileo pretrained Earth-observation foundation model location encoder."""

import math
import os
from collections.abc import Sequence
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as fn

from .._types import Path
from ._base import LocationEncoder, Weights, WeightsEnum
from ._utils import hf_download, lonlat_to_xyz

_GALILEO_REPO = 'nasaharvest/galileo'
_LOCATION_STATIC_IDX = 1
_NUM_SPACE_TIME_GROUPS = 7
_NUM_SPACE_GROUPS = 3
_NUM_TIME_GROUPS = 3
_NUM_STATIC_GROUPS = 4
_DECODED_STATIC_IDXS = (0, 2, 3)


def _load_torch_state(path: Path) -> dict[str, Tensor]:
    """Load a PyTorch checkpoint mapping onto CPU and strip ``.backbone`` prefixes."""
    raw: Any = torch.load(os.fspath(path), map_location='cpu', weights_only=True)
    if not isinstance(raw, dict):
        raise TypeError(
            f'Expected state dict mapping in {path!r}, got {type(raw).__name__}.'
        )
    return {
        str(k).replace('.backbone', ''): v
        for k, v in raw.items()
        if isinstance(v, Tensor)
    }


def _sincos_1d_pos_embed(embed_dim: int, max_len: int) -> Tensor:
    """Compute Galileo's 1D sin-cos temporal position embedding table."""
    half = embed_dim // 2
    omega = torch.arange(half, dtype=torch.float32) / float(embed_dim) / 2.0
    omega = 1.0 / (10000.0**omega)
    pos = torch.arange(max_len, dtype=torch.float32)
    out = torch.outer(pos, omega)
    return torch.cat((torch.sin(out), torch.cos(out)), dim=1)


def _month_encoding_table(embed_dim: int) -> Tensor:
    """Compute Galileo's sinusoidal month encoding table for months 0..11."""
    half = embed_dim // 2
    angles = torch.arange(0, 12, dtype=torch.float32) / (12.0 / (2.0 * math.pi))
    sin_t = torch.sin(angles).unsqueeze(-1).expand(-1, half)
    cos_t = torch.cos(angles).unsqueeze(-1).expand(-1, half)
    return torch.cat((sin_t, cos_t), dim=-1)


def _spatial_origin_embed(embed_dim: int) -> Tensor:
    """Compute Galileo's 2D sin-cos spatial embedding at ``(h=0, w=0)``."""
    quarter = embed_dim // 4
    axis_zero = torch.cat(
        (torch.zeros(quarter, dtype=torch.float32), torch.ones(quarter)), dim=0
    )
    return torch.cat((axis_zero, axis_zero), dim=0)


class _GalileoAttention(nn.Module):
    """Multi-head self- or cross-attention matching Galileo's ViT blocks."""

    def __init__(self, dim: int, num_heads: int, *, cross_attn: bool = False) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.cross_attn = cross_attn
        self.q = nn.Linear(dim, dim, bias=True)
        self.k = nn.Linear(dim, dim, bias=True)
        self.v = nn.Linear(dim, dim, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: Tensor, y: Tensor | None = None) -> Tensor:
        bsz, seq_len, dim = x.shape
        kv_src = x if y is None else y
        kv_len = kv_src.shape[1]
        q = (
            self.q(x)
            .reshape(bsz, seq_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            self.k(kv_src)
            .reshape(bsz, kv_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v(kv_src)
            .reshape(bsz, kv_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        out = fn.scaled_dot_product_attention(q, k, v)
        return self.proj(out.transpose(1, 2).reshape(bsz, seq_len, dim))


class _GalileoMlp(nn.Module):
    """GELU feed-forward MLP matching Galileo's ViT blocks."""

    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim, bias=True)
        self.fc2 = nn.Linear(hidden_dim, dim, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(fn.gelu(self.fc1(x)))


class _GalileoBlock(nn.Module):
    """Pre-norm ViT encoder or cross-attention decoder block."""

    def __init__(
        self, dim: int, num_heads: int, mlp_ratio: int, *, cross_attn: bool = False
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = _GalileoAttention(dim, num_heads, cross_attn=cross_attn)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = _GalileoMlp(dim, int(dim * mlp_ratio))

    def forward(self, x: Tensor, y: Tensor | None = None) -> Tensor:
        x = x + self.attn(self.norm1(x), y)
        x = x + self.mlp(self.norm2(x))
        return x


class _GalileoLocationBackbone(nn.Module):
    """Location-only Galileo ViT encoder for unit-sphere ``(x, y, z)`` inputs."""

    def __init__(
        self, embed_dim: int, depth: int, num_heads: int, mlp_ratio: int
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.loc_proj = nn.Linear(3, embed_dim, bias=True)
        self.st_channel_embed = nn.Parameter(
            torch.zeros(_NUM_STATIC_GROUPS, embed_dim // 4)
        )
        self.blocks = nn.ModuleList(
            [
                _GalileoBlock(embed_dim, num_heads, mlp_ratio, cross_attn=False)
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, xyz: Tensor) -> Tensor:
        """Encode unit-sphere ``(B, 3)`` vectors into ``(B, embed_dim)`` tokens."""
        ch = self.st_channel_embed[_LOCATION_STATIC_IDX]
        pad = torch.zeros(
            self.embed_dim - ch.shape[0], dtype=xyz.dtype, device=xyz.device
        )
        loc_ch = torch.cat((ch, pad), dim=0).view(1, 1, self.embed_dim)
        x = self.loc_proj(xyz).unsqueeze(1) + loc_ch
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x).squeeze(1)


class _GalileoModalityDecoder(nn.Module):
    """Galileo cross-attention decoder querying all 4 EO modality groups from location."""

    pos_embed: Tensor
    month_table: Tensor
    spatial_zero: Tensor

    def __init__(
        self,
        embed_dim: int,
        depth: int,
        num_heads: int,
        mlp_ratio: int,
        max_sequence_length: int = 24,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        quarter = embed_dim // 4
        self.input_norm = nn.LayerNorm(embed_dim)
        self.encoder_to_decoder_embed = nn.Linear(embed_dim, embed_dim, bias=True)
        self.mask_token = nn.Parameter(torch.zeros(embed_dim))
        self.s_t_channel_embed = nn.Parameter(
            torch.zeros(_NUM_SPACE_TIME_GROUPS, quarter)
        )
        self.sp_channel_embed = nn.Parameter(torch.zeros(_NUM_SPACE_GROUPS, quarter))
        self.t_channel_embed = nn.Parameter(torch.zeros(_NUM_TIME_GROUPS, quarter))
        self.st_channel_embed = nn.Parameter(torch.zeros(_NUM_STATIC_GROUPS, quarter))
        self.register_buffer(
            'pos_embed', _sincos_1d_pos_embed(quarter, max_sequence_length)
        )
        self.register_buffer('month_table', _month_encoding_table(quarter))
        self.register_buffer('spatial_zero', _spatial_origin_embed(quarter))
        self.blocks = nn.ModuleList(
            [
                _GalileoBlock(embed_dim, num_heads, mlp_ratio, cross_attn=True)
                for _ in range(depth)
            ]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.to_output_embed = nn.Linear(embed_dim, embed_dim, bias=True)

    def _build_queries(self, months: tuple[int, ...], device: torch.device) -> Tensor:
        """Build `(M, embed_dim)` query tokens for all masked EO modality groups."""
        quarter = self.embed_dim // 4
        t_len = len(months)
        dtype = self.mask_token.dtype
        zeros_1 = torch.zeros(quarter, dtype=dtype, device=device)
        zeros_2 = torch.zeros(2 * quarter, dtype=dtype, device=device)
        zeros_3 = torch.zeros(3 * quarter, dtype=dtype, device=device)
        sp0 = self.spatial_zero.to(device=device, dtype=dtype)
        m_idx = torch.tensor(months, dtype=torch.long, device=device)
        m_emb = self.month_table[m_idx].to(dtype=dtype)  # (T, Q)
        p_emb = self.pos_embed[:t_len].to(dtype=dtype)  # (T, Q)

        # 1. Space-time queries: (T * 7, D)
        st_q = []
        for t in range(t_len):
            for c in range(_NUM_SPACE_TIME_GROUPS):
                st_q.append(
                    torch.cat(
                        (self.s_t_channel_embed[c], p_emb[t], m_emb[t], sp0), dim=0
                    )
                )
        # 2. Space queries: (3, D)
        sp_q = [
            torch.cat((self.sp_channel_embed[c], zeros_2, sp0), dim=0)
            for c in range(_NUM_SPACE_GROUPS)
        ]
        # 3. Time queries: (T * 3, D)
        t_q = []
        for t in range(t_len):
            for c in range(_NUM_TIME_GROUPS):
                t_q.append(
                    torch.cat(
                        (self.t_channel_embed[c], p_emb[t], m_emb[t], zeros_1), dim=0
                    )
                )
        # 4. Static queries excluding location: (3, D)
        stat_q = [
            torch.cat((self.st_channel_embed[c], zeros_3), dim=0)
            for c in _DECODED_STATIC_IDXS
        ]
        all_enc = torch.stack(st_q + sp_q + t_q + stat_q, dim=0)
        return self.mask_token.unsqueeze(0) + all_enc

    def forward(self, enc_loc: Tensor, months: tuple[int, ...]) -> Tensor:
        """Decode location tokens into 4 concatenated EO modality-group embeddings."""
        bsz = enc_loc.shape[0]
        quarter = self.embed_dim // 4
        zeros_3 = torch.zeros(3 * quarter, dtype=enc_loc.dtype, device=enc_loc.device)
        loc_ch = torch.cat(
            (self.st_channel_embed[_LOCATION_STATIC_IDX], zeros_3), dim=0
        ).view(1, 1, self.embed_dim)
        y = (
            self.encoder_to_decoder_embed(self.input_norm(enc_loc)).unsqueeze(1)
            + loc_ch
        )
        x = self._build_queries(months, enc_loc.device).unsqueeze(0).expand(bsz, -1, -1)
        for blk in self.blocks:
            x = blk(x, y)
        out = self.to_output_embed(self.norm(x))

        t_len = len(months)
        n_st = t_len * _NUM_SPACE_TIME_GROUPS
        n_sp = _NUM_SPACE_GROUPS
        n_t = t_len * _NUM_TIME_GROUPS
        g_st = out[:, :n_st, :].mean(dim=1)
        g_sp = out[:, n_st : n_st + n_sp, :].mean(dim=1)
        g_t = out[:, n_st + n_sp : n_st + n_sp + n_t, :].mean(dim=1)
        g_stat = out[:, n_st + n_sp + n_t :, :].mean(dim=1)
        return torch.cat((g_st, g_sp, g_t, g_stat), dim=-1)


def _extract_galileo_encoder_state(raw: dict[str, Tensor]) -> dict[str, Tensor]:
    """Map an official Galileo ``encoder.pt`` state dict onto the location backbone."""
    mapped: dict[str, Tensor] = {
        'loc_proj.weight': raw['static_embed.location.weight'],
        'loc_proj.bias': raw['static_embed.location.bias'],
        'st_channel_embed': raw['st_channel_embed'],
        'norm.weight': raw['norm.weight'],
        'norm.bias': raw['norm.bias'],
    }
    for k, v in raw.items():
        if k.startswith('blocks.'):
            mapped[k] = v
    return mapped


def _extract_galileo_decoder_state(raw: dict[str, Tensor]) -> dict[str, Tensor]:
    """Map an official Galileo ``decoder.pt`` state dict onto the modality decoder."""
    prefixes = (
        'blocks.',
        'input_norm.',
        'encoder_to_decoder_embed.',
        'norm.',
        'to_output_embed.',
    )
    exact = {
        'mask_token',
        's_t_channel_embed',
        'sp_channel_embed',
        't_channel_embed',
        'st_channel_embed',
        'pos_embed',
    }
    return {k: v for k, v in raw.items() if k in exact or k.startswith(prefixes)}


class Galileo_Weights(WeightsEnum):  # noqa: N801
    """Pretrained Galileo foundation model weights hosted on HuggingFace Hub."""

    NANO = Weights(
        repo_id=_GALILEO_REPO,
        filename='models/nano/encoder.pt',
        meta={
            'decoder_filename': 'models/nano/decoder.pt',
            'embed_dim': 128,
            'depth': 4,
            'num_heads': 8,
            'mlp_ratio': 4,
            'decoder_depth': 2,
            'decoder_num_heads': 8,
            'decoder_mlp_ratio': 2,
            'max_sequence_length': 24,
            'license': 'Apache-2.0',
        },
    )
    TINY = Weights(
        repo_id=_GALILEO_REPO,
        filename='models/tiny/encoder.pt',
        meta={
            'decoder_filename': 'models/tiny/decoder.pt',
            'embed_dim': 192,
            'depth': 12,
            'num_heads': 3,
            'mlp_ratio': 4,
            'decoder_depth': 4,
            'decoder_num_heads': 3,
            'decoder_mlp_ratio': 4,
            'max_sequence_length': 24,
            'license': 'Apache-2.0',
        },
    )
    BASE = Weights(
        repo_id=_GALILEO_REPO,
        filename='models/base/encoder.pt',
        meta={
            'decoder_filename': 'models/base/decoder.pt',
            'embed_dim': 768,
            'depth': 12,
            'num_heads': 12,
            'mlp_ratio': 4,
            'decoder_depth': 4,
            'decoder_num_heads': 12,
            'decoder_mlp_ratio': 4,
            'max_sequence_length': 24,
            'license': 'Apache-2.0',
        },
    )
    DEFAULT = TINY


class GalileoLocationEncoder(LocationEncoder):
    r"""Galileo location-only encoder and optional zero-shot modality decoder.

    Extracts standalone geographic embeddings from Galileo's pretrained ``location``
    modality (unit-sphere Cartesian ``(x, y, z)`` passed through ``static_embed``
    and the ViT encoder with all other modalities masked out). When
    ``use_decoder=True``, passes the encoded location token into Galileo's
    pretrained cross-attention decoder to read out the 4 native Earth-observation
    modality groups (space-time, space, time, static) averaged over seasonal
    months.

    If you use this model in your research, please cite:

    .. code-block:: bibtex

       @article{tseng2025galileo,
         title={Galileo: Learning Global \& Local Features of Many Remote Sensing Modalities},
         author={Tseng, Gabriel and Fuller, Anthony and Reil, Marlena and Herzog, Henry and Beukema, Patrick and Bastani, Favyen and Green, James R. and Shelhamer, Evan and Kerner, Hannah and Rolnick, David},
         journal={arXiv preprint arXiv:2502.09356},
         year={2025}
       }
    """

    name: str = 'galileo-tiny'

    def __init__(
        self,
        *,
        weights: Galileo_Weights | str | None = None,
        checkpoint: Path | None = None,
        decoder_checkpoint: Path | None = None,
        use_decoder: bool = False,
        months: Sequence[int] = (1, 4, 7, 10),
        embed_dim: int | None = None,
        depth: int | None = None,
        num_heads: int | None = None,
        mlp_ratio: int | None = None,
        decoder_depth: int | None = None,
        decoder_num_heads: int | None = None,
        decoder_mlp_ratio: int | None = None,
        max_sequence_length: int = 24,
        device: str | torch.device = 'cpu',
        batch_size: int = 2048,
    ) -> None:
        """Initialize a new GalileoLocationEncoder instance.

        Args:
            weights: Pretrained :class:`Galileo_Weights` enum member or name.
            checkpoint: Local path to an official Galileo ``encoder.pt`` file.
            decoder_checkpoint: Local path to an official Galileo ``decoder.pt``
                file (used when ``use_decoder=True`` and ``weights=None``).
            use_decoder: If ``True``, run Galileo's pretrained decoder to produce
                the 4-group EO modality readout (``4 * embed_dim`` features).
            months: Zero-indexed months (``0..11``) averaged in decoder queries.
            embed_dim: Optional encoder token width override (default ``192``).
            depth: Optional encoder transformer depth override (default ``12``).
            num_heads: Optional encoder attention head count override.
            mlp_ratio: Optional encoder MLP expansion ratio override.
            decoder_depth: Optional decoder transformer depth override.
            decoder_num_heads: Optional decoder attention head count override.
            decoder_mlp_ratio: Optional decoder MLP expansion ratio override.
            max_sequence_length: Maximum temporal sequence length for decoder
                positional embeddings.
            device: Target device for inference.
            batch_size: Batch size used by :meth:`encode`.

        Raises:
            ValueError: If both *weights* and *checkpoint* are specified, if
                *decoder_checkpoint* is set without ``use_decoder=True``, or if
                *months* is empty or out of ``0..11``.
        """
        super().__init__(device=device, batch_size=batch_size)
        if weights is not None and checkpoint is not None:
            raise ValueError('Specify at most one of weights or checkpoint.')
        if decoder_checkpoint is not None and not use_decoder:
            raise ValueError('decoder_checkpoint requires use_decoder=True.')

        month_tuple = tuple(int(m) for m in months)
        if not month_tuple or any(m < 0 or m > 11 for m in month_tuple):
            raise ValueError(
                'months must be a non-empty sequence of integers in 0..11.'
            )

        res_dim = 192 if embed_dim is None else embed_dim
        res_depth = 12 if depth is None else depth
        res_heads = 3 if num_heads is None else num_heads
        res_mlp = 4 if mlp_ratio is None else mlp_ratio
        res_dec_depth = 4 if decoder_depth is None else decoder_depth
        res_dec_heads = res_heads if decoder_num_heads is None else decoder_num_heads
        res_dec_mlp = 4 if decoder_mlp_ratio is None else decoder_mlp_ratio
        res_max_seq = max_sequence_length

        enc_state: dict[str, Tensor] | None = None
        dec_state: dict[str, Tensor] | None = None

        if weights is not None:
            resolved = Galileo_Weights.verify(weights)
            meta = resolved.meta
            res_dim = int(meta['embed_dim'])
            res_depth = int(meta['depth'])
            res_heads = int(meta['num_heads'])
            res_mlp = int(meta['mlp_ratio'])
            res_dec_depth = int(meta['decoder_depth'])
            res_dec_heads = int(meta['decoder_num_heads'])
            res_dec_mlp = int(meta['decoder_mlp_ratio'])
            res_max_seq = int(meta['max_sequence_length'])
            enc_state = _load_torch_state(resolved.download())
            if use_decoder:
                assert resolved.repo_id is not None
                dec_path = hf_download(
                    resolved.repo_id,
                    str(meta['decoder_filename']),
                    revision=resolved.revision,
                )
                dec_state = _load_torch_state(dec_path)
            size_slug = resolved.name.lower()
            self.name = (
                f'galileo-{size_slug}-dec' if use_decoder else f'galileo-{size_slug}'
            )
        else:
            self.name = 'galileo-tiny-dec' if use_decoder else 'galileo-tiny'
            if checkpoint is not None:
                enc_state = _load_torch_state(checkpoint)
            if decoder_checkpoint is not None:
                dec_state = _load_torch_state(decoder_checkpoint)

        self.use_decoder = use_decoder
        self.months = month_tuple
        self.embed_dim = res_dim * 4 if use_decoder else res_dim

        self.encoder = _GalileoLocationBackbone(
            embed_dim=res_dim, depth=res_depth, num_heads=res_heads, mlp_ratio=res_mlp
        )
        if enc_state is not None:
            self.encoder.load_state_dict(
                _extract_galileo_encoder_state(enc_state), strict=True
            )

        self.decoder: _GalileoModalityDecoder | None = None
        if use_decoder:
            self.decoder = _GalileoModalityDecoder(
                embed_dim=res_dim,
                depth=res_dec_depth,
                num_heads=res_dec_heads,
                mlp_ratio=res_dec_mlp,
                max_sequence_length=res_max_seq,
            )
            if dec_state is not None:
                self.decoder.load_state_dict(
                    _extract_galileo_decoder_state(dec_state), strict=False
                )

        self.to(self.device)
        self.eval()

    def forward(
        self, coords: Tensor, year: Tensor | None = None, month: Tensor | None = None
    ) -> Tensor:
        """Encode ``(lon, lat)`` coordinates in degrees into Galileo embeddings.

        Args:
            coords: Coordinate tensor of shape ``(B, 2)`` in ``(lon, lat)`` degrees.
            year: Unused temporal parameter.
            month: Unused temporal parameter.

        Returns:
            Float32 embedding tensor of shape ``(B, embed_dim)``.
        """
        lon = coords[:, 0].to(dtype=torch.float32)
        lat = coords[:, 1].to(dtype=torch.float32).clamp(-90.0, 90.0)
        xyz = lonlat_to_xyz(lon, lat)
        enc_out = self.encoder(xyz)
        if self.decoder is not None:
            return self.decoder(enc_out, self.months).to(dtype=torch.float32)
        return enc_out.to(dtype=torch.float32)


def galileo(
    weights: Galileo_Weights | str | None = Galileo_Weights.DEFAULT,
    *,
    use_decoder: bool = False,
    device: str | torch.device = 'cpu',
    batch_size: int = 2048,
    **kwargs: Any,
) -> GalileoLocationEncoder:
    """Create a Galileo location-only encoder.

    If you use this model in your research, please cite the following paper:

    * https://arxiv.org/abs/2502.09356

    Args:
        weights: Pretrained weights enum member, member name, or ``None``.
        use_decoder: Whether to run Galileo's pretrained decoder to read out
            the 4 native EO modality groups.
        device: Target device for inference.
        batch_size: Batch size used by :meth:`~LocationEncoder.encode`.
        **kwargs: Additional keyword arguments forwarded to
            :class:`GalileoLocationEncoder`.

    Returns:
        Configured :class:`GalileoLocationEncoder` instance.
    """
    return GalileoLocationEncoder(
        weights=weights,
        use_decoder=use_decoder,
        device=device,
        batch_size=batch_size,
        **kwargs,
    )


__all__ = ('GalileoLocationEncoder', 'Galileo_Weights', 'galileo')
