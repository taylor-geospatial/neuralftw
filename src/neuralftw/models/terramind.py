# Copyright (c) Taylor Geospatial. All rights reserved.
# Licensed under the MIT License.

"""TerraMind v1 pretrained multimodal foundation model coords-only location encoder."""

import os
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as fn

from .._types import Path
from ._base import LocationEncoder, Weights, WeightsEnum

# Exact verified token IDs from ibm-esa-geospatial/TerraMind-1.0-Tokenizer-Coords:
#   lat in [-90.00, +90.00] step 0.25 -> 4204..4924 (721 tokens)
#   lon in [-180.00, +180.00] step 0.25 -> 4925..6365 (1441 tokens)
#   [EOS] -> 3
_LAT_TOKEN_OFFSET = 4204
_LON_TOKEN_OFFSET = 4925
_EOS_TOKEN_ID = 3
_LAT_GRID_STEPS = 720
_LON_GRID_STEPS = 1440


def _load_terramind_state(path: Path) -> dict[str, Tensor]:
    """Load a TerraMind PyTorch checkpoint onto CPU and unwrap optional ``model`` key."""
    raw: Any = torch.load(os.fspath(path), map_location='cpu', weights_only=True)
    if isinstance(raw, dict) and 'model' in raw and isinstance(raw['model'], dict):
        raw = raw['model']
    if not isinstance(raw, dict):
        raise TypeError(
            f'Expected state dict mapping in {path!r}, got {type(raw).__name__}.'
        )
    return {str(k): v for k, v in raw.items() if isinstance(v, Tensor)}


class _TMLayerNorm(nn.Module):
    """Bias-free LayerNorm with zero buffer matching TerraMind checkpoints."""

    bias: Tensor

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        self.register_buffer('bias', torch.zeros(dim))
        self.normalized_shape = (dim,)

    def forward(self, x: Tensor) -> Tensor:
        return fn.layer_norm(
            x, self.normalized_shape, self.weight, self.bias, eps=self.eps
        )


class _TMAttention(nn.Module):
    """Multi-head self-attention matching TerraMind's ViT encoder blocks."""

    def __init__(
        self, dim: int, num_heads: int, *, qkv_bias: bool, proj_bias: bool
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim, bias=proj_bias)

    def forward(self, x: Tensor) -> Tensor:
        bsz, seq_len, dim = x.shape
        qkv = (
            self.qkv(x)
            .reshape(bsz, seq_len, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv.unbind(0)
        y = fn.scaled_dot_product_attention(q, k, v)
        return self.proj(y.transpose(1, 2).reshape(bsz, seq_len, dim))


class _TMMlp(nn.Module):
    """Standard GELU MLP used in TerraMind v1 tiny and small encoders."""

    def __init__(self, dim: int, hidden_dim: int, *, bias: bool) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim, bias=bias)
        self.fc2 = nn.Linear(hidden_dim, dim, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(fn.gelu(self.fc1(x)))


class _TMGatedMlp(nn.Module):
    """SwiGLU gated MLP used in TerraMind v1 base and large encoders."""

    def __init__(self, dim: int, hidden_dim: int, *, bias: bool) -> None:
        super().__init__()
        gated_hidden = int(2 * hidden_dim / 3)
        self.fc1 = nn.Linear(dim, gated_hidden, bias=bias)
        self.fc2 = nn.Linear(gated_hidden, dim, bias=bias)
        self.fc3 = nn.Linear(dim, gated_hidden, bias=bias)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(fn.silu(self.fc1(x)) * self.fc3(x))


class _TMBlock(nn.Module):
    """Pre-norm ViT encoder block matching TerraMind v1."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: int,
        *,
        qkv_bias: bool,
        proj_bias: bool,
        mlp_bias: bool,
        gated_mlp: bool,
    ) -> None:
        super().__init__()
        self.norm1 = _TMLayerNorm(dim)
        self.attn = _TMAttention(dim, num_heads, qkv_bias=qkv_bias, proj_bias=proj_bias)
        self.norm2 = _TMLayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp: nn.Module = (
            _TMGatedMlp(dim, hidden, bias=mlp_bias)
            if gated_mlp
            else _TMMlp(dim, hidden, bias=mlp_bias)
        )

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class _TerraMindCoordsBackbone(nn.Module):
    """Standalone TerraMind v1 ``coords`` sequence embedding and ViT encoder."""

    pos_emb: Tensor

    def __init__(
        self,
        dim: int,
        depth: int,
        num_heads: int,
        mlp_ratio: int,
        *,
        vocab_size: int = 30000,
        max_pos_len: int = 512,
        qkv_bias: bool = False,
        proj_bias: bool = False,
        mlp_bias: bool = False,
        gated_mlp: bool = True,
    ) -> None:
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, dim, padding_idx=0)
        self.mod_emb = nn.Parameter(torch.zeros(1, 1, dim))
        self.register_buffer('pos_emb', torch.zeros(1, max_pos_len, dim))
        self.encoder = nn.ModuleList(
            [
                _TMBlock(
                    dim=dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    proj_bias=proj_bias,
                    mlp_bias=mlp_bias,
                    gated_mlp=gated_mlp,
                )
                for _ in range(depth)
            ]
        )
        self.encoder_norm = _TMLayerNorm(dim)

    def forward(self, token_ids: Tensor) -> Tensor:
        """Encode `(B, 3)` coordinate token IDs into mean-pooled `(B, dim)` vectors."""
        x = self.token_emb(token_ids) + self.pos_emb[:, :3, :] + self.mod_emb
        for blk in self.encoder:
            x = blk(x)
        return self.encoder_norm(x).mean(dim=1)


def _extract_terramind_coords_state(raw: dict[str, Tensor]) -> dict[str, Tensor]:
    """Select ``encoder_embeddings.coords.*``, ``encoder.*``, and ``encoder_norm.*``."""
    mapped: dict[str, Tensor] = {}
    for key, val in raw.items():
        if key.startswith('encoder_embeddings.coords.'):
            mapped[key.removeprefix('encoder_embeddings.coords.')] = val
        elif key.startswith(('encoder.', 'encoder_norm.')):
            mapped[key] = val
    return mapped


class TerraMind_Weights(WeightsEnum):  # noqa: N801
    """Pretrained TerraMind v1.0 weights hosted on HuggingFace Hub."""

    TINY = Weights(
        repo_id='ibm-esa-geospatial/TerraMind-1.0-tiny',
        filename='TerraMind_v1_tiny.pt',
        meta={
            'dim': 192,
            'depth': 12,
            'num_heads': 3,
            'mlp_ratio': 4,
            'qkv_bias': True,
            'proj_bias': True,
            'mlp_bias': True,
            'gated_mlp': False,
            'license': 'Apache-2.0',
        },
    )
    SMALL = Weights(
        repo_id='ibm-esa-geospatial/TerraMind-1.0-small',
        filename='TerraMind_v1_small.pt',
        meta={
            'dim': 384,
            'depth': 12,
            'num_heads': 6,
            'mlp_ratio': 4,
            'qkv_bias': True,
            'proj_bias': True,
            'mlp_bias': True,
            'gated_mlp': False,
            'license': 'Apache-2.0',
        },
    )
    BASE = Weights(
        repo_id='ibm-esa-geospatial/TerraMind-1.0-base',
        filename='TerraMind_v1_base.pt',
        meta={
            'dim': 768,
            'depth': 12,
            'num_heads': 12,
            'mlp_ratio': 4,
            'qkv_bias': False,
            'proj_bias': False,
            'mlp_bias': False,
            'gated_mlp': True,
            'license': 'Apache-2.0',
        },
    )
    DEFAULT = BASE


class TerraMindLocationEncoder(LocationEncoder):
    r"""TerraMind v1 coords-only location encoder.

    Encodes WGS84 ``(lon, lat)`` coordinates via TerraMind's official 0.25-degree
    coordinate token vocabulary (``lat=<lat> lon=<lon> [EOS]`` -> 3 tokens),
    passing them through ``encoder_embeddings['coords']`` and the pretrained
    multimodal ViT encoder blocks followed by mean pooling across the 3 tokens.
    Computing the affine token IDs directly avoids external tokenizer
    dependencies and prevents upstream ``lat=-0.00`` formatting edge cases.

    If you use this model in your research, please cite:

    .. code-block:: bibtex

       @article{jakubik2025terramind,
         title={TerraMind: Large-Scale Generative Multimodality for Earth Observation},
         author={Jakubik, Johannes and Yang, Felix and Blumenstiel, Benedikt and Scheurer, Erik and Sedona, Rocco and Maurogiovanni, Stefano and Bosmans, Jente and Dionelis, Nikolaos and Marsocci, Valerio and Kopp, Niklas and others},
         journal={arXiv preprint arXiv:2504.11171},
         year={2025}
       }
    """

    name: str = 'terramind-base'

    def __init__(
        self,
        *,
        weights: TerraMind_Weights | str | None = None,
        checkpoint: Path | None = None,
        dim: int | None = None,
        depth: int | None = None,
        num_heads: int | None = None,
        mlp_ratio: int | None = None,
        qkv_bias: bool | None = None,
        proj_bias: bool | None = None,
        mlp_bias: bool | None = None,
        gated_mlp: bool | None = None,
        vocab_size: int = 30000,
        max_pos_len: int = 512,
        device: str | torch.device = 'cpu',
        batch_size: int = 4096,
    ) -> None:
        """Initialize a new TerraMindLocationEncoder instance.

        Args:
            weights: Pretrained :class:`TerraMind_Weights` enum member or name.
            checkpoint: Local path to a TerraMind v1 ``.pt`` checkpoint.
            dim: Optional token dimension override (default ``768``).
            depth: Optional ViT encoder depth override (default ``12``).
            num_heads: Optional attention head count override (default ``12``).
            mlp_ratio: Optional MLP expansion ratio override (default ``4``).
            qkv_bias: Optional QKV bias override (default ``False``).
            proj_bias: Optional attention output projection bias override.
            mlp_bias: Optional MLP bias override.
            gated_mlp: Whether to use SwiGLU gated MLP (default ``True``).
            vocab_size: Coordinate embedding vocabulary size (default ``30000``).
            max_pos_len: Length of stored 1D positional embedding buffer.
            device: Target device for inference.
            batch_size: Batch size used by :meth:`encode`.

        Raises:
            ValueError: If both *weights* and *checkpoint* are specified.
        """
        super().__init__(device=device, batch_size=batch_size)
        if weights is not None and checkpoint is not None:
            raise ValueError('Specify at most one of weights or checkpoint.')

        res_dim = 768 if dim is None else dim
        res_depth = 12 if depth is None else depth
        res_heads = 12 if num_heads is None else num_heads
        res_mlp = 4 if mlp_ratio is None else mlp_ratio
        res_qkv_bias = False if qkv_bias is None else qkv_bias
        res_proj_bias = False if proj_bias is None else proj_bias
        res_mlp_bias = False if mlp_bias is None else mlp_bias
        res_gated = True if gated_mlp is None else gated_mlp

        raw_state: dict[str, Tensor] | None = None
        if weights is not None:
            resolved = TerraMind_Weights.verify(weights)
            meta = resolved.meta
            res_dim = int(meta['dim'])
            res_depth = int(meta['depth'])
            res_heads = int(meta['num_heads'])
            res_mlp = int(meta['mlp_ratio'])
            res_qkv_bias = bool(meta['qkv_bias'])
            res_proj_bias = bool(meta['proj_bias'])
            res_mlp_bias = bool(meta['mlp_bias'])
            res_gated = bool(meta['gated_mlp'])
            raw_state = _load_terramind_state(resolved.download())
            self.name = f'terramind-{resolved.name.lower()}'
        elif checkpoint is not None:
            raw_state = _load_terramind_state(checkpoint)

        self.embed_dim = res_dim
        self.backbone = _TerraMindCoordsBackbone(
            dim=res_dim,
            depth=res_depth,
            num_heads=res_heads,
            mlp_ratio=res_mlp,
            vocab_size=vocab_size,
            max_pos_len=max_pos_len,
            qkv_bias=res_qkv_bias,
            proj_bias=res_proj_bias,
            mlp_bias=res_mlp_bias,
            gated_mlp=res_gated,
        )
        if raw_state is not None:
            self.backbone.load_state_dict(
                _extract_terramind_coords_state(raw_state), strict=True
            )

        self.to(self.device)
        self.eval()

    def forward(
        self, coords: Tensor, year: Tensor | None = None, month: Tensor | None = None
    ) -> Tensor:
        """Encode ``(lon, lat)`` coordinates in degrees into TerraMind embeddings.

        Args:
            coords: Coordinate tensor of shape ``(B, 2)`` in ``(lon, lat)`` degrees.
            year: Unused temporal parameter.
            month: Unused temporal parameter.

        Returns:
            Float32 embedding tensor of shape ``(B, embed_dim)``.
        """
        lon = coords[:, 0].to(dtype=torch.float32).clamp(-180.0, 180.0)
        lat = coords[:, 1].to(dtype=torch.float32).clamp(-90.0, 90.0)
        lat_idx = (
            torch.round((lat + 90.0) * 4.0)
            .to(dtype=torch.long)
            .clamp(0, _LAT_GRID_STEPS)
            + _LAT_TOKEN_OFFSET
        )
        lon_idx = (
            torch.round((lon + 180.0) * 4.0)
            .to(dtype=torch.long)
            .clamp(0, _LON_GRID_STEPS)
            + _LON_TOKEN_OFFSET
        )
        eos_idx = torch.full_like(lat_idx, _EOS_TOKEN_ID)
        token_ids = torch.stack((lat_idx, lon_idx, eos_idx), dim=1)
        return self.backbone(token_ids).to(dtype=torch.float32)


def terramind(
    weights: TerraMind_Weights | str | None = TerraMind_Weights.DEFAULT,
    *,
    device: str | torch.device = 'cpu',
    batch_size: int = 4096,
    **kwargs: Any,
) -> TerraMindLocationEncoder:
    """Create a TerraMind v1 coords-only location encoder.

    If you use this model in your research, please cite the following paper:

    * https://arxiv.org/abs/2504.11171

    Args:
        weights: Pretrained weights enum member, member name, or ``None``.
        device: Target device for inference.
        batch_size: Batch size used by :meth:`~LocationEncoder.encode`.
        **kwargs: Additional keyword arguments forwarded to
            :class:`TerraMindLocationEncoder`.

    Returns:
        Configured :class:`TerraMindLocationEncoder` instance.
    """
    return TerraMindLocationEncoder(
        weights=weights, device=device, batch_size=batch_size, **kwargs
    )


__all__ = ('TerraMindLocationEncoder', 'TerraMind_Weights', 'terramind')
