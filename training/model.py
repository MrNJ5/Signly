"""SignBridgeNet: Multi-Scale ConvNeXt-1D + Temporal Downsampling + Transformer + Attentive Stats Pooling."""

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvNeXtBlock1D(nn.Module):
    def __init__(self, dim: int, dilation: int = 1, kernel_size: int = 5, drop_path: float = 0.0):
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        self.norm = nn.LayerNorm(dim, eps=1e-5)
        self.dwconv = nn.Conv1d(dim, dim, kernel_size, padding=pad, dilation=dilation, groups=dim)
        self.pw1 = nn.Linear(dim, dim * 2)
        self.pw2 = nn.Linear(dim * 2, dim)
        self.drop_path = drop_path

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r = self.norm(x)
        r = self.dwconv(r.transpose(1, 2)).transpose(1, 2)
        r = self.pw2(F.silu(self.pw1(r)))
        if self.training and self.drop_path > 0.0:
            keep = 1.0 - self.drop_path
            mask = torch.rand((x.shape[0], 1, 1), device=x.device) < keep
            r = r * mask / keep
        return x + r


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int = 4, ffn_mult: int = 2, dropout: float = 0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = nn.LayerNorm(dim, eps=1e-5)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-5)
        self.fc1 = nn.Linear(dim, dim * ffn_mult)
        self.fc2 = nn.Linear(dim * ffn_mult, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(b, t, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        attn = F.softmax(attn, dim=-1)
        attn = self.drop(attn)
        out = (attn @ v).transpose(1, 2).contiguous().view(b, t, c)
        x = x + self.drop(self.proj(out))
        h2 = self.norm2(x)
        x = x + self.drop(self.fc2(F.silu(self.fc1(h2))))
        return x


class AttentiveStatsPool(nn.Module):
    def __init__(self, dim: int, bottleneck: int = 64):
        super().__init__()
        self.fc1 = nn.Linear(dim, bottleneck)
        self.fc2 = nn.Linear(bottleneck, 1)
        self.norm = nn.LayerNorm(dim * 2, eps=1e-5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = torch.tanh(self.fc1(x))
        w = F.softmax(self.fc2(w), dim=1)
        mu = torch.sum(w * x, dim=1)
        var = torch.sum(w * (x - mu.unsqueeze(1)).pow(2), dim=1)
        std = torch.sqrt(torch.clamp(var, min=1e-5))
        return self.norm(torch.cat([mu, std], dim=-1))


class SignBridgeNet(nn.Module):
    def __init__(
        self,
        in_dim: int = 392,
        hidden_dim: int = 224,
        window: int = 32,
        num_classes: int = 263,
        num_heads: int = 4,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.window = window
        self.num_classes = num_classes
        self.num_heads = num_heads
        self.pool_stride = 2
        self.pooled_t = window // 2

        self.stem_fc = nn.Linear(in_dim, hidden_dim)
        self.stem_norm = nn.LayerNorm(hidden_dim, eps=1e-5)
        self.stem_drop = nn.Dropout(dropout)

        # Stage 0 at full T=32, then 2x temporal average pool -> T=16, then Stages 1 & 2
        self.conv_pre = ConvNeXtBlock1D(hidden_dim, dilation=1, kernel_size=5, drop_path=0.04)
        self.conv_blocks = nn.ModuleList([
            ConvNeXtBlock1D(hidden_dim, dilation=1, kernel_size=5, drop_path=0.06),
            ConvNeXtBlock1D(hidden_dim, dilation=2, kernel_size=5, drop_path=0.09),
        ])

        self.pos_emb = nn.Parameter(torch.zeros(1, self.pooled_t, hidden_dim))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)

        self.tx_blocks = nn.ModuleList([
            TransformerBlock(hidden_dim, num_heads=num_heads, ffn_mult=2, dropout=dropout),
            TransformerBlock(hidden_dim, num_heads=num_heads, ffn_mult=2, dropout=dropout),
        ])

        self.pool = AttentiveStatsPool(hidden_dim, bottleneck=64)
        self.head_drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim * 2, num_classes)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(20.0)))

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.stem_norm(self.stem_fc(x)))
        h = self.stem_drop(h)
        h = self.conv_pre(h)
        h = F.avg_pool1d(h.transpose(1, 2), kernel_size=2, stride=2).transpose(1, 2)
        for blk in self.conv_blocks:
            h = blk(h)
        h = h + self.pos_emb[:, : h.shape[1], :]
        for blk in self.tx_blocks:
            h = blk(h)
        return self.pool(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.forward_features(x)
        feat = F.normalize(self.head_drop(feat), dim=-1)
        w_norm = F.normalize(self.head.weight, dim=-1)
        scale = torch.clamp(self.logit_scale.exp(), max=40.0)
        return scale * (feat @ w_norm.t()) + self.head.bias


def _quantize_int8_rows(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    arr2d = arr.astype(np.float32)
    max_abs = np.max(np.abs(arr2d), axis=-1)
    scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.round(arr2d / scales[:, None]), -127, 127).astype(np.int8)
    return q, scales


def export_quantized_model(
    model: SignBridgeNet,
    mean: np.ndarray,
    std: np.ndarray,
    labels: list[str],
    display_map: dict[str, str],
    category_map: dict[str, str],
    metrics: dict,
    json_path: Path,
    bin_path: Path,
    prefix_words: dict[str, list[str]] | None = None,
) -> None:
    model.eval()
    sd = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}

    head_w = sd["head.weight"]
    head_w_norm = head_w / np.maximum(1e-12, np.linalg.norm(head_w, axis=-1, keepdims=True))
    scale = min(40.0, float(np.exp(sd["logit_scale"])))
    effective_head_w = (head_w_norm * scale).astype(np.float32)

    bin_chunks: list[bytes] = []
    byte_offset = 0

    def pack_qmatrix(arr: np.ndarray) -> dict:
        nonlocal byte_offset
        shape = list(arr.shape)
        flat2d = arr.reshape(shape[0], -1)
        q, scales = _quantize_int8_rows(flat2d)
        q_bytes = q.tobytes(order="C")
        q_off = byte_offset
        bin_chunks.append(q_bytes)
        byte_offset += len(q_bytes)
        pad = (-byte_offset) & 3
        if pad:
            bin_chunks.append(b"\x00" * pad)
            byte_offset += pad
        return {"shape": shape, "offset": q_off, "length": len(q_bytes), "scales": [round(float(x), 7) for x in scales]}

    def pack_f32(arr: np.ndarray) -> list[float]:
        return [round(float(x), 6) for x in arr.reshape(-1)]

    def pack_ln(prefix: str) -> dict:
        return {"w": pack_f32(sd[f"{prefix}.weight"]), "b": pack_f32(sd[f"{prefix}.bias"])}

    def pack_lin(prefix: str) -> dict:
        return {"w": pack_qmatrix(sd[f"{prefix}.weight"]), "b": pack_f32(sd[f"{prefix}.bias"])}

    def pack_conv(prefix: str, dilation: int, kernel: int) -> dict:
        return {
            "dilation": dilation,
            "kernel": kernel,
            "norm": pack_ln(f"{prefix}.norm"),
            "dw": {
                "w": pack_f32(sd[f"{prefix}.dwconv.weight"].reshape(-1)),
                "b": pack_f32(sd[f"{prefix}.dwconv.bias"]),
            },
            "pw1": pack_lin(f"{prefix}.pw1"),
            "pw2": pack_lin(f"{prefix}.pw2"),
        }

    payload = {
        "version": 4,
        "arch": "SignBridgeNet-v4",
        "window": model.window,
        "poolStride": model.pool_stride,
        "staticDims": model.in_dim // 2,
        "dims": model.in_dim,
        "hiddenDim": model.hidden_dim,
        "numHeads": model.num_heads,
        "binFile": bin_path.name,
        "labels": labels,
        "displayNames": display_map,
        "categories": category_map,
        "backgroundLabel": "__background__",
        "metrics": metrics,
        "prefixWords": prefix_words or {},  # word -> shorter words its start looks like (createSignStabilizer)
        "mean": pack_f32(mean),
        "std": pack_f32(std),
        "stem": {
            "fc": pack_lin("stem_fc"),
            "norm": pack_ln("stem_norm"),
        },
        "convPre": pack_conv("conv_pre", model.conv_pre.dwconv.dilation[0], model.conv_pre.dwconv.kernel_size[0]),
        "convBlocks": [
            pack_conv(f"conv_blocks.{i}", blk.dwconv.dilation[0], blk.dwconv.kernel_size[0])
            for i, blk in enumerate(model.conv_blocks)
        ],
        "posEmb": pack_f32(sd["pos_emb"]),
        "txBlocks": [
            {
                "norm1": pack_ln(f"tx_blocks.{i}.norm1"),
                "qkv": pack_lin(f"tx_blocks.{i}.qkv"),
                "proj": pack_lin(f"tx_blocks.{i}.proj"),
                "norm2": pack_ln(f"tx_blocks.{i}.norm2"),
                "fc1": pack_lin(f"tx_blocks.{i}.fc1"),
                "fc2": pack_lin(f"tx_blocks.{i}.fc2"),
            }
            for i in range(len(model.tx_blocks))
        ],
        "pool": {
            "fc1": pack_lin("pool.fc1"),
            "fc2": pack_lin("pool.fc2"),
            "norm": pack_ln("pool.norm"),
        },
        "head": {
            "w": pack_qmatrix(effective_head_w),
            "b": pack_f32(sd["head.bias"]),
            "l2Normalize": True,
        },
    }

    bin_path.parent.mkdir(parents=True, exist_ok=True)
    bin_path.write_bytes(b"".join(bin_chunks))
    json_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
