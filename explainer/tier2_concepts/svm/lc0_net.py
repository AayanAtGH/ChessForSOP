"""
lc0_net.py — zero-dependency Lc0 `.pb.gz` loader & native PyTorch SE-ResNet.

Parses Leela Chess Zero protobuf weights (`net.proto` format) directly via
Python's `gzip` + `struct` + `numpy`, folds BatchNorm parameters identically
to `lczero::BaseWeights::ConvBlock`, and constructs a PyTorch `Lc0SEResNet`
that exposes intermediate spatial and head activations (`tower`, `mid_tower`,
`policy_map`, `value_fc1`) alongside the WDL head.
"""

from __future__ import annotations

import gzip
import math
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_BN_EPS = 1e-5


# ======================================================================
# Minimal protobuf wire parser (proto2 subset matching Lc0 net.proto)
# ======================================================================
def _read_varint(buf: bytes, idx: int) -> tuple[int, int]:
    val = 0
    shift = 0
    while True:
        b = buf[idx]
        idx += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, idx
        shift += 7


def _parse_message(buf: bytes) -> dict[int, list[tuple[int, object]]]:
    fields: dict[int, list[tuple[int, object]]] = {}
    idx = 0
    n = len(buf)
    while idx < n:
        tag, idx = _read_varint(buf, idx)
        field_num, wire_type = tag >> 3, tag & 7
        if wire_type == 0:
            val, idx = _read_varint(buf, idx)
        elif wire_type == 1:
            val = buf[idx:idx + 8]
            idx += 8
        elif wire_type == 2:
            length, idx = _read_varint(buf, idx)
            val = buf[idx:idx + length]
            idx += length
        elif wire_type == 5:
            val = buf[idx:idx + 4]
            idx += 4
        else:
            raise ValueError(f"Unsupported protobuf wire type {wire_type}")
        fields.setdefault(field_num, []).append((wire_type, val))
    return fields


def _decode_layer(layer_bytes: bytes, default_encoding: int = 1) -> np.ndarray:
    """Decode `Weights.Layer` (LINEAR16 / FLOAT16 / BFLOAT16) into 1-D float32."""
    lf = _parse_message(layer_bytes)
    encoding = int(lf[4][0][1]) if 4 in lf else default_encoding
    raw = lf[3][0][1] if 3 in lf else b""
    if not raw:
        return np.zeros((0,), dtype=np.float32)

    if encoding == 1:  # LINEAR16
        min_val = struct.unpack("<f", lf[1][0][1])[0]
        max_val = struct.unpack("<f", lf[2][0][1])[0]
        arr = np.frombuffer(raw, dtype=np.uint16).astype(np.float32)
        if max_val == min_val:
            return np.full(arr.shape, min_val, dtype=np.float32)
        return min_val + (arr / 65535.0) * (max_val - min_val)
    if encoding == 2:  # FLOAT16
        return np.frombuffer(raw, dtype=np.float16).astype(np.float32)
    if encoding == 3:  # BFLOAT16
        u32 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
        return u32.view(np.float32)
    raise ValueError(f"Unsupported Lc0 Layer encoding {encoding}")


def _decode_conv_block(block_bytes: bytes, encoding: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Parse `Weights.ConvBlock` and fold BatchNorm parameters exactly as Lc0 does:
        scale = bn_gammas / sqrt(bn_stddivs + 1e-5)
        w_folded = w * scale[:, None, None, None]
        b_folded = bn_betas + scale * (biases - bn_means)
    """
    bf = _parse_message(block_bytes)
    w_raw = _decode_layer(bf[1][0][1], encoding) if 1 in bf else np.zeros(0, np.float32)
    biases = _decode_layer(bf[2][0][1], encoding) if 2 in bf else None
    bn_means = _decode_layer(bf[3][0][1], encoding) if 3 in bf else None
    bn_stddivs = _decode_layer(bf[4][0][1], encoding) if 4 in bf else None
    bn_gammas = _decode_layer(bf[5][0][1], encoding) if 5 in bf else None
    bn_betas = _decode_layer(bf[6][0][1], encoding) if 6 in bf else None

    if bn_means is None or len(bn_means) == 0:
        out_c = len(biases) if biases is not None else 0
        if biases is None:
            biases = np.zeros((out_c,), dtype=np.float32)
        return w_raw, biases

    out_c = len(bn_means)
    if biases is None or len(biases) == 0:
        biases = np.zeros((out_c,), dtype=np.float32)
    if bn_gammas is None or len(bn_gammas) == 0:
        bn_gammas = np.ones((out_c,), dtype=np.float32)
    if bn_betas is None or len(bn_betas) == 0:
        bn_betas = np.zeros((out_c,), dtype=np.float32)

    scale = bn_gammas / np.sqrt(np.maximum(bn_stddivs, 0.0) + _BN_EPS)
    in_flat = len(w_raw) // out_c
    w = (w_raw.reshape(out_c, in_flat) * scale[:, None]).astype(np.float32)
    b = (bn_betas - scale * (bn_means - biases)).astype(np.float32)
    return w.reshape(-1), b


# ======================================================================
# PyTorch SE-ResNet mirroring Lc0
# ======================================================================
@dataclass(frozen=True)
class Lc0Architecture:
    channels: int
    num_blocks: int
    se_channels: int
    policy_conv_head: bool      # True => policy1 (C->C 3x3) + policy (C->80 3x3)
    policy_channels: int        # 80 for conv policy, else pol_channels (32)
    value_channels: int         # 32
    value_wdl: bool             # True => 3 outputs, False => 1 output
    activation: str             # "relu" | "mish"


def _make_conv2d(in_c: int, out_c: int, k: int, w_flat: np.ndarray, b_flat: np.ndarray) -> nn.Conv2d:
    conv = nn.Conv2d(in_c, out_c, kernel_size=k, padding=(k - 1) // 2, bias=True)
    with torch.no_grad():
        conv.weight.copy_(torch.from_numpy(w_flat.reshape(out_c, in_c, k, k)))
        conv.bias.copy_(torch.from_numpy(b_flat))
    return conv


def _make_linear(in_f: int, out_f: int, w_flat: np.ndarray, b_flat: np.ndarray) -> nn.Linear:
    lin = nn.Linear(in_f, out_f, bias=True)
    with torch.no_grad():
        lin.weight.copy_(torch.from_numpy(w_flat.reshape(out_f, in_f)))
        lin.bias.copy_(torch.from_numpy(b_flat))
    return lin


def _act(x: torch.Tensor, name: str) -> torch.Tensor:
    if name == "mish":
        return F.mish(x)
    return F.relu(x)


class Lc0SEUnit(nn.Module):
    def __init__(self, channels: int, se_channels: int, act_name: str,
                 w1: np.ndarray, b1: np.ndarray, w2: np.ndarray, b2: np.ndarray):
        super().__init__()
        self.channels = channels
        self.act_name = act_name
        self.fc1 = _make_linear(channels, se_channels, w1, b1)
        self.fc2 = _make_linear(se_channels, 2 * channels, w2, b2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = x.mean(dim=(2, 3))
        h = _act(self.fc1(pooled), self.act_name)
        gamma_beta = self.fc2(h).view(-1, 2 * self.channels, 1, 1)
        gamma, beta = gamma_beta[:, :self.channels], gamma_beta[:, self.channels:]
        return x * torch.sigmoid(gamma) + beta


class Lc0ResidualBlock(nn.Module):
    def __init__(self, channels: int, act_name: str,
                 conv1: nn.Conv2d, conv2: nn.Conv2d, se: Lc0SEUnit | None):
        super().__init__()
        self.act_name = act_name
        self.conv1 = conv1
        self.conv2 = conv2
        self.se = se

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = _act(self.conv1(x), self.act_name)
        h = self.conv2(h)
        if self.se is not None:
            h = self.se(h)
        return _act(h + x, self.act_name)


class Lc0SEResNet(nn.Module):
    """Inference-only PyTorch Lc0 SE-ResNet exposing intermediate spatial layers."""

    def __init__(self, arch: Lc0Architecture, input_conv: nn.Conv2d,
                 blocks: nn.ModuleList, policy_conv1: nn.Conv2d | None,
                 policy_conv: nn.Conv2d, val_conv: nn.Conv2d,
                 val_fc1: nn.Linear, val_fc2: nn.Linear):
        super().__init__()
        self.arch = arch
        self.input_conv = input_conv
        self.blocks = blocks
        self.policy_conv1 = policy_conv1
        self.policy_conv = policy_conv
        self.val_conv = val_conv
        self.val_fc1 = val_fc1
        self.val_fc2 = val_fc2

    @torch.no_grad()
    def forward_features(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Run Lc0 forward pass and return intermediate representations:
          * mid_tower  : (B, C, 8, 8) output of middle residual block
          * tower      : (B, C, 8, 8) output of final residual block
          * policy_map : (B, C_pol, 8, 8) policy spatial map (post-policy1 or classical conv)
          * policy_raw : (B, 80|C_pol, 8, 8) final spatial policy conv output
          * value_fc1  : (B, 128) post-activation value hidden layer
          * wdl        : (B, 3) or (B, 1) value output (probabilities for WDL)
        """
        act = self.arch.activation
        h = _act(self.input_conv(x), act)
        mid_idx = max(0, len(self.blocks) // 2 - 1)
        mid_tower = h
        for i, block in enumerate(self.blocks):
            h = block(h)
            if i == mid_idx:
                mid_tower = h
        tower = h

        if self.arch.policy_conv_head and self.policy_conv1 is not None:
            policy_map = _act(self.policy_conv1(tower), act)
            policy_raw = self.policy_conv(policy_map)
        else:
            policy_map = _act(self.policy_conv(tower), act)
            policy_raw = policy_map

        v = _act(self.val_conv(tower), act).flatten(start_dim=1)
        val_fc1 = _act(self.val_fc1(v), act)
        val_out = self.val_fc2(val_fc1)
        wdl = F.softmax(val_out, dim=-1) if self.arch.value_wdl else torch.tanh(val_out)

        return {
            "mid_tower": mid_tower,
            "tower": tower,
            "policy_map": policy_map,
            "policy_raw": policy_raw,
            "value_fc1": val_fc1,
            "wdl": wdl,
        }


def load_lc0_weights(pb_gz_path: Path | str) -> Lc0SEResNet:
    """Load a `.pb.gz` Lc0 SE-ResNet weight file into a `Lc0SEResNet`."""
    pb_gz_path = Path(pb_gz_path)
    if not pb_gz_path.is_file():
        raise FileNotFoundError(
            f"Lc0 weight file not found at {pb_gz_path}. "
            "Download a pretrained Lc0 .pb.gz file or pass --lc0-weights."
        )

    with gzip.open(pb_gz_path, "rb") as fh:
        raw = fh.read()
    net = _parse_message(raw)
    if 10 not in net:
        raise ValueError(f"{pb_gz_path} does not contain embedded Lc0 weights (maybe ONNX-only?).")

    encoding = 1
    activation = "relu"
    value_wdl = True
    if 4 in net:
        fmt = _parse_message(net[4][0][1])
        if 1 in fmt:
            encoding = int(fmt[1][0][1])
        if 2 in fmt:
            nf = _parse_message(fmt[2][0][1])
            struct_id = int(nf[3][0][1]) if 3 in nf else 0
            if struct_id >= 6:
                raise ValueError(
                    f"Lc0 file {pb_gz_path} is an attention/transformer network (structure={struct_id}); "
                    "this loader requires an SE-ResNet (.pb.gz)."
                )
            if 5 in nf:
                value_wdl = int(nf[5][0][1]) == 2
            elif 2 in nf:
                value_wdl = int(nf[2][0][1]) == 2
            if 7 in nf and int(nf[7][0][1]) == 1:
                activation = "mish"

    w = _parse_message(net[10][0][1])

    # Input convolution (112 -> C, 3x3)
    in_w, in_b = _decode_conv_block(w[1][0][1], encoding)
    channels = len(in_b)
    k_in = int(round(math.sqrt(len(in_w) / (112 * channels))))
    input_conv = _make_conv2d(112, channels, k_in, in_w, in_b)

    # Residual tower
    blocks = nn.ModuleList()
    se_channels = 0
    for _, res_bytes in w.get(2, []):
        rf = _parse_message(res_bytes)
        w1, b1 = _decode_conv_block(rf[1][0][1], encoding)
        w2, b2 = _decode_conv_block(rf[2][0][1], encoding)
        c1 = _make_conv2d(channels, channels, int(round(math.sqrt(len(w1) / (channels * channels)))), w1, b1)
        c2 = _make_conv2d(channels, channels, int(round(math.sqrt(len(w2) / (channels * channels)))), w2, b2)
        se_unit = None
        if 3 in rf:
            sf = _parse_message(rf[3][0][1])
            sw1 = _decode_layer(sf[1][0][1], encoding)
            sb1 = _decode_layer(sf[2][0][1], encoding)
            sw2 = _decode_layer(sf[3][0][1], encoding)
            sb2 = _decode_layer(sf[4][0][1], encoding)
            se_channels = len(sb1)
            se_unit = Lc0SEUnit(channels, se_channels, activation, sw1, sb1, sw2, sb2)
        blocks.append(Lc0ResidualBlock(channels, activation, c1, c2, se_unit))

    # Policy head (either policy1 3x3 + policy 3x3->80 OR classical 1x1 conv)
    policy_conv1 = None
    policy_conv_head = 11 in w
    if policy_conv_head:
        p1_w, p1_b = _decode_conv_block(w[11][0][1], encoding)
        k_p1 = int(round(math.sqrt(len(p1_w) / (channels * channels))))
        policy_conv1 = _make_conv2d(channels, channels, k_p1, p1_w, p1_b)
        p_w, p_b = _decode_conv_block(w[3][0][1], encoding)
        pol_out_c = len(p_b)
        k_p = int(round(math.sqrt(len(p_w) / (channels * pol_out_c))))
        policy_conv = _make_conv2d(channels, pol_out_c, k_p, p_w, p_b)
    else:
        p_w, p_b = _decode_conv_block(w[3][0][1], encoding)
        pol_out_c = len(p_b)
        k_p = int(round(math.sqrt(len(p_w) / (channels * pol_out_c))))
        policy_conv = _make_conv2d(channels, pol_out_c, k_p, p_w, p_b)

    # Value head
    v_w, v_b = _decode_conv_block(w[6][0][1], encoding)
    val_channels = len(v_b)
    k_v = int(round(math.sqrt(len(v_w) / (channels * val_channels))))
    val_conv = _make_conv2d(channels, val_channels, k_v, v_w, v_b)

    ip1_w = _decode_layer(w[7][0][1], encoding)
    ip1_b = _decode_layer(w[8][0][1], encoding)
    ip2_w = _decode_layer(w[9][0][1], encoding)
    ip2_b = _decode_layer(w[10][0][1], encoding)
    val_fc1 = _make_linear(val_channels * 64, len(ip1_b), ip1_w, ip1_b)
    val_fc2 = _make_linear(len(ip1_b), len(ip2_b), ip2_w, ip2_b)

    arch = Lc0Architecture(
        channels=channels,
        num_blocks=len(blocks),
        se_channels=se_channels,
        policy_conv_head=policy_conv_head,
        policy_channels=pol_out_c,
        value_channels=val_channels,
        value_wdl=value_wdl,
        activation=activation,
    )
    model = Lc0SEResNet(
        arch=arch,
        input_conv=input_conv,
        blocks=blocks,
        policy_conv1=policy_conv1,
        policy_conv=policy_conv,
        val_conv=val_conv,
        val_fc1=val_fc1,
        val_fc2=val_fc2,
    )
    model.eval()
    return model
