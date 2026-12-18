"""
Differentiable cost functions for DNAS architecture search.
Computes expected storage (bits) and Bit-OPs given architecture probabilities.
"""
import math

import torch

K2 = 9                                   # 3x3 kernel size
BP = math.ceil(math.log2(K2 + 1))        # popcount output bit-width (= 4)


def accum_cost(cin):
    """Bit-level adder-tree cost of accumulating cin BP-bit popcount results."""
    return (BP + 1) * cin - (BP + 1 + math.log2(cin))


def layer_bitops(cin, cout, H, W, tau):
    """
    Bit-OPs of one SNN binary conv layer.
    Convolution runs only for the 2^tau unique kernels; every output channel
    still accumulates cin popcounts through an adder tree.
    """
    conv_ops = H * W * K2 * (2 ** tau) * cin
    accum_ops = H * W * cout * accum_cost(cin)
    return conv_ops + accum_ops


def get_layer_meta(dataset='cifar10'):
    """
    Return per-layer (cin, cout, H, W) for all 16 binary conv layers in BiRealNet-18.
    H, W are the spatial dimensions of the *output* feature map of that conv layer.

    BiRealNet-18 layout: 4 stages x 4 blocks = 16 binary conv layers.
    Stage channels: [64, 128, 256, 512]. First block of stage 2-4 has stride=2.
    """
    if dataset == 'imagenet':
        # After conv1(7x7,s2)+maxpool(s2): 56x56
        init_h = 56
    elif dataset == 'tinyimagenet':
        # After conv1(3x3,s1)+maxpool(s2): 32x32
        init_h = 32
    else:  # cifar10
        # After conv1(3x3,s1), no maxpool: 32x32
        init_h = 32

    stage_channels = [64, 128, 256, 512]
    blocks_per_stage = [4, 4, 4, 4]
    meta = []

    h = init_h
    in_ch = 64  # output of conv1
    for stage_idx, (out_ch, num_blocks) in enumerate(zip(stage_channels, blocks_per_stage)):
        for block_idx in range(num_blocks):
            if stage_idx > 0 and block_idx == 0:
                # First block of stage 2-4: stride=2 downsample
                h = h // 2  # output resolution after stride=2
                meta.append((in_ch, out_ch, h, h))
                in_ch = out_ch
            else:
                meta.append((in_ch, out_ch, h, h))
                in_ch = out_ch

    return meta  # list of 16 tuples (cin, cout, H, W)


def compute_expected_cost(arch_probs, layer_meta, tau_candidates):
    """
    Differentiable expected cost over architecture probabilities.

    Args:
        arch_probs: [num_layers, num_candidates] softmax probabilities (requires grad)
        layer_meta: list of (cin, cout, H, W) per layer
        tau_candidates: list of tau values, e.g. [3, 4, 5, 6]

    Returns:
        storage: expected total storage in bits (scalar tensor)
        bitops: expected total Bit-OPs (scalar tensor)
    """
    storage = torch.tensor(0.0, device=arch_probs.device)
    bitops = torch.tensor(0.0, device=arch_probs.device)

    for i, (cin, cout, H, W) in enumerate(layer_meta):
        for j, tau in enumerate(tau_candidates):
            p = arch_probs[i, j]
            # Storage: tau * cin * cout (indices) + 9 * 2^tau (codebook)
            layer_storage = tau * cin * cout + 9 * (2 ** tau)
            storage = storage + p * layer_storage

            # Bit-OPs: SNN replaces cout with 2^tau in convolution
            bitops = bitops + p * layer_bitops(cin, cout, H, W, tau)

    return storage, bitops


def compute_baseline_cost(layer_meta, tau_candidates, tau_ref=5):
    """
    Compute baseline cost with fixed tau_ref for normalization (constant, no grad).

    Returns:
        storage_base: total storage in bits
        bitops_base: total Bit-OPs
    """
    storage = 0.0
    bitops = 0.0
    for cin, cout, H, W in layer_meta:
        storage += tau_ref * cin * cout + 9 * (2 ** tau_ref)
        bitops += layer_bitops(cin, cout, H, W, tau_ref)
    return storage, bitops


def compute_cost_range(layer_meta, tau_candidates):
    """
    Compute min/max raw cost when all layers pick the extreme tau.
    Adapts automatically to any dataset/model/tau_candidates.

    Returns:
        (storage_min, storage_max, bitops_min, bitops_max)
    """
    tau_min = min(tau_candidates)
    tau_max = max(tau_candidates)

    storage_min, storage_max = 0.0, 0.0
    bitops_min, bitops_max = 0.0, 0.0

    for cin, cout, H, W in layer_meta:
        storage_min += tau_min * cin * cout + 9 * (2 ** tau_min)
        storage_max += tau_max * cin * cout + 9 * (2 ** tau_max)

        bitops_min += layer_bitops(cin, cout, H, W, tau_min)
        bitops_max += layer_bitops(cin, cout, H, W, tau_max)

    return storage_min, storage_max, bitops_min, bitops_max
