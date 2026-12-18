"""
Phase 2: Budget-Aware τ Selection via Multiple-Choice Knapsack DP.

Loads arch_probs (sensitivity map) from Phase 1 search checkpoint,
then finds the optimal per-layer τ allocation under storage and/or BitOPs budget.

Usage:
    python select_tau.py --search-checkpoint models/search_cifar10L001.pth.tar \
      --dataset imagenet --storage-budget 4.88
    python select_tau.py --search-checkpoint models/search_cifar10L001.pth.tar \
      --dataset imagenet --bitops-budget 0.297


    python select_tau.py --search-checkpoint models/search_softmax_L01A1.pth.tar \
      --dataset cifar10 --storage-budget 2.44
    python select_tau.py --search-checkpoint models/search_softmax_L01A1.pth.tar \
      --dataset cifar10 --bitops-budget 0.315
    python select_tau.py --search-checkpoint models/search_tinyimagenetL01A05.pth.tar \
      --dataset tinyimagenet --bitops-budget 0.365
    python select_tau.py --search-checkpoint models/search_tinyimagenetL01A1.pth.tar \
      --dataset tinyimagenet --storage-budget 2.00
"""
import argparse
import math
import numpy as np
import torch
import torch.nn.functional as F

from cost import get_layer_meta, layer_bitops


def parse_args():
    parser = argparse.ArgumentParser("Budget-Aware τ Selection")
    parser.add_argument('--search-checkpoint', type=str, required=True,
                        help='path to Phase 1 search checkpoint')
    parser.add_argument('--tau-candidates', type=int, nargs='+', default=[1, 2, 3, 4, 5, 6, 7, 8],
                        help='tau candidate values')
    parser.add_argument('--dataset', type=str, default='cifar10',
                        choices=['imagenet', 'cifar10', 'tinyimagenet'])
    parser.add_argument('--storage-budget', type=float, default=None,
                        help='storage budget in Mbit (converted to bits internally)')
    parser.add_argument('--bitops-budget', type=float, default=None,
                        help='BitOPs budget in ×10^9 ops (converted to ops internally)')
    return parser.parse_args()


def load_arch_probs(checkpoint_path, tau_candidates):
    """Load arch_probs from search checkpoint by applying softmax to raw_alphas."""
    ckpt = torch.load(checkpoint_path, map_location='cpu')

    if 'raw_alphas' not in ckpt:
        raise ValueError("Checkpoint has no 'raw_alphas'")

    raw_alphas = ckpt['raw_alphas']  # [16, num_candidates]
    arch_probs = F.softmax(raw_alphas, dim=1).numpy()
    print(f"Loaded raw_alphas from checkpoint, applied softmax.")

    saved_candidates = ckpt.get('tau_candidates', None)
    if saved_candidates is not None:
        print(f"Checkpoint tau_candidates: {saved_candidates}")

    n_layers, n_cands = arch_probs.shape
    print(f"arch_probs shape: [{n_layers}, {n_cands}]")
    print(f"Using tau_candidates: {tau_candidates}")

    if n_cands != len(tau_candidates):
        print(f"WARNING: arch_probs has {n_cands} candidates but "
              f"--tau-candidates has {len(tau_candidates)}. "
              f"Using checkpoint's candidate count.")

    return arch_probs, ckpt


def build_value_table(arch_probs, tau_candidates):
    """
    Build value table [n_layers, n_taus].
    value[i][j] = -Σ_k arch_probs[i][k] × |tau_candidates[k] - tau_candidates[j]|

    Higher value = closer to DNAS preference = better assignment.
    """
    n_layers, n_cands = arch_probs.shape
    value = np.zeros((n_layers, n_cands))

    for i in range(n_layers):
        for j in range(n_cands):
            t_j = tau_candidates[j]
            mismatch = 0.0
            for k in range(n_cands):
                mismatch += arch_probs[i][k] * abs(tau_candidates[k] - t_j)
            value[i][j] = -mismatch

    return value


def build_cost_tables(layer_meta, tau_candidates):
    """
    Build cost tables [n_layers, n_taus] for storage (bits) and BitOPs (ops).
    Uses same formulas as cost.py.
    """
    n_layers = len(layer_meta)
    n_cands = len(tau_candidates)
    storage_cost = np.zeros((n_layers, n_cands))
    bitops_cost = np.zeros((n_layers, n_cands))

    for i, (cin, cout, H, W) in enumerate(layer_meta):
        for j, tau in enumerate(tau_candidates):
            # Storage: indices + codebook
            storage_cost[i][j] = tau * cin * cout + 9 * (2 ** tau)

            # BitOPs: SNN convolution + channel accumulation
            bitops_cost[i][j] = layer_bitops(cin, cout, H, W, tau)

    return storage_cost, bitops_cost


def solve_1d(value, cost, budget):
    """
    Single-constraint Multiple-Choice Knapsack DP.

    Args:
        value: [n_layers, n_taus] value table
        cost: [n_layers, n_taus] cost table (raw units)
        budget: total budget (raw units)

    Returns:
        tau_indices: list of selected candidate index per layer
    """
    n_layers, n_taus = value.shape

    # Discretize: 0.1 Mbit (100,000 bits) or 0.01 G (10,000,000 ops)
    bin_size = max(1, int(budget // 2000))
    cost_int = np.ceil(cost / bin_size).astype(np.int64)
    budget_int = int(budget // bin_size)
    print(f"  DP: bin_size={bin_size:,}, budget_int={budget_int} bins")

    # Check feasibility: minimum cost (each layer picks cheapest)
    min_total = sum(cost_int[i].min() for i in range(n_layers))
    if min_total > budget_int:
        min_total_raw = sum(cost[i].min() for i in range(n_layers))
        raise ValueError(
            f"Infeasible: minimum possible cost = {min_total_raw:.0f}, "
            f"but budget = {budget:.0f}")

    # DP
    NEG_INF = -1e18
    dp = np.full((n_layers + 1, budget_int + 1), NEG_INF)
    dp[0][0] = 0.0
    choice = np.full((n_layers, budget_int + 1), -1, dtype=np.int32)

    for i in range(n_layers):
        for b in range(budget_int + 1):
            if dp[i][b] == NEG_INF:
                continue
            for j in range(n_taus):
                new_b = b + cost_int[i][j]
                if new_b <= budget_int:
                    new_val = dp[i][b] + value[i][j]
                    if new_val > dp[i + 1][new_b]:
                        dp[i + 1][new_b] = new_val
                        choice[i][new_b] = j

    # Find best budget usage
    best_b = np.argmax(dp[n_layers])
    if dp[n_layers][best_b] == NEG_INF:
        raise ValueError("DP failed: no feasible solution found")

    # Backtrack
    tau_indices = []
    b = best_b
    for i in range(n_layers - 1, -1, -1):
        j = choice[i][b]
        tau_indices.append(j)
        b -= cost_int[i][j]
    tau_indices.reverse()

    return tau_indices


def solve_2d(value, storage_cost, bitops_cost, storage_budget, bitops_budget):
    """
    Dual-constraint Multiple-Choice Knapsack DP.

    Args:
        value: [n_layers, n_taus]
        storage_cost: [n_layers, n_taus] in bits
        bitops_cost: [n_layers, n_taus] in ops
        storage_budget: total storage budget in bits
        bitops_budget: total BitOPs budget in ops

    Returns:
        tau_indices: list of selected candidate index per layer
    """
    n_layers, n_taus = value.shape

    # Discretize with coarser bins for 2D
    s_bin = max(1, int(storage_budget // 500))
    b_bin = max(1, int(bitops_budget // 500))
    s_cost_int = np.ceil(storage_cost / s_bin).astype(np.int64)
    b_cost_int = np.ceil(bitops_cost / b_bin).astype(np.int64)
    s_budget_int = int(storage_budget // s_bin)
    b_budget_int = int(bitops_budget // b_bin)

    # Check feasibility
    min_s = sum(s_cost_int[i].min() for i in range(n_layers))
    min_b = sum(b_cost_int[i].min() for i in range(n_layers))
    if min_s > s_budget_int or min_b > b_budget_int:
        min_s_raw = sum(storage_cost[i].min() for i in range(n_layers))
        min_b_raw = sum(bitops_cost[i].min() for i in range(n_layers))
        raise ValueError(
            f"Infeasible: min storage={min_s_raw:.0f} (budget={storage_budget:.0f}), "
            f"min bitops={min_b_raw:.0f} (budget={bitops_budget:.0f})")

    # Rolling DP (only keep prev and curr layers)
    NEG_INF = -1e18
    dp_prev = np.full((s_budget_int + 1, b_budget_int + 1), NEG_INF)
    dp_prev[0][0] = 0.0

    # Choice tracking: need full [n_layers, s, b] for backtracking
    choice = np.full((n_layers, s_budget_int + 1, b_budget_int + 1), -1, dtype=np.int8)

    for i in range(n_layers):
        dp_curr = np.full((s_budget_int + 1, b_budget_int + 1), NEG_INF)
        for s in range(s_budget_int + 1):
            for b in range(b_budget_int + 1):
                if dp_prev[s][b] == NEG_INF:
                    continue
                for j in range(n_taus):
                    ns = s + s_cost_int[i][j]
                    nb = b + b_cost_int[i][j]
                    if ns <= s_budget_int and nb <= b_budget_int:
                        new_val = dp_prev[s][b] + value[i][j]
                        if new_val > dp_curr[ns][nb]:
                            dp_curr[ns][nb] = new_val
                            choice[i][ns][nb] = j
        dp_prev = dp_curr

    # Find best (s, b) in final layer
    best_val = NEG_INF
    best_s, best_b = 0, 0
    for s in range(s_budget_int + 1):
        for b in range(b_budget_int + 1):
            if dp_prev[s][b] > best_val:
                best_val = dp_prev[s][b]
                best_s, best_b = s, b

    if best_val == NEG_INF:
        raise ValueError("DP failed: no feasible solution found")

    # Backtrack
    tau_indices = []
    s, b = best_s, best_b
    for i in range(n_layers - 1, -1, -1):
        j = choice[i][s][b]
        tau_indices.append(j)
        s -= s_cost_int[i][j]
        b -= b_cost_int[i][j]
    tau_indices.reverse()

    return tau_indices


def print_results(tau_indices, tau_candidates, layer_meta, storage_cost, bitops_cost,
                  value, storage_budget_bits, bitops_budget_ops):
    """Print detailed results table and retrain command."""
    n_layers = len(tau_indices)
    tau_list = [tau_candidates[j] for j in tau_indices]

    total_storage = sum(storage_cost[i][tau_indices[i]] for i in range(n_layers))
    total_bitops = sum(bitops_cost[i][tau_indices[i]] for i in range(n_layers))
    total_value = sum(value[i][tau_indices[i]] for i in range(n_layers))

    print(f"\n{'='*70}")
    print(f"  Budget-Aware τ Selection Result")
    print(f"{'='*70}")

    if storage_budget_bits is not None:
        print(f"  Storage budget: {storage_budget_bits / 1_000_000:.2f} Mbit")
    if bitops_budget_ops is not None:
        print(f"  BitOPs budget:  {bitops_budget_ops / 1e9:.3f} ×10^9")
    print()

    # Per-layer table
    header = f"{'Layer':>5} | {'cin':>4} | {'cout':>4} | {'H':>3} | {'W':>3} | {'τ':>2} | {'Storage(Mbit)':>14} | {'BitOPs(×10^9)':>13} | {'Value':>7}"
    print(header)
    print('-' * len(header))
    for i in range(n_layers):
        cin, cout, H, W = layer_meta[i]
        j = tau_indices[i]
        print(f"{i:>5} | {cin:>4} | {cout:>4} | {H:>3} | {W:>3} | {tau_list[i]:>2} | "
              f"{storage_cost[i][j] / 1_000_000:>14.4f} | {bitops_cost[i][j] / 1e9:>13.4f} | {value[i][j]:>7.3f}")

    print('-' * len(header))
    print(f"{'Total':>5} | {'':>4} | {'':>4} | {'':>3} | {'':>3} | {'':>2} | "
          f"{total_storage / 1_000_000:>14.4f} | {total_bitops / 1e9:>13.4f} | {total_value:>7.3f}")
    print()

    # Summary
    print(f"  Total storage: {total_storage / 1_000_000:.3f} Mbit", end="")
    if storage_budget_bits is not None:
        print(f" / {storage_budget_bits / 1_000_000:.2f} Mbit "
              f"({total_storage / storage_budget_bits * 100:.1f}%)")
    else:
        print()

    print(f"  Total BitOPs:  {total_bitops / 1e9:.4f} ×10^9", end="")
    if bitops_budget_ops is not None:
        print(f" / {bitops_budget_ops / 1e9:.3f} ×10^9 "
              f"({total_bitops / bitops_budget_ops * 100:.1f}%)")
    else:
        print()

    print(f"  Total value:   {total_value:.3f}")
    print()

    tau_str = ' '.join(str(t) for t in tau_list)
    print(f"  τ_list = {tau_list}")
    print()
    print(f"  Retrain command:")
    print(f"    python train_retrain.py --tau-list {tau_str} \\")
    print(f"        --dataset=<DATASET> --data=<DATA_PATH> \\")
    print(f"        --batch_size=256 --learning_rate=1e-3 --epochs=200")
    print(f"{'='*70}")


def main():
    args = parse_args()

    if args.storage_budget is None and args.bitops_budget is None:
        raise ValueError("At least one of --storage-budget or --bitops-budget is required.")

    # Convert budgets to raw units
    storage_budget_bits = None
    bitops_budget_ops = None
    if args.storage_budget is not None:
        storage_budget_bits = args.storage_budget * 1_000_000  # Mbit → bits
    if args.bitops_budget is not None:
        bitops_budget_ops = args.bitops_budget * 1e9  # ×10^9 ops → ops

    # Load inputs
    arch_probs, ckpt = load_arch_probs(args.search_checkpoint, args.tau_candidates)
    layer_meta = get_layer_meta(args.dataset)

    # Use checkpoint's tau_candidates if arch_probs dimension matches
    n_cands = arch_probs.shape[1]
    saved_candidates = ckpt.get('tau_candidates', None)
    if saved_candidates is not None and len(saved_candidates) == n_cands:
        tau_candidates = saved_candidates
    else:
        tau_candidates = args.tau_candidates[:n_cands]

    print(f"\nDataset: {args.dataset}")
    print(f"τ candidates: {tau_candidates}")
    print(f"Number of layers: {len(layer_meta)}")

    # Build tables
    value = build_value_table(arch_probs, tau_candidates)
    storage_cost, bitops_cost = build_cost_tables(layer_meta, tau_candidates)

    # Solve DP
    if storage_budget_bits is not None and bitops_budget_ops is not None:
        # Dual constraint
        print(f"\nSolving 2D DP (storage + BitOPs)...")
        tau_indices = solve_2d(value, storage_cost, bitops_cost,
                               storage_budget_bits, bitops_budget_ops)
    elif storage_budget_bits is not None:
        print(f"\nSolving 1D DP (storage only)...")
        tau_indices = solve_1d(value, storage_cost, storage_budget_bits)
    else:
        print(f"\nSolving 1D DP (BitOPs only)...")
        tau_indices = solve_1d(value, bitops_cost, bitops_budget_ops)

    # Print results
    print_results(tau_indices, tau_candidates, layer_meta, storage_cost, bitops_cost,
                  value, storage_budget_bits, bitops_budget_ops)


if __name__ == '__main__':
    main()
