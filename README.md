# BALLAST Simulator

A discrete-event simulator comparing timeout strategies for Raft leader election:
- **Random**: Traditional randomized timeouts (vanilla Raft)
- **BALLAST**: LinUCB contextual bandit for adaptive timeouts

Based on the paper: [BALLAST: Bandit-Assisted Learning for Latency-Aware Stable Timeouts in Raft](https://arxiv.org/abs/2512.21165)

## Results

BALLAST reduces total cluster unavailability by **84%** compared to random timeouts:

| Scenario | Random (ms) | BALLAST (ms) | Improvement |
|----------|-------------|--------------|-------------|
| WAN Bursty | 19068 | 1763 | **+90.8%** |
| Heterogeneous | 993 | 304 | **+69.4%** |
| Stable LAN | 214 | 184 | +14.0% |
| Stable WAN | 388 | 343 | +11.6% |
| WAN Lossy | 466 | 419 | +10.1% |
| **TOTAL** | 21537 | 3448 | **+84.0%** |

The biggest improvements are in challenging network conditions (bursty traffic, heterogeneous nodes) where BALLAST learns to use longer timeouts adaptively.

## How It Works

### The Problem

Raft uses randomized election timeouts (typically 150-300ms) to avoid split votes. This works well in stable LANs but fails in:
- **WAN networks** with variable latency
- **Lossy networks** with packet drops
- **Bursty conditions** with correlated failures
- **Heterogeneous clusters** with nodes of different performance

### The Solution

BALLAST replaces fixed timeout ranges with a **LinUCB contextual bandit** that:
1. Observes network conditions (latency, variance, loss rate)
2. Selects timeout from discrete options based on learned policy
3. Receives reward based on cluster stability
4. Updates its model to improve future selections

Key features:
- **Safe exploration**: Limits risky choices during unstable periods
- **Online learning**: No offline training required
- **Negative feedback**: Penalizes timeouts that lead to unnecessary elections

## Project Structure

```
src/
├── bandit.rs      # LinUCB contextual bandit implementation
├── network.rs     # Network simulation (6 scenarios)
├── raft.rs        # Simplified Raft node state machine
├── strategy.rs    # Timeout strategies (Random, BALLAST, Fixed)
├── simulation.rs  # Discrete-event simulation engine
└── main.rs        # CLI and comparison runner
```

## Usage

```bash
# Build and run
cargo run --release

# Run tests
cargo test
```

### Configuration

Edit constants in `main.rs`:
```rust
const N_NODES: usize = 5;           // Cluster size
const HEARTBEAT_INTERVAL: u64 = 50; // Leader heartbeat (ms)
const SIMULATION_TICKS: u64 = 50_000; // Simulation duration (ms)
```

Timeout options in `strategy.rs`:
```rust
pub const TIMEOUT_OPTIONS: [u64; 8] = [150, 200, 250, 300, 400, 500, 700, 1000];
```

## Network Scenarios

| Scenario | Description |
|----------|-------------|
| Stable LAN | Low latency (~1ms), no packet loss |
| Stable WAN | Moderate latency (~50ms), minimal loss |
| WAN Long-tail | Log-normal latency distribution with heavy tail |
| WAN Lossy | 5% packet loss rate |
| WAN Bursty | Correlated bursts of high latency and loss |
| Heterogeneous | Nodes with 2.5x performance difference |

## LinUCB Algorithm

The bandit selects arms (timeout values) using Upper Confidence Bound:

```
a_t = argmax_a (θ_a^T x_t + α √(x_t^T A_a^{-1} x_t))
```

Where:
- `x_t` = context vector (normalized latency, variance, loss rate, burst flag)
- `θ_a` = learned weights for arm `a`
- `α` = exploration parameter (default: 1.0)
- Second term = exploration bonus (uncertainty)

## Dependencies

- `nalgebra` - Linear algebra for LinUCB
- `rand` - Random number generation
- `rand_distr` - Statistical distributions (Normal, LogNormal, Exp)

## License

MIT

## References

- [BALLAST Paper (arXiv:2512.21165)](https://arxiv.org/abs/2512.21165)
- [Raft Consensus Algorithm](https://raft.github.io/)
- [LinUCB Algorithm](https://arxiv.org/abs/1003.0146)
