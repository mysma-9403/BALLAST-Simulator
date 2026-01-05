//! Network simulation with various conditions (LAN, WAN, lossy, etc.)

use rand::Rng;
use rand_distr::{Distribution, Exp, LogNormal, Normal};

/// Network condition scenario
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum NetworkScenario {
    /// Stable LAN: low latency, no loss
    StableLan,
    /// Stable WAN: moderate latency, minimal loss
    StableWan,
    /// WAN with long-tail latency distribution
    WanLongTail,
    /// WAN with packet loss
    WanLossy,
    /// WAN with correlated bursts of problems
    WanBursty,
    /// Heterogeneous nodes (different performance)
    Heterogeneous,
}

impl NetworkScenario {
    pub fn name(&self) -> &'static str {
        match self {
            Self::StableLan => "Stable LAN",
            Self::StableWan => "Stable WAN",
            Self::WanLongTail => "WAN Long-tail",
            Self::WanLossy => "WAN Lossy",
            Self::WanBursty => "WAN Bursty",
            Self::Heterogeneous => "Heterogeneous",
        }
    }

    pub fn all() -> Vec<NetworkScenario> {
        vec![
            Self::StableLan,
            Self::StableWan,
            Self::WanLongTail,
            Self::WanLossy,
            Self::WanBursty,
            Self::Heterogeneous,
        ]
    }
}

/// Network simulator that generates latencies and packet loss
pub struct NetworkSimulator {
    scenario: NetworkScenario,
    /// Current "burst" state for bursty scenario
    in_burst: bool,
    burst_remaining: u32,
    /// Node performance multipliers for heterogeneous scenario
    node_multipliers: Vec<f64>,
}

impl NetworkSimulator {
    pub fn new(scenario: NetworkScenario, n_nodes: usize) -> Self {
        let node_multipliers = if scenario == NetworkScenario::Heterogeneous {
            // Some nodes are 2-3x slower
            (0..n_nodes)
                .map(|i| if i % 3 == 0 { 2.5 } else { 1.0 })
                .collect()
        } else {
            vec![1.0; n_nodes]
        };

        Self {
            scenario,
            in_burst: false,
            burst_remaining: 0,
            node_multipliers,
        }
    }

    /// Get one-way latency between two nodes (in milliseconds)
    pub fn get_latency(&mut self, from: usize, to: usize, rng: &mut impl Rng) -> f64 {
        let base_latency = match self.scenario {
            NetworkScenario::StableLan => self.stable_lan_latency(rng),
            NetworkScenario::StableWan => self.stable_wan_latency(rng),
            NetworkScenario::WanLongTail => self.long_tail_latency(rng),
            NetworkScenario::WanLossy => self.stable_wan_latency(rng),
            NetworkScenario::WanBursty => self.bursty_latency(rng),
            NetworkScenario::Heterogeneous => self.stable_wan_latency(rng),
        };

        // Apply node multipliers
        let from_mult = self.node_multipliers.get(from).copied().unwrap_or(1.0);
        let to_mult = self.node_multipliers.get(to).copied().unwrap_or(1.0);

        base_latency * (from_mult + to_mult) / 2.0
    }

    /// Check if a packet is lost
    pub fn is_packet_lost(&mut self, rng: &mut impl Rng) -> bool {
        match self.scenario {
            NetworkScenario::StableLan => false,
            NetworkScenario::StableWan => rng.gen::<f64>() < 0.001, // 0.1% loss
            NetworkScenario::WanLongTail => rng.gen::<f64>() < 0.01, // 1% loss
            NetworkScenario::WanLossy => rng.gen::<f64>() < 0.05,   // 5% loss
            NetworkScenario::WanBursty => {
                if self.in_burst {
                    rng.gen::<f64>() < 0.2 // 20% loss during burst
                } else {
                    rng.gen::<f64>() < 0.01
                }
            }
            NetworkScenario::Heterogeneous => rng.gen::<f64>() < 0.02,
        }
    }

    /// Update burst state (call once per simulation tick)
    pub fn tick(&mut self, rng: &mut impl Rng) {
        if self.scenario == NetworkScenario::WanBursty {
            if self.in_burst {
                self.burst_remaining = self.burst_remaining.saturating_sub(1);
                if self.burst_remaining == 0 {
                    self.in_burst = false;
                }
            } else if rng.gen::<f64>() < 0.02 {
                // 2% chance to start burst
                self.in_burst = true;
                self.burst_remaining = rng.gen_range(50..200); // 50-200 ticks
            }
        }
    }

    /// Get current network conditions as feature vector for bandit
    pub fn get_context(&self) -> Vec<f64> {
        let (base_latency, variance, loss_prob) = match self.scenario {
            NetworkScenario::StableLan => (1.0, 0.1, 0.0),
            NetworkScenario::StableWan => (50.0, 10.0, 0.001),
            NetworkScenario::WanLongTail => (80.0, 50.0, 0.01),
            NetworkScenario::WanLossy => (50.0, 15.0, 0.05),
            NetworkScenario::WanBursty => {
                if self.in_burst {
                    (150.0, 80.0, 0.2)
                } else {
                    (50.0, 15.0, 0.01)
                }
            }
            NetworkScenario::Heterogeneous => (70.0, 30.0, 0.02),
        };

        // Normalize features to [0, 1] range
        vec![
            base_latency / 200.0,
            variance / 100.0,
            loss_prob,
            if self.in_burst { 1.0 } else { 0.0 },
        ]
    }

    // --- Private latency generators ---

    fn stable_lan_latency(&self, rng: &mut impl Rng) -> f64 {
        let normal = Normal::new(1.0, 0.2).unwrap();
        let sample: f64 = normal.sample(rng);
        sample.max(0.1)
    }

    fn stable_wan_latency(&self, rng: &mut impl Rng) -> f64 {
        let normal = Normal::new(50.0, 10.0).unwrap();
        let sample: f64 = normal.sample(rng);
        sample.max(5.0)
    }

    fn long_tail_latency(&self, rng: &mut impl Rng) -> f64 {
        // Log-normal distribution gives long tail
        let ln = LogNormal::new(4.0, 0.8).unwrap(); // mean ~80ms, with long tail
        let sample: f64 = ln.sample(rng);
        sample.min(2000.0) // Cap at 2 seconds
    }

    fn bursty_latency(&self, rng: &mut impl Rng) -> f64 {
        if self.in_burst {
            // During burst: high, variable latency
            let exp = Exp::new(1.0 / 150.0).unwrap();
            let sample: f64 = exp.sample(rng);
            50.0 + sample.min(500.0)
        } else {
            self.stable_wan_latency(rng)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_latency_ranges() {
        let mut rng = rand::thread_rng();

        for scenario in NetworkScenario::all() {
            let mut net = NetworkSimulator::new(scenario, 5);
            let mut latencies = Vec::new();

            for _ in 0..100 {
                net.tick(&mut rng);
                latencies.push(net.get_latency(0, 1, &mut rng));
            }

            let avg: f64 = latencies.iter().sum::<f64>() / latencies.len() as f64;
            assert!(avg > 0.0, "Scenario {:?} has zero latency", scenario);
            println!("{:?}: avg latency = {:.2}ms", scenario, avg);
        }
    }
}
