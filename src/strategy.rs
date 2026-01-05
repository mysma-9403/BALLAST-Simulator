//! Timeout selection strategies: Random vs BALLAST (LinUCB)

use crate::bandit::LinUCB;
use rand::Rng;

/// Discrete timeout options (in simulation ticks, where 1 tick = 1ms)
/// Minimum should be > 2*RTT for WAN (~100ms RTT = 200ms min timeout)
pub const TIMEOUT_OPTIONS: [u64; 8] = [150, 200, 250, 300, 400, 500, 700, 1000];

/// Timeout selection strategy
pub trait TimeoutStrategy {
    /// Select next timeout value
    fn select_timeout(&mut self, context: &[f64], rng: &mut impl Rng) -> u64;

    /// Update strategy after observing outcome
    fn update(&mut self, context: &[f64], timeout: u64, reward: f64);

    /// Get strategy name
    fn name(&self) -> &'static str;

    /// Get statistics string
    fn stats(&self) -> String;
}

/// Random timeout selection (vanilla Raft)
pub struct RandomStrategy {
    min_timeout: u64,
    max_timeout: u64,
    selections: u64,
}

impl RandomStrategy {
    pub fn new(min_timeout: u64, max_timeout: u64) -> Self {
        Self {
            min_timeout,
            max_timeout,
            selections: 0,
        }
    }
}

impl TimeoutStrategy for RandomStrategy {
    fn select_timeout(&mut self, _context: &[f64], rng: &mut impl Rng) -> u64 {
        self.selections += 1;
        rng.gen_range(self.min_timeout..=self.max_timeout)
    }

    fn update(&mut self, _context: &[f64], _timeout: u64, _reward: f64) {
        // Random strategy doesn't learn
    }

    fn name(&self) -> &'static str {
        "Random"
    }

    fn stats(&self) -> String {
        format!(
            "Range: [{}-{}ms], Selections: {}",
            self.min_timeout, self.max_timeout, self.selections
        )
    }
}

/// BALLAST strategy using LinUCB
pub struct BallastStrategy {
    bandit: LinUCB,
    /// Whether we're in "safe" mode (limit exploration)
    safe_mode: bool,
    /// Recent failures count (for safe mode detection)
    recent_failures: u32,
    /// Total selections
    selections: u64,
}

impl BallastStrategy {
    pub fn new(alpha: f64) -> Self {
        // 4 context features, 8 timeout options
        let bandit = LinUCB::new(TIMEOUT_OPTIONS.len(), 4, alpha);

        Self {
            bandit,
            safe_mode: false,
            recent_failures: 0,
            selections: 0,
        }
    }

    fn timeout_to_arm(timeout: u64) -> usize {
        TIMEOUT_OPTIONS
            .iter()
            .position(|&t| t == timeout)
            .unwrap_or(0)
    }

    fn arm_to_timeout(arm: usize) -> u64 {
        TIMEOUT_OPTIONS.get(arm).copied().unwrap_or(TIMEOUT_OPTIONS[0])
    }

    /// Update safe mode based on recent performance
    fn update_safe_mode(&mut self, reward: f64) {
        if reward < 0.3 {
            self.recent_failures += 1;
        } else {
            self.recent_failures = self.recent_failures.saturating_sub(1);
        }

        // Enter safe mode after 3 consecutive low rewards
        self.safe_mode = self.recent_failures >= 3;
    }
}

impl TimeoutStrategy for BallastStrategy {
    fn select_timeout(&mut self, context: &[f64], rng: &mut impl Rng) -> u64 {
        self.selections += 1;

        let arm = if self.safe_mode {
            // In safe mode, only use middle range (arms 2-5)
            self.bandit.select_arm_safe(context, 2, 5, rng)
        } else {
            self.bandit.select_arm(context)
        };

        Self::arm_to_timeout(arm)
    }

    fn update(&mut self, context: &[f64], timeout: u64, reward: f64) {
        let arm = Self::timeout_to_arm(timeout);
        self.bandit.update(arm, context, reward);
        self.update_safe_mode(reward);
    }

    fn name(&self) -> &'static str {
        "BALLAST"
    }

    fn stats(&self) -> String {
        let arm_stats = self.bandit.get_arm_stats();
        let total: u64 = arm_stats.iter().sum();

        if total == 0 {
            return "No selections yet".to_string();
        }

        let distribution: Vec<String> = TIMEOUT_OPTIONS
            .iter()
            .zip(arm_stats.iter())
            .filter(|(_, &count)| count > 0)
            .map(|(&timeout, &count)| {
                format!("{}ms:{:.0}%", timeout, 100.0 * count as f64 / total as f64)
            })
            .collect();

        format!(
            "Safe mode: {}, Distribution: [{}]",
            self.safe_mode,
            distribution.join(", ")
        )
    }
}

/// Fixed timeout strategy (for comparison)
pub struct FixedStrategy {
    timeout: u64,
    selections: u64,
}

impl FixedStrategy {
    pub fn new(timeout: u64) -> Self {
        Self {
            timeout,
            selections: 0,
        }
    }
}

impl TimeoutStrategy for FixedStrategy {
    fn select_timeout(&mut self, _context: &[f64], _rng: &mut impl Rng) -> u64 {
        self.selections += 1;
        self.timeout
    }

    fn update(&mut self, _context: &[f64], _timeout: u64, _reward: f64) {}

    fn name(&self) -> &'static str {
        "Fixed"
    }

    fn stats(&self) -> String {
        format!("Timeout: {}ms, Selections: {}", self.timeout, self.selections)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_random_strategy() {
        let mut strategy = RandomStrategy::new(150, 300);
        let mut rng = rand::thread_rng();
        let context = vec![0.5, 0.5, 0.1, 0.0];

        for _ in 0..100 {
            let timeout = strategy.select_timeout(&context, &mut rng);
            assert!(timeout >= 150 && timeout <= 300);
        }
    }

    #[test]
    fn test_ballast_strategy() {
        let mut strategy = BallastStrategy::new(1.0);
        let mut rng = rand::thread_rng();
        let context = vec![0.5, 0.5, 0.1, 0.0];

        let timeout = strategy.select_timeout(&context, &mut rng);
        assert!(TIMEOUT_OPTIONS.contains(&timeout));

        strategy.update(&context, timeout, 0.8);
    }
}
