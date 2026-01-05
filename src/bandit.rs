//! LinUCB contextual bandit implementation for BALLAST
//!
//! Based on "A Contextual-Bandit Approach to Personalized News Article Recommendation" (Li et al.)

use nalgebra::{DMatrix, DVector};
use rand::Rng;

/// LinUCB bandit with disjoint linear models per arm
pub struct LinUCB {
    /// Number of arms (discrete timeout values)
    n_arms: usize,
    /// Number of context features
    n_features: usize,
    /// Exploration parameter (higher = more exploration)
    alpha: f64,
    /// A matrices (one per arm): A_a = D_a^T D_a + I
    a_matrices: Vec<DMatrix<f64>>,
    /// b vectors (one per arm): b_a = D_a^T c_a
    b_vectors: Vec<DVector<f64>>,
    /// Cached theta vectors (weights per arm)
    theta_vectors: Vec<DVector<f64>>,
    /// Total pulls per arm (for statistics)
    arm_pulls: Vec<u64>,
}

impl LinUCB {
    /// Create a new LinUCB bandit
    ///
    /// # Arguments
    /// * `n_arms` - Number of discrete timeout options
    /// * `n_features` - Dimension of context vector
    /// * `alpha` - Exploration parameter (typically 0.1 - 2.0)
    pub fn new(n_arms: usize, n_features: usize, alpha: f64) -> Self {
        let a_matrices = (0..n_arms)
            .map(|_| DMatrix::identity(n_features, n_features))
            .collect();

        let b_vectors = (0..n_arms)
            .map(|_| DVector::zeros(n_features))
            .collect();

        let theta_vectors = (0..n_arms)
            .map(|_| DVector::zeros(n_features))
            .collect();

        Self {
            n_arms,
            n_features,
            alpha,
            a_matrices,
            b_vectors,
            theta_vectors,
            arm_pulls: vec![0; n_arms],
        }
    }

    /// Select the best arm given current context
    ///
    /// Uses Upper Confidence Bound: θ_a^T x + α * sqrt(x^T A_a^{-1} x)
    pub fn select_arm(&mut self, context: &[f64]) -> usize {
        assert_eq!(context.len(), self.n_features);
        let x = DVector::from_column_slice(context);

        let mut best_arm = 0;
        let mut best_ucb = f64::NEG_INFINITY;

        for arm in 0..self.n_arms {
            // Solve A_a * theta_a = b_a
            let a_inv = self.a_matrices[arm]
                .clone()
                .try_inverse()
                .unwrap_or_else(|| DMatrix::identity(self.n_features, self.n_features));

            let theta = &a_inv * &self.b_vectors[arm];
            self.theta_vectors[arm] = theta.clone();

            // Calculate UCB
            let exploitation = theta.dot(&x);
            let exploration = self.alpha * (x.dot(&(&a_inv * &x))).sqrt();
            let ucb = exploitation + exploration;

            if ucb > best_ucb {
                best_ucb = ucb;
                best_arm = arm;
            }
        }

        best_arm
    }

    /// Select arm with safety constraints (risk-capping)
    ///
    /// During unstable periods, limits exploration to "safe" arms
    pub fn select_arm_safe(
        &mut self,
        context: &[f64],
        min_arm: usize,
        max_arm: usize,
        rng: &mut impl Rng,
    ) -> usize {
        let selected = self.select_arm(context);

        // Clamp to safe range
        let clamped = selected.clamp(min_arm, max_arm);

        // If we had to clamp, occasionally explore within safe range
        if clamped != selected && rng.gen::<f64>() < 0.1 {
            rng.gen_range(min_arm..=max_arm)
        } else {
            clamped
        }
    }

    /// Update model after observing reward
    ///
    /// # Arguments
    /// * `arm` - The arm that was pulled
    /// * `context` - The context when arm was pulled
    /// * `reward` - Observed reward (higher is better)
    pub fn update(&mut self, arm: usize, context: &[f64], reward: f64) {
        assert_eq!(context.len(), self.n_features);
        let x = DVector::from_column_slice(context);

        // A_a = A_a + x * x^T
        self.a_matrices[arm] += &x * x.transpose();

        // b_a = b_a + r * x
        self.b_vectors[arm] += reward * &x;

        self.arm_pulls[arm] += 1;
    }

    /// Get statistics about arm usage
    pub fn get_arm_stats(&self) -> &[u64] {
        &self.arm_pulls
    }

    /// Get learned weights for an arm (for debugging/visualization)
    pub fn get_theta(&self, arm: usize) -> &DVector<f64> {
        &self.theta_vectors[arm]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_linucb_basic() {
        let mut bandit = LinUCB::new(4, 3, 1.0);

        // Simple context
        let context = vec![1.0, 0.5, 0.2];

        // First selection should work
        let arm = bandit.select_arm(&context);
        assert!(arm < 4);

        // Update should work
        bandit.update(arm, &context, 1.0);
        assert_eq!(bandit.arm_pulls[arm], 1);
    }

    #[test]
    fn test_linucb_learns() {
        let mut bandit = LinUCB::new(3, 2, 0.5);
        let mut rng = rand::thread_rng();

        // Arm 2 is always best for context [1, 0]
        let context = vec![1.0, 0.0];

        for _ in 0..100 {
            let arm = bandit.select_arm(&context);
            let reward = if arm == 2 { 1.0 } else { 0.0 };
            bandit.update(arm, &context, reward);
        }

        // After learning, should prefer arm 2
        let final_arm = bandit.select_arm(&context);
        assert_eq!(final_arm, 2);
    }
}
