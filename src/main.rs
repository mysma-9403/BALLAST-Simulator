//! Raft BALLAST Simulator
//!
//! Compares timeout strategies for Raft leader election:
//! - Random: Traditional randomized timeouts (vanilla Raft)
//! - BALLAST: LinUCB contextual bandit for adaptive timeouts

mod bandit;
mod network;
mod raft;
mod simulation;
mod strategy;

use network::NetworkScenario;
use simulation::{Simulation, SimulationStats};
use strategy::{BallastStrategy, RandomStrategy, TimeoutStrategy};

const N_NODES: usize = 5;
const HEARTBEAT_INTERVAL: u64 = 50; // ms
const SIMULATION_TICKS: u64 = 50_000; // 50 seconds

fn run_simulation<S: TimeoutStrategy>(
    scenario: NetworkScenario,
    strategy: S,
) -> (SimulationStats, String) {
    let mut sim = Simulation::new(N_NODES, scenario, strategy, HEARTBEAT_INTERVAL);
    let stats = sim.run(SIMULATION_TICKS);
    let strategy_stats = sim.get_strategy().stats();
    (stats, strategy_stats)
}

fn print_header() {
    println!();
    println!("╔══════════════════════════════════════════════════════════════════════════════╗");
    println!("║           RAFT BALLAST SIMULATOR - Timeout Strategy Comparison               ║");
    println!("║                                                                              ║");
    println!("║  Comparing: Random timeouts (vanilla Raft) vs BALLAST (LinUCB bandit)        ║");
    println!("╚══════════════════════════════════════════════════════════════════════════════╝");
    println!();
    println!("Configuration:");
    println!("  • Nodes: {}", N_NODES);
    println!("  • Heartbeat interval: {}ms", HEARTBEAT_INTERVAL);
    println!("  • Simulation duration: {}ms ({:.1}s)", SIMULATION_TICKS, SIMULATION_TICKS as f64 / 1000.0);
    println!();
}

fn print_scenario_header(scenario: NetworkScenario) {
    println!("┌──────────────────────────────────────────────────────────────────────────────┐");
    println!("│ Scenario: {:67} │", scenario.name());
    println!("└──────────────────────────────────────────────────────────────────────────────┘");
}

fn print_results(
    random_stats: &SimulationStats,
    ballast_stats: &SimulationStats,
    random_strategy_stats: &str,
    ballast_strategy_stats: &str,
) {
    println!();
    println!("┌─────────────────┬──────────────────────┬──────────────────────┐");
    println!("│     Metric      │       Random         │       BALLAST        │");
    println!("├─────────────────┼──────────────────────┼──────────────────────┤");

    // Unavailable time
    let random_unavail = random_stats.unavailable_time;
    let ballast_unavail = ballast_stats.unavailable_time;
    let unavail_diff = if random_unavail > 0 {
        ((random_unavail as f64 - ballast_unavail as f64) / random_unavail as f64 * 100.0) as i64
    } else {
        0
    };
    let unavail_indicator = if unavail_diff > 0 { "↓" } else if unavail_diff < 0 { "↑" } else { "=" };

    println!(
        "│ Unavailable     │ {:>15}ms    │ {:>12}ms {:>3}% {} │",
        random_unavail, ballast_unavail, unavail_diff.abs(), unavail_indicator
    );

    // Availability
    println!(
        "│ Availability    │ {:>15.1}%    │ {:>15.1}%    │",
        random_stats.availability_percent(),
        ballast_stats.availability_percent()
    );

    // Elections started
    println!(
        "│ Elections       │ {:>18}    │ {:>18}    │",
        random_stats.elections_started, ballast_stats.elections_started
    );

    // Split votes
    let split_diff = random_stats.split_votes as i64 - ballast_stats.split_votes as i64;
    let split_indicator = if split_diff > 0 { "↓" } else if split_diff < 0 { "↑" } else { "=" };
    println!(
        "│ Split votes     │ {:>18}    │ {:>14} {:>3} {} │",
        random_stats.split_votes, ballast_stats.split_votes, split_diff.abs(), split_indicator
    );

    // Leader changes
    println!(
        "│ Leader changes  │ {:>18}    │ {:>18}    │",
        random_stats.leader_changes, ballast_stats.leader_changes
    );

    println!("└─────────────────┴──────────────────────┴──────────────────────┘");

    // Strategy details
    println!();
    println!("Strategy details:");
    println!("  Random:  {}", random_strategy_stats);
    println!("  BALLAST: {}", ballast_strategy_stats);
    println!();
}

fn print_summary(all_results: &[(NetworkScenario, SimulationStats, SimulationStats)]) {
    println!();
    println!("╔══════════════════════════════════════════════════════════════════════════════╗");
    println!("║                              SUMMARY                                         ║");
    println!("╚══════════════════════════════════════════════════════════════════════════════╝");
    println!();
    println!("┌─────────────────────┬──────────────┬──────────────┬──────────────┐");
    println!("│      Scenario       │ Random (ms)  │ BALLAST (ms) │ Improvement  │");
    println!("├─────────────────────┼──────────────┼──────────────┼──────────────┤");

    let mut total_random = 0u64;
    let mut total_ballast = 0u64;

    for (scenario, random_stats, ballast_stats) in all_results {
        let improvement = if random_stats.unavailable_time > 0 {
            (random_stats.unavailable_time as f64 - ballast_stats.unavailable_time as f64)
                / random_stats.unavailable_time as f64
                * 100.0
        } else {
            0.0
        };

        let indicator = if improvement > 0.0 { "✓" } else { "✗" };

        println!(
            "│ {:19} │ {:>12} │ {:>12} │ {:>+9.1}% {} │",
            scenario.name(),
            random_stats.unavailable_time,
            ballast_stats.unavailable_time,
            improvement,
            indicator
        );

        total_random += random_stats.unavailable_time;
        total_ballast += ballast_stats.unavailable_time;
    }

    println!("├─────────────────────┼──────────────┼──────────────┼──────────────┤");

    let total_improvement = if total_random > 0 {
        (total_random as f64 - total_ballast as f64) / total_random as f64 * 100.0
    } else {
        0.0
    };

    println!(
        "│ {:19} │ {:>12} │ {:>12} │ {:>+9.1}% {} │",
        "TOTAL",
        total_random,
        total_ballast,
        total_improvement,
        if total_improvement > 0.0 { "✓" } else { "✗" }
    );

    println!("└─────────────────────┴──────────────┴──────────────┴──────────────┘");
    println!();

    if total_improvement > 0.0 {
        println!("🎉 BALLAST reduced total unavailability by {:.1}%", total_improvement);
    } else {
        println!("⚠️  BALLAST did not improve overall unavailability");
    }
    println!();
}

fn main() {
    print_header();

    let scenarios = NetworkScenario::all();
    let mut all_results = Vec::new();

    for scenario in scenarios {
        print_scenario_header(scenario);
        println!("  Running Random strategy...");

        let random_strategy = RandomStrategy::new(150, 300);
        let (random_stats, random_strategy_stats) = run_simulation(scenario, random_strategy);

        println!("  Running BALLAST strategy...");

        let ballast_strategy = BallastStrategy::new(1.0);
        let (ballast_stats, ballast_strategy_stats) = run_simulation(scenario, ballast_strategy);

        print_results(
            &random_stats,
            &ballast_stats,
            &random_strategy_stats,
            &ballast_strategy_stats,
        );

        all_results.push((scenario, random_stats, ballast_stats));
    }

    print_summary(&all_results);
}
