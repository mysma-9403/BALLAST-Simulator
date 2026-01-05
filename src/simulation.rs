use crate::network::{NetworkScenario, NetworkSimulator};
use crate::raft::{NodeState, RaftNode};
use crate::strategy::TimeoutStrategy;
use rand::Rng;
use std::collections::BinaryHeap;
use std::cmp::Ordering;

#[derive(Debug, Clone)]
pub enum EventType {
    Heartbeat { leader_id: usize },
    ReceiveHeartbeat { node_id: usize, leader_term: u64 },
    StartElection { node_id: usize },
    ReceiveVoteRequest {
        node_id: usize,
        candidate_id: usize,
        candidate_term: u64,
    },
    ReceiveVote {
        node_id: usize,
        voter_term: u64,
        granted: bool,
    },
    Tick,
}

#[derive(Debug, Clone)]
struct Event {
    time: u64,
    event_type: EventType,
}

impl PartialEq for Event {
    fn eq(&self, other: &Self) -> bool {
        self.time == other.time
    }
}

impl Eq for Event {}

impl PartialOrd for Event {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Event {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse ordering for min-heap behavior
        other.time.cmp(&self.time)
    }
}

/// Simulation statistics
#[derive(Debug, Default, Clone)]
pub struct SimulationStats {
    /// Total simulation time
    pub total_time: u64,
    /// Time without a leader (unavailable)
    pub unavailable_time: u64,
    /// Number of elections started
    pub elections_started: u64,
    /// Number of split votes (failed elections)
    pub split_votes: u64,
    /// Number of successful leader elections
    pub successful_elections: u64,
    /// Number of leader changes
    pub leader_changes: u64,
}

impl SimulationStats {
    pub fn availability_percent(&self) -> f64 {
        if self.total_time == 0 {
            return 100.0;
        }
        100.0 * (1.0 - self.unavailable_time as f64 / self.total_time as f64)
    }
}

/// The main simulation engine
pub struct Simulation<S: TimeoutStrategy> {
    nodes: Vec<RaftNode>,
    network: NetworkSimulator,
    strategy: S,
    events: BinaryHeap<Event>,
    current_time: u64,
    stats: SimulationStats,
    current_leader: Option<usize>,
    heartbeat_interval: u64,
}

impl<S: TimeoutStrategy> Simulation<S> {
    pub fn new(
        n_nodes: usize,
        scenario: NetworkScenario,
        mut strategy: S,
        heartbeat_interval: u64,
    ) -> Self {
        let mut rng = rand::thread_rng();
        let network = NetworkSimulator::new(scenario, n_nodes);
        let context = network.get_context();

        // Initialize nodes with initial timeouts from strategy
        // Add random offset to avoid synchronized elections
        let nodes: Vec<RaftNode> = (0..n_nodes)
            .map(|id| {
                let base_timeout = strategy.select_timeout(&context, &mut rng);
                // Add random offset (0-50% of base timeout) to desynchronize nodes
                let offset = rng.gen_range(0..=base_timeout / 2);
                RaftNode::new(id, base_timeout + offset)
            })
            .collect();

        let mut sim = Self {
            nodes,
            network,
            strategy,
            events: BinaryHeap::new(),
            current_time: 0,
            stats: SimulationStats::default(),
            current_leader: None,
            heartbeat_interval,
        };

        // Schedule initial tick
        sim.schedule(0, EventType::Tick);

        sim
    }

    fn schedule(&mut self, time: u64, event_type: EventType) {
        self.events.push(Event { time, event_type });
    }

    fn schedule_delayed(&mut self, delay: u64, event_type: EventType) {
        self.schedule(self.current_time + delay, event_type);
    }

    /// Run simulation for specified number of ticks
    pub fn run(&mut self, max_ticks: u64) -> SimulationStats {
        let mut rng = rand::thread_rng();

        while let Some(event) = self.events.pop() {
            if event.time > max_ticks {
                break;
            }

            self.current_time = event.time;
            self.process_event(event.event_type, &mut rng);
        }

        self.stats.total_time = self.current_time;
        self.stats.clone()
    }

    fn process_event(&mut self, event_type: EventType, rng: &mut impl Rng) {
        match event_type {
            EventType::Tick => self.process_tick(rng),
            EventType::Heartbeat { leader_id } => self.process_heartbeat(leader_id, rng),
            EventType::ReceiveHeartbeat { node_id, leader_term } => {
                self.process_receive_heartbeat(node_id, leader_term, rng);
            }
            EventType::StartElection { node_id } => self.process_start_election(node_id, rng),
            EventType::ReceiveVoteRequest {
                node_id,
                candidate_id,
                candidate_term,
            } => {
                self.process_receive_vote_request(node_id, candidate_id, candidate_term, rng);
            }
            EventType::ReceiveVote {
                node_id,
                voter_term,
                granted,
            } => {
                self.process_receive_vote(node_id, voter_term, granted, rng);
            }
        }
    }

    fn process_tick(&mut self, rng: &mut impl Rng) {
        // Update network conditions
        self.network.tick(rng);

        // Track unavailability
        if self.current_leader.is_none() {
            self.stats.unavailable_time += 1;
        }

        // Tick all nodes
        for node_id in 0..self.nodes.len() {
            let timeout_fired = self.nodes[node_id].tick();

            if timeout_fired && !self.nodes[node_id].is_leader() {
                // Election timeout - start election
                self.schedule_delayed(0, EventType::StartElection { node_id });
            }
        }

        // Schedule leader heartbeat
        if let Some(leader_id) = self.current_leader {
            if self.current_time % self.heartbeat_interval == 0 {
                self.schedule_delayed(0, EventType::Heartbeat { leader_id });
            }
        }

        // Schedule next tick
        self.schedule_delayed(1, EventType::Tick);
    }

    fn process_heartbeat(&mut self, leader_id: usize, rng: &mut impl Rng) {
        let leader_term = self.nodes[leader_id].current_term;

        for node_id in 0..self.nodes.len() {
            if node_id == leader_id {
                continue;
            }

            // Check for packet loss
            if self.network.is_packet_lost(rng) {
                continue;
            }

            let latency = self.network.get_latency(leader_id, node_id, rng) as u64;
            self.schedule_delayed(
                latency,
                EventType::ReceiveHeartbeat {
                    node_id,
                    leader_term,
                },
            );
        }
    }

    fn process_receive_heartbeat(&mut self, node_id: usize, leader_term: u64, rng: &mut impl Rng) {
        let context = self.network.get_context();
        let new_timeout = self.strategy.select_timeout(&context, rng);

        self.nodes[node_id].receive_heartbeat(leader_term, new_timeout);

        // Reward: good if we're stable (leader exists, no election needed)
        let reward = if self.current_leader.is_some() {
            0.8
        } else {
            0.2
        };
        self.strategy.update(&context, new_timeout, reward);
    }

    fn process_start_election(&mut self, node_id: usize, rng: &mut impl Rng) {
        // Don't start election if already leader
        if self.nodes[node_id].is_leader() {
            return;
        }

        self.stats.elections_started += 1;
        let context = self.network.get_context();

        // Penalize the previous timeout that led to this election
        // (timeout was too short, we didn't receive heartbeat in time)
        let old_timeout = self.nodes[node_id].election_timeout;
        self.strategy.update(&context, old_timeout, 0.1);

        let timeout = self.strategy.select_timeout(&context, rng);

        self.nodes[node_id].start_election(timeout);
        let candidate_term = self.nodes[node_id].current_term;

        // If this node was the leader, we lost leadership
        if self.current_leader == Some(node_id) {
            self.current_leader = None;
        }

        // Send vote requests to all other nodes
        for other_id in 0..self.nodes.len() {
            if other_id == node_id {
                continue;
            }

            if self.network.is_packet_lost(rng) {
                continue;
            }

            let latency = self.network.get_latency(node_id, other_id, rng) as u64;
            self.schedule_delayed(
                latency,
                EventType::ReceiveVoteRequest {
                    node_id: other_id,
                    candidate_id: node_id,
                    candidate_term,
                },
            );
        }
    }

    fn process_receive_vote_request(
        &mut self,
        node_id: usize,
        candidate_id: usize,
        candidate_term: u64,
        rng: &mut impl Rng,
    ) {
        let granted = self.nodes[node_id].receive_vote_request(candidate_id, candidate_term);
        let voter_term = self.nodes[node_id].current_term;

        if self.network.is_packet_lost(rng) {
            return;
        }

        let latency = self.network.get_latency(node_id, candidate_id, rng) as u64;
        self.schedule_delayed(
            latency,
            EventType::ReceiveVote {
                node_id: candidate_id,
                voter_term,
                granted,
            },
        );
    }

    fn process_receive_vote(&mut self, node_id: usize, voter_term: u64, granted: bool, rng: &mut impl Rng) {
        self.nodes[node_id].receive_vote(voter_term, granted);

        let n_nodes = self.nodes.len();
        if self.nodes[node_id].has_won_election(n_nodes) {
            // Won election!
            self.nodes[node_id].become_leader();

            let old_leader = self.current_leader;
            self.current_leader = Some(node_id);

            if old_leader != self.current_leader {
                self.stats.leader_changes += 1;
            }
            self.stats.successful_elections += 1;

            // Update strategy with positive reward
            let context = self.network.get_context();
            let timeout = self.nodes[node_id].election_timeout;
            self.strategy.update(&context, timeout, 1.0);

            // Send immediate heartbeat
            self.schedule_delayed(0, EventType::Heartbeat { leader_id: node_id });
        }
    }

    /// Check for split votes (multiple candidates, no winner)
    pub fn check_split_votes(&mut self) {
        let candidates: Vec<_> = self
            .nodes
            .iter()
            .filter(|n| n.state == NodeState::Candidate)
            .collect();

        if candidates.len() > 1 {
            // Check if any can still win
            let n_nodes = self.nodes.len();
            let can_win = candidates.iter().any(|c| c.votes_received > n_nodes / 2);

            if !can_win {
                // Split vote detected
                self.stats.split_votes += 1;

                // Update strategy with negative reward
                let context = self.network.get_context();
                for candidate in &candidates {
                    self.strategy.update(&context, candidate.election_timeout, 0.1);
                }
            }
        }
    }

    pub fn get_strategy(&self) -> &S {
        &self.strategy
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::strategy::RandomStrategy;

    #[test]
    fn test_simulation_runs() {
        let strategy = RandomStrategy::new(150, 300);
        let mut sim = Simulation::new(5, NetworkScenario::StableLan, strategy, 50);

        let stats = sim.run(1000);

        assert!(stats.total_time > 0);
        println!("Stats: {:?}", stats);
    }
}
