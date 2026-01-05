//! Simplified Raft node simulation focused on leader election


/// Node state in Raft
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum NodeState {
    Follower,
    Candidate,
    Leader,
}

/// A simplified Raft node for simulation
#[derive(Debug)]
pub struct RaftNode {
    pub id: usize,
    pub state: NodeState,
    pub current_term: u64,
    pub voted_for: Option<usize>,
    /// Time remaining until election timeout (in simulation ticks)
    pub election_timeout_remaining: u64,
    /// Current election timeout value
    pub election_timeout: u64,
    /// Votes received in current election
    pub votes_received: usize,
    /// Time since becoming leader (for stats)
    pub leader_tenure: u64,
}

impl RaftNode {
    pub fn new(id: usize, initial_timeout: u64) -> Self {
        Self {
            id,
            state: NodeState::Follower,
            current_term: 0,
            voted_for: None,
            election_timeout_remaining: initial_timeout,
            election_timeout: initial_timeout,
            votes_received: 0,
            leader_tenure: 0,
        }
    }

    /// Reset election timeout with new value
    pub fn reset_election_timeout(&mut self, timeout: u64) {
        self.election_timeout = timeout;
        self.election_timeout_remaining = timeout;
    }

    /// Called when receiving heartbeat from leader
    pub fn receive_heartbeat(&mut self, leader_term: u64, timeout: u64) {
        if leader_term >= self.current_term {
            self.current_term = leader_term;
            self.state = NodeState::Follower;
            self.voted_for = None;
            self.reset_election_timeout(timeout);
        }
    }

    /// Called when receiving vote request
    pub fn receive_vote_request(
        &mut self,
        candidate_id: usize,
        candidate_term: u64,
    ) -> bool {
        // If candidate's term is higher, update our term
        if candidate_term > self.current_term {
            self.current_term = candidate_term;
            self.state = NodeState::Follower;
            self.voted_for = None;
        }

        // Grant vote if we haven't voted in this term
        if candidate_term >= self.current_term && self.voted_for.is_none() {
            self.voted_for = Some(candidate_id);
            true
        } else {
            false
        }
    }

    /// Called when receiving vote response
    pub fn receive_vote(&mut self, voter_term: u64, granted: bool) {
        if voter_term > self.current_term {
            self.current_term = voter_term;
            self.state = NodeState::Follower;
            self.voted_for = None;
            return;
        }

        if self.state == NodeState::Candidate && granted {
            self.votes_received += 1;
        }
    }

    /// Check if we have won the election
    pub fn has_won_election(&self, cluster_size: usize) -> bool {
        self.state == NodeState::Candidate && self.votes_received > cluster_size / 2
    }

    /// Become leader
    pub fn become_leader(&mut self) {
        self.state = NodeState::Leader;
        self.leader_tenure = 0;
    }

    /// Start a new election
    pub fn start_election(&mut self, timeout: u64) {
        self.current_term += 1;
        self.state = NodeState::Candidate;
        self.voted_for = Some(self.id);
        self.votes_received = 1; // Vote for self
        self.reset_election_timeout(timeout);
    }

    /// Tick the node (advance time by 1 unit)
    /// Returns true if election timeout fired
    pub fn tick(&mut self) -> bool {
        if self.state == NodeState::Leader {
            self.leader_tenure += 1;
            return false;
        }

        if self.election_timeout_remaining > 0 {
            self.election_timeout_remaining -= 1;
        }

        self.election_timeout_remaining == 0
    }

    pub fn is_leader(&self) -> bool {
        self.state == NodeState::Leader
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_node_election() {
        let mut node = RaftNode::new(0, 100);
        assert_eq!(node.state, NodeState::Follower);

        node.start_election(100);
        assert_eq!(node.state, NodeState::Candidate);
        assert_eq!(node.votes_received, 1);
        assert_eq!(node.current_term, 1);
    }

    #[test]
    fn test_vote_granting() {
        let mut node = RaftNode::new(1, 100);

        // Should grant vote to first candidate
        assert!(node.receive_vote_request(0, 1));
        assert_eq!(node.voted_for, Some(0));

        // Should not grant second vote in same term
        assert!(!node.receive_vote_request(2, 1));
    }
}
