use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Lightweight descriptor tracking connected local browser/CLI/desktop client sessions
/// for TTL eviction and telemetry isolation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClientSessionMeta {
    pub session_id: String,
    pub client_kind: String,
    pub created_ts_sec: u64,
    pub last_active_ts_sec: u64,
    pub requests_served: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SessionRegistrySummary {
    pub active_sessions: usize,
    pub total_requests_served: u64,
    pub expired_evicted: usize,
}

/// Manages local client session lifecycles with deterministic LRU/TTL eviction.
#[derive(Debug, Clone, Default)]
pub struct ClientSessionRegistry {
    max_sessions: usize,
    ttl_sec: u64,
    sessions: HashMap<String, ClientSessionMeta>,
}

impl ClientSessionRegistry {
    pub fn new(max_sessions: usize, ttl_sec: u64) -> Self {
        Self {
            max_sessions: max_sessions.max(4),
            ttl_sec: ttl_sec.max(60),
            sessions: HashMap::new(),
        }
    }

    pub fn touch(
        &mut self,
        session_id: &str,
        client_kind: &str,
        now_ts_sec: u64,
    ) -> &ClientSessionMeta {
        if !self.sessions.contains_key(session_id) && self.sessions.len() >= self.max_sessions {
            if let Some(oldest) = self
                .sessions
                .iter()
                .min_by_key(|(_, v)| v.last_active_ts_sec)
                .map(|(k, _)| k.clone())
            {
                self.sessions.remove(&oldest);
            }
        }
        let entry = self
            .sessions
            .entry(session_id.to_string())
            .or_insert_with(|| ClientSessionMeta {
                session_id: session_id.to_string(),
                client_kind: client_kind.to_string(),
                created_ts_sec: now_ts_sec,
                last_active_ts_sec: now_ts_sec,
                requests_served: 0,
            });
        entry.last_active_ts_sec = now_ts_sec;
        entry.requests_served += 1;
        entry
    }

    pub fn evict_expired(&mut self, now_ts_sec: u64) -> SessionRegistrySummary {
        let before = self.sessions.len();
        let ttl = self.ttl_sec;
        self.sessions
            .retain(|_, v| now_ts_sec.saturating_sub(v.last_active_ts_sec) <= ttl);
        let expired_evicted = before.saturating_sub(self.sessions.len());
        let total_requests_served = self.sessions.values().map(|s| s.requests_served).sum();
        SessionRegistrySummary {
            active_sessions: self.sessions.len(),
            total_requests_served,
            expired_evicted,
        }
    }

    pub fn len(&self) -> usize {
        self.sessions.len()
    }

    pub fn is_empty(&self) -> bool {
        self.sessions.is_empty()
    }
}
