use crate::http::ServerState;
use pp_types::LatencyDistribution;
use serde::Serialize;

#[derive(Debug, Serialize)]
pub struct DetailedMetricsPayload {
    pub version_id: u64,
    pub generation_id: u64,
    pub latency_distribution: LatencyDistribution,
    pub kv_stats: pp_neural::KvCacheStats,
    pub cache_telemetry: pp_trie::CacheTelemetry,
    pub privacy_suppressed_predictions: u64,
    pub privacy_blocked_writes: u64,
    pub cancelled_predictions: u64,
}

/// Builds detailed quantile, KV-cache, prediction-cache, and privacy metrics
/// for the `/api/metrics` observability endpoint.
pub fn build_detailed_metrics(st: &ServerState) -> DetailedMetricsPayload {
    let lat = LatencyDistribution::from_samples(&st.engine.telemetry.latencies_us);
    DetailedMetricsPayload {
        version_id: st.engine.buffer.version_id(),
        generation_id: st.engine.buffer.generation_id(),
        latency_distribution: lat,
        kv_stats: st.engine.kv_cache.stats.clone(),
        cache_telemetry: st.engine.pred_cache.telemetry(),
        privacy_suppressed_predictions: st.engine.privacy.suppressed_predictions(),
        privacy_blocked_writes: st.engine.privacy.blocked_writes(),
        cancelled_predictions: st.engine.telemetry.cancelled_predictions,
    }
}
