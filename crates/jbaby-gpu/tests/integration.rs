//! Integration test for jbaby-gpu's public API.
//!
//! NVML may be unavailable in a CI sandbox, so we accept either a snapshot (whose fields must be
//! self-consistent) or a clean error — never a panic.

#[test]
fn snapshot_is_consistent_or_clean_error() {
    match jbaby_gpu::snapshot(std::process::id()) {
        Ok(snaps) => {
            for s in &snaps {
                assert!(s.total_mem_mb >= s.mem_used_mb, "used must not exceed total");
                assert!(s.mem_free_mb >= 0.0);
                assert!(s.ours_mem_mb >= 0.0);
                if let Some(u) = s.util_pct {
                    assert!(u <= 100, "utilization is a percentage");
                }
                let summed: f64 = s.procs.iter().filter(|p| p.is_ours).map(|p| p.mem_mb).sum();
                assert!((summed - s.ours_mem_mb).abs() < 1.0, "ours_mem_mb == sum of our procs");
            }
        }
        Err(_) => { /* NVML unavailable in this environment: acceptable */ }
    }
}
