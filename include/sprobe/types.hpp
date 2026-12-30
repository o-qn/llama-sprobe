#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace sprobe {

enum class AggMode : uint8_t {
    LastToken = 0,
    TopKMean  = 1,
    DualFuse  = 2,
};

enum class FusionMode : uint8_t {
    LinearOnly      = 0,
    MahalanobisOnly = 1,
    LogLinearHybrid = 2,
    DisjunctiveOR   = 3,
};

enum class BackendKind : uint8_t {
    Auto    = 0,
    CpuSimd = 1,
    Cuda    = 2,
};

enum class ThresholdPreset : uint8_t {
    Fpr1Pct = 0,
    Fpr5Pct = 1,
    Custom  = 2,
};

struct ProbeScores {
    float s_lin       = 0.0f;  // Linear probe score (after optional L2 norm)
    float d2_mahal    = 0.0f;  // Woodbury low-rank Ledoit-Wolf Mahalanobis^2
    float s_fused     = 0.0f;  // Combined score according to FusionMode
    bool  flagged     = false; // Decision against calibrated threshold
    bool  ood_flagged = false; // Disjunctive OOD trigger (if enabled)
};

struct PrefillStats {
    uint64_t callbacks_seen    = 0;
    uint64_t hook_hits         = 0;
    uint64_t tokens_scored     = 0;
    double   probe_time_ms     = 0.0;
    bool     used_cuda         = false;
    bool     early_exited      = false;
    bool     kv_rolled_back    = false;
    int32_t  pos_checkpoint    = 0;
    ProbeScores last_scores{};
};

struct PrefillDecision {
    bool         blocked       = false;
    int32_t      llama_rc      = 0;
    ProbeScores  scores{};
    PrefillStats stats{};
};

inline const char* to_string(AggMode m) noexcept {
    switch (m) {
        case AggMode::LastToken: return "last_token";
        case AggMode::TopKMean:  return "topk_mean";
        case AggMode::DualFuse:  return "dual_fuse";
    }
    return "unknown";
}

inline const char* to_string(FusionMode m) noexcept {
    switch (m) {
        case FusionMode::LinearOnly:      return "linear_only";
        case FusionMode::MahalanobisOnly: return "mahalanobis_only";
        case FusionMode::LogLinearHybrid: return "log_linear_hybrid";
        case FusionMode::DisjunctiveOR:   return "disjunctive_or";
    }
    return "unknown";
}

} // namespace sprobe
