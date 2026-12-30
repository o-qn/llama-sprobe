#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace sprobe {

inline constexpr char     kMagic[4]    = {'S', 'P', 'R', 'B'};
inline constexpr uint32_t kFormatVer   = 1;
inline constexpr size_t   kHeaderBytes = 256;

namespace HeaderFlags {
    inline constexpr uint32_t L2_NORM_LINEAR  = 1u << 0;
    inline constexpr uint32_t HAS_MAHALANOBIS = 1u << 1;
    inline constexpr uint32_t HAS_RECAL_SHIFT = 1u << 2;
    inline constexpr uint32_t HAS_DIAG_SCALE  = 1u << 3;
    inline constexpr uint32_t U_IS_FP16       = 1u << 4;
} // namespace HeaderFlags

// Exact 256-byte packed little-endian binary header for .sprobe v1 artifacts.
#pragma pack(push, 1)
struct SprobeHeaderV1 {
    char     magic[4];            //   0..3   "SPRB"
    uint32_t version;             //   4..7   1
    uint32_t flags;               //   8..11  HeaderFlags bitmask
    uint32_t d_model;             //  12..15  Hidden dimension d
    uint32_t n_layers;            //  16..19  Total transformer layers
    uint32_t hook_layer;          //  20..23  0-indexed hook layer L*
    uint32_t rank_r;              //  24..27  Woodbury low-rank r (0 if no Mahal)
    uint8_t  default_agg;         //  28      AggMode
    uint8_t  default_fusion;      //  29      FusionMode
    uint16_t default_topk;        //  30..31  Top-K count for TopKMean / DualFuse
    uint16_t skip_sink_tokens;    //  32..33  Initial attention-sink tokens to skip
    uint16_t reserved_u16;        //  34..35  Zero
    char     hook_tensor_name[32];//  36..67  e.g. "l_out-18"
    char     arch_name[32];       //  68..99  e.g. "llama", "qwen3", "mistral3"
    char     weight_quant_tag[16];// 100..115 e.g. "F16", "Q4_K_M", "Q2_K"
    char     kv_quant_tag[8];     // 116..123 e.g. "f16", "q8_0", "q4_0"
    float    b_lin;               // 124..127 Linear probe bias
    float    inv_sigma_perp2;     // 128..131 1 / sigma_perp^2
    float    recal_scale;         // 132..135 Global scalar recalibration multiplier (default 1.0)
    float    eps_norm;            // 136..139 L2 norm epsilon (default 1e-6)
    float    fusion_params[7];    // 140..167 LogLinearHybrid weights/mean/std/bias
    float    thresholds[3];       // 168..179 [tau_1pct, tau_5pct, tau_custom]
    float    ood_thresholds[2];   // 180..187 [ood_tau_1pct, ood_tau_5pct]
    float    dual_fuse_weights[3];// 188..199 [w_last, w_topk, b_dual]
    uint32_t payload_crc32;       // 200..203 CRC32 over binary weight payload
    uint32_t payload_bytes;       // 204..207 Byte length of binary weight payload
    uint32_t json_footer_offset;  // 208..211 Byte offset from start of file
    uint32_t json_footer_len;     // 212..215 Byte length of optional JSON metadata footer
    uint8_t  reserved[40];        // 216..255 Zero-filled for forward compatibility
};
#pragma pack(pop)

static_assert(sizeof(SprobeHeaderV1) == kHeaderBytes, "SprobeHeaderV1 must be exactly 256 bytes");

struct SprobeBinary {
    SprobeHeaderV1       header{};
    std::vector<float>   w_lin;         // [d_model]
    std::vector<float>   mu_ben;        // [d_model]
    std::vector<float>   delta_mu_q;    // [d_model] if HAS_RECAL_SHIFT
    std::vector<float>   inv_std;       // [d_model] if HAS_DIAG_SCALE
    std::vector<float>   woodbury_coef; // [rank_r]: (1/lambda_i - 1/sigma_perp^2)
    std::vector<uint16_t> U_fp16;       // [rank_r * d_model] if U_IS_FP16
    std::vector<float>   U_fp32;        // [rank_r * d_model] if !U_IS_FP16
    std::string          json_footer;
};

uint32_t crc32_ieee(const uint8_t* data, size_t len) noexcept;

// IEEE-754 binary16 <-> binary32 helpers (zero external deps, exact round-to-nearest-even)
uint16_t fp32_to_fp16(float f) noexcept;
float    fp16_to_fp32(uint16_t h) noexcept;

// Serialize / deserialize .sprobe v1 files
bool write_sprobe_file(const std::string& path, const SprobeBinary& bin, std::string* err = nullptr);
bool read_sprobe_file(const std::string& path, SprobeBinary& out, std::string* err = nullptr);

} // namespace sprobe
