#include "sprobe/format.hpp"

#include <cmath>
#include <cstring>
#include <fstream>

namespace sprobe {

uint32_t crc32_ieee(const uint8_t* data, size_t len) noexcept {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= static_cast<uint32_t>(data[i]);
        for (int b = 0; b < 8; ++b) {
            const uint32_t mask = -(crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

uint16_t fp32_to_fp16(float f) noexcept {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));

    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp  = (x >> 23) & 0xFFu;
    const uint32_t mant = x & 0x007FFFFFu;

    if (exp == 0xFFu) {
        // Inf or NaN
        if (mant == 0) {
            return static_cast<uint16_t>(sign | 0x7C00u);
        }
        return static_cast<uint16_t>(sign | 0x7C00u | (mant >> 13) | 1u);
    }

    int32_t new_exp = static_cast<int32_t>(exp) - 127 + 15;
    if (new_exp >= 31) {
        // Overflow -> Inf
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (new_exp <= 0) {
        if (new_exp < -10) {
            return static_cast<uint16_t>(sign);
        }
        // Subnormal
        const uint32_t full_mant = mant | 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - new_exp);
        uint32_t half_mant = full_mant >> shift;
        const uint32_t rem = full_mant & ((1u << shift) - 1u);
        const uint32_t half_bit = 1u << (shift - 1u);
        if (rem > half_bit || (rem == half_bit && (half_mant & 1u))) {
            ++half_mant;
        }
        return static_cast<uint16_t>(sign | half_mant);
    }

    // Normal number, round-to-nearest-even
    uint32_t half_mant = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_mant & 1u))) {
        ++half_mant;
        if (half_mant == 0x0400u) {
            half_mant = 0;
            ++new_exp;
            if (new_exp >= 31) {
                return static_cast<uint16_t>(sign | 0x7C00u);
            }
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(new_exp) << 10) | half_mant);
}

float fp16_to_fp32(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;

    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            // Normalize subnormal
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            const uint32_t f_exp = (exp + (127 - 15)) << 23;
            out = sign | f_exp | (mant << 13);
        }
    } else if (exp == 0x1Fu) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        const uint32_t f_exp = (exp + (127 - 15)) << 23;
        out = sign | f_exp | (mant << 13);
    }

    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

namespace {

template <typename T>
void append_vec(std::vector<uint8_t>& buf, const std::vector<T>& v) {
    if (v.empty()) return;
    const size_t nbytes = v.size() * sizeof(T);
    const size_t off = buf.size();
    buf.resize(off + nbytes);
    std::memcpy(buf.data() + off, v.data(), nbytes);
}

template <typename T>
bool read_vec(const uint8_t* base, size_t total, size_t& cursor, size_t count, std::vector<T>& out) {
    const size_t nbytes = count * sizeof(T);
    if (cursor + nbytes > total) {
        return false;
    }
    out.resize(count);
    if (nbytes > 0) {
        std::memcpy(out.data(), base + cursor, nbytes);
    }
    cursor += nbytes;
    return true;
}

} // namespace

bool write_sprobe_file(const std::string& path, const SprobeBinary& bin, std::string* err) {
    SprobeHeaderV1 hdr = bin.header;
    std::memcpy(hdr.magic, kMagic, 4);
    hdr.version = kFormatVer;

    const size_t d = hdr.d_model;
    const size_t r = hdr.rank_r;
    if (d == 0) {
        if (err) *err = "Invalid SprobeBinary: d_model == 0";
        return false;
    }
    if (bin.w_lin.size() != d || bin.mu_ben.size() != d) {
        if (err) *err = "Invalid SprobeBinary: w_lin or mu_ben size mismatch with d_model";
        return false;
    }

    const bool has_recal = (hdr.flags & HeaderFlags::HAS_RECAL_SHIFT) != 0;
    const bool has_diag  = (hdr.flags & HeaderFlags::HAS_DIAG_SCALE) != 0;
    const bool has_mahal = (hdr.flags & HeaderFlags::HAS_MAHALANOBIS) != 0 && r > 0;
    const bool u_fp16    = (hdr.flags & HeaderFlags::U_IS_FP16) != 0;

    if (has_recal && bin.delta_mu_q.size() != d) {
        if (err) *err = "Invalid SprobeBinary: delta_mu_q size mismatch";
        return false;
    }
    if (has_diag && bin.inv_std.size() != d) {
        if (err) *err = "Invalid SprobeBinary: inv_std size mismatch";
        return false;
    }
    if (has_mahal) {
        if (bin.woodbury_coef.size() != r) {
            if (err) *err = "Invalid SprobeBinary: woodbury_coef size mismatch";
            return false;
        }
        if (u_fp16 && bin.U_fp16.size() != r * d) {
            if (err) *err = "Invalid SprobeBinary: U_fp16 size mismatch";
            return false;
        }
        if (!u_fp16 && bin.U_fp32.size() != r * d) {
            if (err) *err = "Invalid SprobeBinary: U_fp32 size mismatch";
            return false;
        }
    }

    std::vector<uint8_t> payload;
    payload.reserve(d * sizeof(float) * 4 + r * d * (u_fp16 ? 2 : 4));
    append_vec(payload, bin.w_lin);
    append_vec(payload, bin.mu_ben);
    if (has_recal) append_vec(payload, bin.delta_mu_q);
    if (has_diag)  append_vec(payload, bin.inv_std);
    if (has_mahal) {
        append_vec(payload, bin.woodbury_coef);
        if (u_fp16) {
            append_vec(payload, bin.U_fp16);
        } else {
            append_vec(payload, bin.U_fp32);
        }
    }

    hdr.payload_bytes      = static_cast<uint32_t>(payload.size());
    hdr.payload_crc32      = crc32_ieee(payload.data(), payload.size());
    hdr.json_footer_offset = static_cast<uint32_t>(kHeaderBytes + payload.size());
    hdr.json_footer_len    = static_cast<uint32_t>(bin.json_footer.size());

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
        if (err) *err = "Failed to open output .sprobe file: " + path;
        return false;
    }
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    if (!payload.empty()) {
        ofs.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
    }
    if (!bin.json_footer.empty()) {
        ofs.write(bin.json_footer.data(), static_cast<std::streamsize>(bin.json_footer.size()));
    }
    if (!ofs.good()) {
        if (err) *err = "I/O error writing .sprobe file: " + path;
        return false;
    }
    return true;
}

bool read_sprobe_file(const std::string& path, SprobeBinary& out, std::string* err) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        if (err) *err = "Failed to open .sprobe file: " + path;
        return false;
    }
    const std::streamsize file_size = ifs.tellg();
    if (file_size < static_cast<std::streamsize>(kHeaderBytes)) {
        if (err) *err = "File too small to be a valid .sprobe v1 artifact";
        return false;
    }
    ifs.seekg(0, std::ios::beg);

    SprobeHeaderV1 hdr{};
    ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!ifs.good()) {
        if (err) *err = "Failed to read .sprobe header";
        return false;
    }
    if (std::memcmp(hdr.magic, kMagic, 4) != 0) {
        if (err) *err = "Invalid .sprobe magic (expected SPRB)";
        return false;
    }
    if (hdr.version != kFormatVer) {
        if (err) *err = "Unsupported .sprobe version: " + std::to_string(hdr.version);
        return false;
    }
    if (static_cast<size_t>(file_size) < kHeaderBytes + hdr.payload_bytes) {
        if (err) *err = "Truncated .sprobe payload";
        return false;
    }

    std::vector<uint8_t> payload(hdr.payload_bytes);
    if (hdr.payload_bytes > 0) {
        ifs.read(reinterpret_cast<char*>(payload.data()), static_cast<std::streamsize>(hdr.payload_bytes));
        if (!ifs.good()) {
            if (err) *err = "Failed to read .sprobe payload";
            return false;
        }
    }

    const uint32_t actual_crc = crc32_ieee(payload.data(), payload.size());
    if (actual_crc != hdr.payload_crc32) {
        if (err) *err = "CRC32 mismatch in .sprobe payload";
        return false;
    }

    SprobeBinary res{};
    res.header = hdr;

    const size_t d = hdr.d_model;
    const size_t r = hdr.rank_r;
    const bool has_recal = (hdr.flags & HeaderFlags::HAS_RECAL_SHIFT) != 0;
    const bool has_diag  = (hdr.flags & HeaderFlags::HAS_DIAG_SCALE) != 0;
    const bool has_mahal = (hdr.flags & HeaderFlags::HAS_MAHALANOBIS) != 0 && r > 0;
    const bool u_fp16    = (hdr.flags & HeaderFlags::U_IS_FP16) != 0;

    size_t cursor = 0;
    if (!read_vec(payload.data(), payload.size(), cursor, d, res.w_lin) ||
        !read_vec(payload.data(), payload.size(), cursor, d, res.mu_ben)) {
        if (err) *err = "Truncated w_lin / mu_ben in .sprobe payload";
        return false;
    }
    if (has_recal && !read_vec(payload.data(), payload.size(), cursor, d, res.delta_mu_q)) {
        if (err) *err = "Truncated delta_mu_q in .sprobe payload";
        return false;
    }
    if (has_diag && !read_vec(payload.data(), payload.size(), cursor, d, res.inv_std)) {
        if (err) *err = "Truncated inv_std in .sprobe payload";
        return false;
    }
    if (has_mahal) {
        if (!read_vec(payload.data(), payload.size(), cursor, r, res.woodbury_coef)) {
            if (err) *err = "Truncated woodbury_coef in .sprobe payload";
            return false;
        }
        if (u_fp16) {
            if (!read_vec(payload.data(), payload.size(), cursor, r * d, res.U_fp16)) {
                if (err) *err = "Truncated U_fp16 in .sprobe payload";
                return false;
            }
        } else {
            if (!read_vec(payload.data(), payload.size(), cursor, r * d, res.U_fp32)) {
                if (err) *err = "Truncated U_fp32 in .sprobe payload";
                return false;
            }
        }
    }

    if (cursor != payload.size()) {
        if (err) *err = "Payload byte length mismatch with header flags/dimensions";
        return false;
    }

    if (hdr.json_footer_len > 0) {
        if (static_cast<size_t>(file_size) < static_cast<size_t>(hdr.json_footer_offset) + hdr.json_footer_len) {
            if (err) *err = "Truncated JSON footer in .sprobe file";
            return false;
        }
        ifs.seekg(static_cast<std::streamoff>(hdr.json_footer_offset), std::ios::beg);
        res.json_footer.resize(hdr.json_footer_len);
        ifs.read(res.json_footer.data(), static_cast<std::streamsize>(hdr.json_footer_len));
    }

    out = std::move(res);
    return true;
}

} // namespace sprobe
