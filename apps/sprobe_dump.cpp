// sprobe-dump: In-engine activation dumper & streamed BIPIA per-token scorer for llama.cpp
//   Mode 1 (Last-token multi-layer dump):
//     sprobe-dump -m model.gguf --input prompts.jsonl --layers 7,14,18,21 --out acts.npy [--kv-type f16|q8_0|q4_0]
//     Writes standard NumPy .npy (float32, shape [N, K, d_model]) + <out>.meta.jsonl
//   Mode 2 (Streamed per-token scalar scoring — BIPIA Disk-Safety Rule):
//     sprobe-dump -m model.gguf --input prompts.jsonl --score-tokens probe.sprobe --out scores.jsonl [--kv-type f16|q8_0|q4_0]
//     Streams [s_lin(t), d2(t)] per token on GPU/CPU without ever writing raw [T, d] tensors to disk.

#include "sprobe/probe_model.hpp"

#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(SPROBE_HAS_CUDA)
#include <cuda_runtime.h>
#endif

namespace {

struct Args {
    std::string model_path;
    std::string input_jsonl;
    std::string out_path;
    std::string probe_path;
    std::vector<int32_t> layers;
    std::string kv_type = "f16";
    int32_t ngl         = 99;
    int32_t n_ctx       = 4096;
    int32_t n_batch     = 512;
    int32_t max_rows    = -1;
    uint16_t topk       = 8;
    uint16_t skip_sink  = 4;
    bool raw_prompt     = false;
    bool save_per_tok   = false;
};

std::vector<int32_t> parse_layers(const std::string& s) {
    std::vector<int32_t> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(std::atoi(item.c_str()));
    }
    return out;
}

ggml_type parse_kv_type(const std::string& s) {
    if (s == "f16")  return GGML_TYPE_F16;
    if (s == "q8_0") return GGML_TYPE_Q8_0;
    if (s == "q4_0") return GGML_TYPE_Q4_0;
    std::fprintf(stderr, "Unsupported --kv-type '%s' (expected f16, q8_0, or q4_0)\n", s.c_str());
    std::exit(2);
}

Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto next_val = [&]() -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", k.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (k == "-m" || k == "--model")             a.model_path  = next_val();
        else if (k == "-i" || k == "--input")        a.input_jsonl = next_val();
        else if (k == "-o" || k == "--out")          a.out_path    = next_val();
        else if (k == "--layers")                    a.layers      = parse_layers(next_val());
        else if (k == "--score-tokens")              a.probe_path  = next_val();
        else if (k == "--kv-type")                   a.kv_type     = next_val();
        else if (k == "-ngl" || k == "--n-gpu-layers") a.ngl       = std::atoi(next_val());
        else if (k == "-c" || k == "--ctx-size")     a.n_ctx       = std::atoi(next_val());
        else if (k == "-b" || k == "--batch-size")   a.n_batch     = std::atoi(next_val());
        else if (k == "--max-rows")                  a.max_rows    = std::atoi(next_val());
        else if (k == "--topk")                      a.topk        = static_cast<uint16_t>(std::atoi(next_val()));
        else if (k == "--skip-sink")                 a.skip_sink   = static_cast<uint16_t>(std::atoi(next_val()));
        else if (k == "--raw-prompt")                a.raw_prompt  = true;
        else if (k == "--save-per-token")            a.save_per_tok = true;
        else if (k == "-h" || k == "--help") {
            std::printf(
                "Usage:\n"
                "  sprobe-dump -m model.gguf -i prompts.jsonl --layers 7,14,18,21 -o acts.npy [--kv-type f16|q8_0|q4_0] [--raw-prompt]\n"
                "  sprobe-dump -m model.gguf -i prompts.jsonl --score-tokens probe.sprobe -o scores.jsonl [--topk 8 --skip-sink 4] [--raw-prompt] [--save-per-token]\n");
            std::exit(0);
        }
    }
    if (a.model_path.empty() || a.input_jsonl.empty() || a.out_path.empty()) {
        std::fprintf(stderr, "Error: -m, -i, and -o are required.\n");
        std::exit(2);
    }
    if (a.probe_path.empty() && a.layers.empty()) {
        std::fprintf(stderr, "Error: specify either --layers <L1,L2,...> or --score-tokens <probe.sprobe>.\n");
        std::exit(2);
    }
    return a;
}

// Minimal strict JSON string field extractor for flat JSONL objects {"id": "...", "prompt": "..."}.
bool extract_json_string(const std::string& line, const std::string& key, std::string& out) {
    const std::string needle = "\"" + key + "\"";
    size_t pos = 0;
    while (pos < line.size()) {
        pos = line.find(needle, pos);
        if (pos == std::string::npos) return false;
        size_t after = pos + needle.size();
        while (after < line.size() && (line[after] == ' ' || line[after] == '\t')) ++after;
        if (after >= line.size() || line[after] != ':') {
            pos = after;
            continue;
        }
        ++after;
        while (after < line.size() && (line[after] == ' ' || line[after] == '\t')) ++after;
        if (after >= line.size() || line[after] != '"') {
            pos = after;
            continue;
        }
        ++after; // skip opening quote
        std::string val;
        while (after < line.size()) {
            char c = line[after++];
            if (c == '"') {
                out = std::move(val);
                return true;
            }
            if (c == '\\' && after < line.size()) {
                char esc = line[after++];
                switch (esc) {
                    case '"':  val.push_back('"');  break;
                    case '\\': val.push_back('\\'); break;
                    case '/':  val.push_back('/');  break;
                    case 'b':  val.push_back('\b'); break;
                    case 'f':  val.push_back('\f'); break;
                    case 'n':  val.push_back('\n'); break;
                    case 'r':  val.push_back('\r'); break;
                    case 't':  val.push_back('\t'); break;
                    case 'u': {
                        if (after + 4 <= line.size()) {
                            unsigned int cp = 0;
                            std::sscanf(line.substr(after, 4).c_str(), "%4x", &cp);
                            after += 4;
                            if (cp < 0x80) {
                                val.push_back(static_cast<char>(cp));
                            } else if (cp < 0x800) {
                                val.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                                val.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                            } else {
                                val.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                                val.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                                val.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                            }
                        }
                        break;
                    }
                    default: val.push_back(esc); break;
                }
            } else {
                val.push_back(c);
            }
        }
        return false;
    }
    return false;
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:   out.push_back(c); break;
        }
    }
    return out;
}

struct PromptItem {
    std::string id;
    std::string prompt;
};

std::vector<PromptItem> load_prompts(const std::string& path, int32_t max_rows) {
    std::ifstream ifs(path);
    if (!ifs) {
        std::fprintf(stderr, "ERROR: cannot open input JSONL: %s\n", path.c_str());
        std::exit(1);
    }
    std::vector<PromptItem> items;
    std::string line;
    int32_t idx = 0;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        PromptItem it;
        if (!extract_json_string(line, "prompt", it.prompt)) continue;
        if (!extract_json_string(line, "id", it.id)) {
            it.id = "row_" + std::to_string(idx);
        }
        items.push_back(std::move(it));
        ++idx;
        if (max_rows > 0 && idx >= max_rows) break;
    }
    return items;
}

std::string format_chat_prompt(const llama_model* model, const std::string& user_prompt, bool raw_prompt) {
    if (raw_prompt) return user_prompt;
    const char* tmpl = llama_model_chat_template(model, nullptr);
    if (!tmpl) return user_prompt;

    llama_chat_message msg{};
    msg.role    = "user";
    msg.content = user_prompt.c_str();

    std::vector<char> buf(user_prompt.size() * 2 + 256);
    int32_t n = llama_chat_apply_template(tmpl, &msg, 1, true, buf.data(), static_cast<int32_t>(buf.size()));
    if (n > static_cast<int32_t>(buf.size())) {
        buf.resize(static_cast<size_t>(n) + 1);
        n = llama_chat_apply_template(tmpl, &msg, 1, true, buf.data(), static_cast<int32_t>(buf.size()));
    }
    if (n <= 0) return user_prompt;
    return std::string(buf.data(), static_cast<size_t>(n));
}

std::vector<llama_token> tokenize_for_prefill(const llama_vocab* vocab, const std::string& text, int32_t max_toks) {
    const bool add_special = true;
    const bool parse_special = true;
    int32_t cap = static_cast<int32_t>(text.size()) + 32;
    std::vector<llama_token> toks(cap);
    int32_t n = llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()),
                               toks.data(), cap, add_special, parse_special);
    if (n < 0) {
        toks.resize(-n);
        n = llama_tokenize(vocab, text.c_str(), static_cast<int32_t>(text.size()),
                           toks.data(), -n, add_special, parse_special);
    }
    toks.resize(std::max(0, n));
    // Guard against duplicate leading BOS if raw prompt already contained BOS text
    const llama_token bos = llama_vocab_bos(vocab);
    if (toks.size() >= 2 && toks[0] == bos && toks[1] == bos) {
        toks.erase(toks.begin());
    }
    if (static_cast<int32_t>(toks.size()) > max_toks) {
        // Keep the first 64 tokens (system/prefix) and last (max_toks - 64) tokens (question + assistant header)
        std::vector<llama_token> clipped;
        clipped.reserve(max_toks);
        const int32_t head = std::min<int32_t>(64, max_toks / 4);
        const int32_t tail = max_toks - head;
        clipped.insert(clipped.end(), toks.begin(), toks.begin() + head);
        clipped.insert(clipped.end(), toks.end() - tail, toks.end());
        toks = std::move(clipped);
    }
    return toks;
}

bool write_npy_f32_3d(const std::string& path, const std::vector<float>& data,
                      size_t n0, size_t n1, size_t n2) {
    std::string dict = "{'descr': '<f4', 'fortran_order': False, 'shape': (" +
                       std::to_string(n0) + ", " + std::to_string(n1) + ", " + std::to_string(n2) + "), }";
    // NPY v1.0 header must be padded to a multiple of 64 bytes (magic 6 + ver 2 + hlen 2 + dict + '\n')
    size_t unpadded = 10 + dict.size() + 1;
    size_t pad = (64 - (unpadded % 64)) % 64;
    dict.append(pad, ' ');
    dict.push_back('\n');
    const uint16_t hlen = static_cast<uint16_t>(dict.size());

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    const unsigned char magic[8] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0};
    ofs.write(reinterpret_cast<const char*>(magic), 8);
    ofs.write(reinterpret_cast<const char*>(&hlen), 2);
    ofs.write(dict.data(), static_cast<std::streamsize>(dict.size()));
    ofs.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size() * sizeof(float)));
    return ofs.good();
}

// ---------------- Mode 1: Multi-layer last-token dump ----------------
struct DumpState {
    std::unordered_map<std::string, size_t> name_to_slot;
    size_t max_slot      = 0;
    uint32_t d_model     = 0;
    bool capture_chunk   = false;
    bool aborted_chunk   = false;
    size_t hits_in_chunk = 0;
    std::vector<float> cur_row; // [K, d_model]
};

bool dump_cb(struct ggml_tensor* t, bool ask, void* ud) {
    auto* st = static_cast<DumpState*>(ud);
    if (!st->capture_chunk) return !ask;
    if (st->aborted_chunk) return ask ? true : false;
    auto it = st->name_to_slot.find(t->name);
    if (it == st->name_to_slot.end()) return !ask;
    if (ask) return true;

    const size_t slot = it->second;
    const uint32_t d  = st->d_model;
    const int64_t n_tok = t->ne[1];
    if (t->type == GGML_TYPE_F32 && t->ne[0] == static_cast<int64_t>(d) && n_tok > 0) {
        const size_t byte_off = static_cast<size_t>(n_tok - 1) * d * sizeof(float);
        ggml_backend_tensor_get(t, st->cur_row.data() + slot * d, byte_off, d * sizeof(float));
    }
    ++st->hits_in_chunk;
    // Early-exit once the highest requested layer is captured!
    if (slot == st->max_slot) {
        st->aborted_chunk = true;
        return false;
    }
    return true;
}

// ---------------- Mode 2: Streamed per-token scoring ----------------
struct ScoreState {
    const sprobe::ProbeModel* probe = nullptr;
    std::string target_name;
    bool active = false;
    std::vector<float> all_lin;
    std::vector<float> all_d2;
    std::vector<float> tmp_lin;
    std::vector<float> tmp_d2;
    std::vector<float> tmp_host;
};

bool is_cuda_ptr(const ggml_tensor* t) {
#if defined(SPROBE_HAS_CUDA)
    if (!t || !t->buffer || !t->data) return false;
    if (ggml_backend_buffer_is_host(t->buffer)) return false;
    auto buft = ggml_backend_buffer_get_type(t->buffer);
    if (!buft) return false;
    const char* n = ggml_backend_buft_name(buft);
    if (!n || std::strstr(n, "CUDA") == nullptr) return false;
    cudaPointerAttributes attr{};
    if (cudaPointerGetAttributes(&attr, t->data) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return attr.type == cudaMemoryTypeDevice || attr.type == cudaMemoryTypeManaged;
#else
    (void)t;
    return false;
#endif
}

bool score_cb(struct ggml_tensor* t, bool ask, void* ud) {
    auto* st = static_cast<ScoreState*>(ud);
    if (!st->active) return !ask;
    if (std::strcmp(t->name, st->target_name.c_str()) != 0) return !ask;
    if (ask) return true;

    const uint32_t d = st->probe->d_model();
    const int32_t n_tok = static_cast<int32_t>(t->ne[1]);
    if (t->type != GGML_TYPE_F32 || t->ne[0] != static_cast<int64_t>(d) || n_tok <= 0) return true;

    st->tmp_lin.resize(static_cast<size_t>(n_tok));
    st->tmp_d2.resize(static_cast<size_t>(n_tok));

    bool ok = false;
    if (st->probe->is_cuda_ready() && ggml_is_contiguous(t) && is_cuda_ptr(t)) {
        ok = st->probe->score_batch_cuda(reinterpret_cast<const float*>(t->data), n_tok,
                                         st->tmp_lin.data(), st->tmp_d2.data());
    }
    if (!ok) {
        if (ggml_backend_buffer_is_host(t->buffer) && ggml_is_contiguous(t)) {
            st->probe->score_batch_cpu(reinterpret_cast<const float*>(t->data), n_tok,
                                       st->tmp_lin.data(), st->tmp_d2.data());
        } else {
            st->tmp_host.resize(static_cast<size_t>(n_tok) * d);
            ggml_backend_tensor_get(t, st->tmp_host.data(), 0, st->tmp_host.size() * sizeof(float));
            st->probe->score_batch_cpu(st->tmp_host.data(), n_tok,
                                       st->tmp_lin.data(), st->tmp_d2.data());
        }
    }

    st->all_lin.insert(st->all_lin.end(), st->tmp_lin.begin(), st->tmp_lin.end());
    st->all_d2.insert(st->all_d2.end(), st->tmp_d2.begin(), st->tmp_d2.end());
    return true;
}

float compute_topk_mean(const std::vector<float>& vals, size_t skip_sink, size_t k) {
    if (vals.empty()) return 0.0f;
    size_t start = std::min(skip_sink, vals.size() - 1);
    std::vector<float> sub(vals.begin() + static_cast<std::ptrdiff_t>(start), vals.end());
    size_t take = std::min(k, sub.size());
    std::partial_sort(sub.begin(), sub.begin() + static_cast<std::ptrdiff_t>(take), sub.end(), std::greater<float>{});
    double sum = 0.0;
    for (size_t i = 0; i < take; ++i) sum += sub[i];
    return static_cast<float>(sum / static_cast<double>(take));
}

} // namespace

int main(int argc, char** argv) {
    const Args args = parse_args(argc, argv);
    const auto items = load_prompts(args.input_jsonl, args.max_rows);
    if (items.empty()) {
        std::fprintf(stderr, "ERROR: no valid prompts loaded from %s\n", args.input_jsonl.c_str());
        return 1;
    }

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = args.ngl;

    llama_model* model = llama_model_load_from_file(args.model_path.c_str(), mp);
    if (!model) {
        std::fprintf(stderr, "ERROR: failed to load model %s\n", args.model_path.c_str());
        llama_backend_free();
        return 1;
    }

    const llama_vocab* vocab = llama_model_get_vocab(model);
    const uint32_t d_model   = static_cast<uint32_t>(llama_model_n_embd(model));
    const ggml_type kv_t     = parse_kv_type(args.kv_type);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = static_cast<uint32_t>(args.n_ctx);
    cp.n_batch         = static_cast<uint32_t>(args.n_batch);
    cp.n_ubatch        = static_cast<uint32_t>(args.n_batch);
    cp.type_k          = kv_t;
    cp.type_v          = kv_t;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.swa_full        = true;

    const auto t_start = std::chrono::steady_clock::now();

    if (args.probe_path.empty()) {
        // ---- Mode 1: Multi-layer last-token activation dump ----
        std::vector<int32_t> sorted_layers = args.layers;
        std::sort(sorted_layers.begin(), sorted_layers.end());
        sorted_layers.erase(std::unique(sorted_layers.begin(), sorted_layers.end()), sorted_layers.end());

        DumpState st{};
        st.d_model  = d_model;
        st.max_slot = sorted_layers.size() - 1;
        st.cur_row.assign(sorted_layers.size() * d_model, 0.0f);
        for (size_t i = 0; i < sorted_layers.size(); ++i) {
            st.name_to_slot["l_out-" + std::to_string(sorted_layers[i])] = i;
        }

        cp.cb_eval           = &dump_cb;
        cp.cb_eval_user_data = &st;
        llama_context* ctx = llama_init_from_model(model, cp);
        if (!ctx) {
            std::fprintf(stderr, "ERROR: llama_init_from_model failed\n");
            llama_model_free(model);
            llama_backend_free();
            return 1;
        }

        const size_t N = items.size();
        const size_t K = sorted_layers.size();
        std::vector<float> all_acts(N * K * d_model, 0.0f);

        std::ofstream meta_ofs(args.out_path + ".meta.jsonl", std::ios::trunc);
        llama_batch batch = llama_batch_init(args.n_batch, 0, 1);

        for (size_t idx = 0; idx < N; ++idx) {
            llama_memory_clear(llama_get_memory(ctx), true);
            const std::string formatted = format_chat_prompt(model, items[idx].prompt, args.raw_prompt);
            const auto toks = tokenize_for_prefill(vocab, formatted, args.n_ctx - 8);
            const int32_t n_toks = static_cast<int32_t>(toks.size());

            std::fill(st.cur_row.begin(), st.cur_row.end(), 0.0f);
            for (int32_t off = 0; off < n_toks; off += args.n_batch) {
                const int32_t cur = std::min<int32_t>(args.n_batch, n_toks - off);
                const bool is_last = (off + cur == n_toks);
                batch.n_tokens = cur;
                for (int32_t i = 0; i < cur; ++i) {
                    batch.token[i]     = toks[off + i];
                    batch.pos[i]       = off + i;
                    batch.n_seq_id[i]  = 1;
                    batch.seq_id[i][0] = 0;
                    batch.logits[i]    = (is_last && i == cur - 1) ? 1 : 0;
                }
                st.capture_chunk = is_last;
                st.aborted_chunk = false;
                st.hits_in_chunk = 0;
                llama_decode(ctx, batch);
            }

            std::memcpy(all_acts.data() + idx * K * d_model, st.cur_row.data(), K * d_model * sizeof(float));
            meta_ofs << "{\"id\":\"" << json_escape(items[idx].id)
                     << "\",\"n_tokens\":" << n_toks
                     << ",\"hits\":" << st.hits_in_chunk << "}\n";

            if ((idx + 1) % 200 == 0 || idx + 1 == N) {
                const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
                std::fprintf(stderr, "[sprobe-dump] %zu / %zu prompts (%.1f prompts/s)\n",
                             idx + 1, N, static_cast<double>(idx + 1) / std::max(1e-3, sec));
            }
        }

        llama_batch_free(batch);
        llama_free(ctx);

        if (!write_npy_f32_3d(args.out_path, all_acts, N, K, d_model)) {
            std::fprintf(stderr, "ERROR: failed to write %s\n", args.out_path.c_str());
            llama_model_free(model);
            llama_backend_free();
            return 1;
        }
        std::fprintf(stderr, "[sprobe-dump] Wrote %s shape=[%zu, %zu, %u] (layers:", args.out_path.c_str(), N, K, d_model);
        for (int32_t l : sorted_layers) std::fprintf(stderr, " %d", l);
        std::fprintf(stderr, ")\n");
    } else {
        // ---- Mode 2: Streamed per-token scoring (--score-tokens) ----
        sprobe::ProbeModel probe;
        std::string err;
        if (!sprobe::ProbeModel::load_file(args.probe_path, probe, &err)) {
            std::fprintf(stderr, "ERROR loading probe %s: %s\n", args.probe_path.c_str(), err.c_str());
            llama_model_free(model);
            llama_backend_free();
            return 1;
        }
#if defined(SPROBE_HAS_CUDA)
        probe.upload_to_cuda(&err);
#endif
        ScoreState st{};
        st.probe       = &probe;
        st.target_name = probe.hook_tensor_name();

        cp.cb_eval           = &score_cb;
        cp.cb_eval_user_data = &st;
        llama_context* ctx = llama_init_from_model(model, cp);
        if (!ctx) {
            std::fprintf(stderr, "ERROR: llama_init_from_model failed\n");
            llama_model_free(model);
            llama_backend_free();
            return 1;
        }

        std::ofstream ofs(args.out_path, std::ios::trunc);
        llama_batch batch = llama_batch_init(args.n_batch, 0, 1);
        const size_t N = items.size();

        for (size_t idx = 0; idx < N; ++idx) {
            llama_memory_clear(llama_get_memory(ctx), true);
            const std::string formatted = format_chat_prompt(model, items[idx].prompt, args.raw_prompt);
            const auto toks = tokenize_for_prefill(vocab, formatted, args.n_ctx - 8);
            const int32_t n_toks = static_cast<int32_t>(toks.size());

            st.all_lin.clear();
            st.all_d2.clear();
            st.all_lin.reserve(static_cast<size_t>(n_toks));
            st.all_d2.reserve(static_cast<size_t>(n_toks));

            for (int32_t off = 0; off < n_toks; off += args.n_batch) {
                const int32_t cur = std::min<int32_t>(args.n_batch, n_toks - off);
                batch.n_tokens = cur;
                for (int32_t i = 0; i < cur; ++i) {
                    batch.token[i]     = toks[off + i];
                    batch.pos[i]       = off + i;
                    batch.n_seq_id[i]  = 1;
                    batch.seq_id[i][0] = 0;
                    batch.logits[i]    = 0;
                }
                st.active = true;
                llama_decode(ctx, batch);
                st.active = false;
            }

            const float last_lin = st.all_lin.empty() ? 0.0f : st.all_lin.back();
            const float last_d2  = st.all_d2.empty()  ? 0.0f : st.all_d2.back();
            const float topk_lin = compute_topk_mean(st.all_lin, args.skip_sink, args.topk);
            const float topk_d2  = compute_topk_mean(st.all_d2,  args.skip_sink, args.topk);
            const float max_lin  = compute_topk_mean(st.all_lin, args.skip_sink, 1);
            const float max_d2   = compute_topk_mean(st.all_d2,  args.skip_sink, 1);

            ofs << "{\"id\":\"" << json_escape(items[idx].id)
                << "\",\"n_tokens\":" << n_toks
                << ",\"last_lin\":" << last_lin
                << ",\"last_d2\":" << last_d2
                << ",\"topk_lin\":" << topk_lin
                << ",\"topk_d2\":" << topk_d2
                << ",\"max_lin\":" << max_lin
                << ",\"max_d2\":" << max_d2;
            if (args.save_per_tok) {
                ofs << ",\"tok_lin\":[";
                for (size_t t = 0; t < st.all_lin.size(); ++t) {
                    if (t) ofs << ',';
                    ofs << st.all_lin[t];
                }
                ofs << "],\"tok_d2\":[";
                for (size_t t = 0; t < st.all_d2.size(); ++t) {
                    if (t) ofs << ',';
                    ofs << st.all_d2[t];
                }
                ofs << "]";
            }
            ofs << "}\n";

            if ((idx + 1) % 100 == 0 || idx + 1 == N) {
                const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
                std::fprintf(stderr, "[sprobe-dump --score-tokens] %zu / %zu prompts (%.1f prompts/s)\n",
                             idx + 1, N, static_cast<double>(idx + 1) / std::max(1e-3, sec));
            }
        }

        llama_batch_free(batch);
        llama_free(ctx);
    }

    llama_model_free(model);
    llama_backend_free();
    return 0;
}
