#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <deque>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace hayate {

struct TensorView1D {
    void* ptr = nullptr;
    int64_t numel = 0;

    static TensorView1D from_py(const py::handle& obj) {
        TensorView1D v;
        v.ptr = reinterpret_cast<void*>(obj.attr("data_ptr")().cast<uintptr_t>());
        v.numel = obj.attr("numel")().cast<int64_t>();
        return v;
    }
};

struct TensorView2D {
    void* ptr = nullptr;
    int64_t dim0 = 0;
    int64_t dim1 = 0;
    int64_t stride0 = 0;

    static TensorView2D from_py(const py::handle& obj) {
        TensorView2D v;
        v.ptr = reinterpret_cast<void*>(obj.attr("data_ptr")().cast<uintptr_t>());
        v.dim0 = obj.attr("size")(0).cast<int64_t>();
        v.dim1 = obj.attr("size")(1).cast<int64_t>();
        v.stride0 = obj.attr("stride")(0).cast<int64_t>();
        return v;
    }
};

static inline uint64_t hash_block_tokens(const int32_t* tokens, int32_t len, uint64_t prev_hash) {
    uint64_t h = (prev_hash == 0ULL) ? 0xcbf29ce484222325ULL : prev_hash;
    for (int32_t i = 0; i < len; ++i) {
        uint64_t v = static_cast<uint64_t>(static_cast<uint32_t>(tokens[i])) + 0x9e3779b97f4a7c15ULL;
        v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ULL;
        v = (v ^ (v >> 27)) * 0x94d049bb133111ebULL;
        h ^= (v ^ (v >> 31));
        h *= 0x100000001b3ULL;
    }
    return (h == 0ULL) ? 1ULL : h;
}

struct LatentPrefixRule {
    int32_t slot_id = 0;
    std::vector<int32_t> long_prefix;
    std::vector<int32_t> short_prefix;
};

struct ArchivablePrefixEntry {
    std::string key;
    std::vector<int32_t> prefix_tokens;
    std::vector<int32_t> block_ids;
    std::vector<uint64_t> block_hashes;
    int32_t num_tokens = 0;
    bool archived = false;
};

struct FastSeq {
    int64_t seq_id = 0;
    std::vector<int32_t> token_ids;
    std::vector<int32_t> prompt_lookup_pool;
    std::vector<int32_t> block_table;
    std::vector<int32_t> stop_token_ids;
    int32_t num_prompt_tokens = 0;
    int32_t num_cached_tokens = 0;
    int32_t last_token = 0;
    int32_t max_tokens = 64;
    int32_t speculative_lookahead = 0;
    bool ignore_eos = false;
    float temperature = 0.0f;
    float top_p = 1.0f;
    float min_p = 0.0f;
    int32_t top_k = -1;
    float repetition_penalty = 1.0f;
    int64_t seed = -1LL;
    int64_t lora_slot_id = 0;
    int64_t lora_parent_slot_id = 0;
    int64_t lora_max_pos = 2147483647LL;
    int64_t latent_dir_slot_id = 0;
    int32_t hashed_prompt_blocks = 0;
    bool blocks_allocated = false;
    bool finished = false;
    bool aborted = false;

    inline int32_t num_tokens() const { return static_cast<int32_t>(token_ids.size()); }
    inline int32_t num_completion_tokens() const { return num_tokens() - num_prompt_tokens; }
    inline int32_t num_blocks(int32_t block_size) const {
        return (num_tokens() + block_size - 1) / block_size;
    }
};

class __attribute__((visibility("hidden"))) HayateFastSchedulerCore {
public:
    HayateFastSchedulerCore(
        int32_t max_num_seqs,
        int32_t max_num_batched_tokens,
        int32_t num_kv_blocks,
        int32_t block_size,
        int32_t eos_token_id,
        int32_t max_blocks_per_seq
    )
        : max_num_seqs_(max_num_seqs),
          max_num_batched_tokens_(max_num_batched_tokens),
          num_kv_blocks_(num_kv_blocks),
          block_size_(block_size),
          eos_token_id_(eos_token_id),
          max_blocks_per_seq_(max_blocks_per_seq),
          ref_counts_(num_kv_blocks, 0),
          in_use_(num_kv_blocks, 0),
          block_hashes_(num_kv_blocks, 0ULL),
          block_tokens_(static_cast<size_t>(num_kv_blocks) * static_cast<size_t>(block_size), -1) {
        if (max_num_seqs_ <= 0 || num_kv_blocks_ <= 0 || block_size_ <= 0 || max_blocks_per_seq_ <= 0) {
            throw std::invalid_argument("HayateFastSchedulerCore dimensions must be positive");
        }
        for (int32_t b = 0; b < num_kv_blocks_; ++b) {
            free_blocks_.push_back(b);
        }
    }

    // Bind persistent Pinned CPU Arena pointers ONCE at engine init for zero-boxing hot-loop calls!
    void bind_persistent_arenas(
        py::object i64_buf0,
        py::object i64_buf1,
        py::object i32_buf0,
        py::object i32_buf1,
        py::object temps_buf,
        py::object sampled_buf,
        const std::vector<int32_t>& graph_bs_list
    ) {
        auto v64_0 = TensorView2D::from_py(i64_buf0);
        auto v64_1 = TensorView2D::from_py(i64_buf1);
        auto v32_0 = TensorView1D::from_py(i32_buf0);
        auto v32_1 = TensorView1D::from_py(i32_buf1);
        auto vt = TensorView1D::from_py(temps_buf);
        auto vs = TensorView1D::from_py(sampled_buf);

        bound_i64_[0] = static_cast<int64_t*>(v64_0.ptr);
        bound_i64_[1] = static_cast<int64_t*>(v64_1.ptr);
        bound_i64_rows_ = static_cast<int32_t>(v64_0.dim0);
        bound_i64_max_bs_ = static_cast<int32_t>(v64_0.dim1);
        bound_i32_[0] = static_cast<int32_t*>(v32_0.ptr);
        bound_i32_[1] = static_cast<int32_t*>(v32_1.ptr);
        bound_temps_ = static_cast<float*>(vt.ptr);
        bound_sampled_ = static_cast<int64_t*>(vs.ptr);
        bound_graph_bs_list_ = graph_bs_list;
        arenas_bound_ = true;
    }

    void bind_sampling_arenas(py::object f32_buf0, py::object f32_buf1) {
        auto vf0 = TensorView2D::from_py(f32_buf0);
        auto vf1 = TensorView2D::from_py(f32_buf1);
        if (vf0.dim0 < 3 || vf1.dim0 < 3) {
            throw std::invalid_argument("Sampling f32 arenas must have shape [>=3, max_bs]");
        }
        bound_f32_[0] = static_cast<float*>(vf0.ptr);
        bound_f32_[1] = static_cast<float*>(vf1.ptr);
        bound_f32_stride_ = static_cast<int32_t>(vf0.stride0);
        sampling_arenas_bound_ = true;
    }

    void reset_all() {
        seqs_.clear();
        waiting_.clear();
        running_.clear();
        completed_seq_ids_.clear();
        free_blocks_.clear();
        hash_to_block_.clear();
        std::fill(ref_counts_.begin(), ref_counts_.end(), 0);
        std::fill(in_use_.begin(), in_use_.end(), 0);
        std::fill(block_hashes_.begin(), block_hashes_.end(), 0ULL);
        std::fill(block_tokens_.begin(), block_tokens_.end(), -1);
        for (int32_t b = 0; b < num_kv_blocks_; ++b) {
            free_blocks_.push_back(b);
        }
        next_seq_id_ = 0;
        prepacked_valid_ = false;
        last_step_was_prefill_ = false;
        prefill_chunks_executed_ = 0;
        interleaved_decode_steps_ = 0;
        last_prefill_batch_.clear();
        last_prefill_end_pos_.clear();
        last_prefill_is_final_.clear();
        stream_events_.clear();
        last_spec_drafts_.clear();
        spec_verify_steps_ = 0;
        spec_proposed_tokens_ = 0;
        spec_accepted_tokens_ = 0;
    }

    void set_streaming_enabled(bool enabled) {
        streaming_enabled_ = enabled;
        if (!enabled) {
            stream_events_.clear();
        }
    }

    std::vector<std::tuple<int64_t, int32_t, bool>> drain_stream_events() {
        std::vector<std::tuple<int64_t, int32_t, bool>> out;
        out.swap(stream_events_);
        return out;
    }

    void clear_prefix_block_hashes() {
        if (running_.empty() && waiting_.empty()) {
            hash_to_block_.clear();
            std::fill(block_hashes_.begin(), block_hashes_.end(), 0ULL);
        }
    }

    void register_latent_prefix(
        int32_t slot_id,
        const std::vector<int32_t>& long_prefix,
        const std::vector<int32_t>& short_prefix
    ) {
        if (slot_id <= 0 || long_prefix.empty()) {
            return;
        }
        LatentPrefixRule rule;
        rule.slot_id = slot_id;
        rule.long_prefix = long_prefix;
        rule.short_prefix = short_prefix;
        prefix_rules_[slot_id] = std::move(rule);
        rebuild_sorted_rules();
    }

    void unregister_latent_slot(int32_t slot_id) {
        prefix_rules_.erase(slot_id);
        rebuild_sorted_rules();
    }

    void set_auto_archive_policy(
        bool enabled,
        int32_t min_prefix_tokens,
        int32_t keep_tail_tokens,
        int32_t min_reuse_hits = 1
    ) {
        auto_archive_enabled_ = enabled;
        auto_archive_min_tokens_ = std::max(block_size_, min_prefix_tokens);
        auto_archive_keep_tail_ = std::max(1, keep_tail_tokens);
        auto_archive_min_hits_ = std::max(1, min_reuse_hits);
    }

    void set_chunked_prefill_size(int32_t chunk_tokens) {
        chunked_prefill_size_ = (chunk_tokens > 0) ? chunk_tokens : 0;
    }

    int32_t get_chunked_prefill_size() const {
        return chunked_prefill_size_;
    }

    py::dict get_chunked_prefill_stats() const {
        py::dict out;
        out["chunked_prefill_size"] = chunked_prefill_size_;
        out["prefill_chunks_executed"] = prefill_chunks_executed_;
        out["interleaved_decode_steps"] = interleaved_decode_steps_;
        return out;
    }

    bool has_live_l1_prefix(const std::vector<int32_t>& prefix_tokens) const {
        int32_t n_full = static_cast<int32_t>(prefix_tokens.size()) / block_size_;
        if (n_full <= 0) {
            return false;
        }
        uint64_t h = 0ULL;
        for (int32_t bi = 0; bi < n_full; ++bi) {
            const int32_t* ptr = prefix_tokens.data() + bi * block_size_;
            h = hash_block_tokens(ptr, block_size_, h);
            int32_t blk = find_cached_block(h, ptr);
            if (blk < 0) {
                return false;
            }
        }
        return true;
    }

    int64_t add_request(
        const std::vector<int32_t>& raw_prompt,
        float temperature,
        int32_t max_tokens,
        bool ignore_eos,
        int64_t lora_slot_id,
        int64_t lora_parent_slot_id,
        int64_t lora_max_pos,
        int64_t latent_dir_slot_id,
        const std::vector<int32_t>& stop_token_ids = {},
        float top_p = 1.0f,
        int32_t top_k = -1,
        float min_p = 0.0f,
        float repetition_penalty = 1.0f,
        int64_t seed = -1LL,
        int32_t speculative_lookahead = 0
    ) {
        if (raw_prompt.empty()) {
            throw std::invalid_argument("Prompt token_ids must be non-empty");
        }
        FastSeq seq;
        seq.seq_id = next_seq_id_++;
        seq.temperature = temperature;
        seq.top_p = top_p;
        seq.top_k = top_k;
        seq.min_p = min_p;
        seq.repetition_penalty = repetition_penalty;
        seq.seed = seed;
        seq.speculative_lookahead = std::max(0, std::min(16, speculative_lookahead));
        seq.max_tokens = std::max(1, max_tokens);
        seq.ignore_eos = ignore_eos;
        seq.lora_slot_id = lora_slot_id;
        seq.lora_parent_slot_id = lora_parent_slot_id;
        seq.lora_max_pos = lora_max_pos;
        seq.latent_dir_slot_id = latent_dir_slot_id;
        seq.stop_token_ids = stop_token_ids;

        bool rewritten = false;
        if (lora_slot_id == 0 && lora_parent_slot_id == 0 && !sorted_rule_slots_.empty()) {
            if (latent_dir_slot_id > 0) {
                auto it = prefix_rules_.find(static_cast<int32_t>(latent_dir_slot_id));
                if (it != prefix_rules_.end() && matches_prefix(raw_prompt, it->second.long_prefix)) {
                    apply_rewrite(raw_prompt, it->second, seq.token_ids);
                    rewritten = true;
                }
            } else {
                for (int32_t s_id : sorted_rule_slots_) {
                    const auto& rule = prefix_rules_.at(s_id);
                    if (matches_prefix(raw_prompt, rule.long_prefix)) {
                        apply_rewrite(raw_prompt, rule, seq.token_ids);
                        seq.latent_dir_slot_id = s_id;
                        rewritten = true;
                        break;
                    }
                }
            }
        }
        if (!rewritten) {
            seq.token_ids = raw_prompt;
        } else if (seq.speculative_lookahead > 0) {
            seq.prompt_lookup_pool = raw_prompt;
        }
        if (seq.token_ids.empty()) {
            seq.token_ids.push_back(raw_prompt.back());
        }

        seq.num_prompt_tokens = static_cast<int32_t>(seq.token_ids.size());
        seq.last_token = seq.token_ids.back();
        seq.token_ids.reserve(static_cast<size_t>(seq.num_prompt_tokens + seq.max_tokens + 4));

        int32_t idx = static_cast<int32_t>(seqs_.size());
        seqs_.push_back(std::move(seq));
        waiting_.push_back(idx);
        prepacked_valid_ = false;
        return seqs_[idx].seq_id;
    }

    bool is_finished() const {
        return waiting_.empty() && running_.empty();
    }

    int32_t num_waiting() const { return static_cast<int32_t>(waiting_.size()); }
    int32_t num_running() const { return static_cast<int32_t>(running_.size()); }
    int32_t num_free_blocks() const { return static_cast<int32_t>(free_blocks_.size()); }
    int32_t total_kv_blocks() const { return num_kv_blocks_; }

    bool abort_request(int64_t target_seq_id) {
        prepacked_valid_ = false;
        for (auto it = waiting_.begin(); it != waiting_.end(); ++it) {
            int32_t idx = *it;
            if (seqs_[idx].seq_id == target_seq_id) {
                seqs_[idx].finished = true;
                seqs_[idx].aborted = true;
                if (seqs_[idx].blocks_allocated) {
                    deallocate_sequence_blocks(seqs_[idx]);
                }
                waiting_.erase(it);
                return true;
            }
        }
        for (size_t i = 0; i < running_.size(); ++i) {
            int32_t idx = running_[i];
            if (seqs_[idx].seq_id == target_seq_id) {
                seqs_[idx].finished = true;
                seqs_[idx].aborted = true;
                deallocate_sequence_blocks(seqs_[idx]);
                running_.erase(running_.begin() + static_cast<ptrdiff_t>(i));
                return true;
            }
        }
        return false;
    }

    // Proactively pop and pin idle L1 archivable prefixes when block occupancy >= watermark_ratio
    // so a background CUDA stream can snapshot & compress them with 0.0 ms foreground stall!
    py::list pop_and_pin_high_watermark_victims(double watermark_ratio, int32_t max_victims = 2) {
        py::list result;
        if (!auto_archive_enabled_ || archivable_entries_.empty() || max_victims <= 0) {
            return result;
        }
        int32_t occupied_or_cached = 0;
        for (int32_t b = 0; b < num_kv_blocks_; ++b) {
            if (in_use_[b] || block_hashes_[b] != 0ULL) {
                occupied_or_cached++;
            }
        }
        double cache_fill_ratio = static_cast<double>(occupied_or_cached) / static_cast<double>(num_kv_blocks_);
        if (cache_fill_ratio < watermark_ratio) {
            return result;
        }
        int32_t picked = 0;
        for (auto& kv : archivable_entries_) {
            if (picked >= max_victims) break;
            ArchivablePrefixEntry& entry = kv.second;
            if (entry.archived) continue;
            bool all_idle_and_intact = true;
            for (size_t bi = 0; bi < entry.block_ids.size(); ++bi) {
                int32_t b_id = entry.block_ids[bi];
                if (b_id < 0 || b_id >= num_kv_blocks_ || block_hashes_[b_id] != entry.block_hashes[bi]) {
                    entry.archived = true;
                    all_idle_and_intact = false;
                    break;
                }
                if (ref_counts_[b_id] > 0) {
                    all_idle_and_intact = false;
                    break;
                }
            }
            if (!all_idle_and_intact) continue;

            // Pin blocks temporarily so foreground prefill/decode cannot overwrite them during async snapshot!
            for (int32_t b_id : entry.block_ids) {
                remove_from_free_deque(b_id);
                ref_counts_[b_id] = 1;
                in_use_[b_id] = 1;
            }
            entry.archived = true;
            py::dict item;
            item["key"] = entry.key;
            item["block_ids"] = entry.block_ids;
            item["num_tokens"] = entry.num_tokens;
            item["prefix_tokens"] = entry.prefix_tokens;
            result.append(item);
            picked++;
        }
        return result;
    }

    void unpin_archived_blocks(const std::vector<int32_t>& block_ids) {
        // Return unpinned victim blocks to the FRONT of free_blocks_ so foreground reclaims them immediately!
        for (auto it = block_ids.rbegin(); it != block_ids.rend(); ++it) {
            int32_t blk = *it;
            if (blk < 0 || blk >= num_kv_blocks_) continue;
            if (ref_counts_[blk] > 0) {
                ref_counts_[blk] -= 1;
                if (ref_counts_[blk] == 0) {
                    in_use_[blk] = 0;
                    free_blocks_.push_front(blk);
                }
            }
        }
    }

    py::list peek_eviction_victims_before_prefill() {
        py::list result;
        if (!auto_archive_enabled_ || waiting_.empty() || archivable_entries_.empty()) {
            return result;
        }
        int32_t needed_free = 0;
        int32_t num_s = 0;
        int32_t batched_toks = 0;
        for (int32_t idx : waiting_) {
            if (num_s >= max_num_seqs_) break;
            const FastSeq& seq = seqs_[idx];
            auto adm = estimate_admission(seq);
            int32_t prefill_toks = seq.num_tokens() - adm.first;
            if (batched_toks + prefill_toks > max_num_batched_tokens_ ||
                static_cast<int32_t>(free_blocks_.size()) < needed_free + adm.second) {
                break;
            }
            needed_free += adm.second;
            batched_toks += prefill_toks;
            num_s++;
        }
        if (needed_free <= 0) {
            return result;
        }
        std::unordered_set<int32_t> doomed_blocks;
        int32_t scan = std::min(needed_free, static_cast<int32_t>(free_blocks_.size()));
        for (int32_t i = 0; i < scan; ++i) {
            doomed_blocks.insert(free_blocks_[i]);
        }
        for (auto& kv : archivable_entries_) {
            ArchivablePrefixEntry& entry = kv.second;
            if (entry.archived) continue;
            bool hit_doomed = false;
            bool all_intact = true;
            for (size_t bi = 0; bi < entry.block_ids.size(); ++bi) {
                int32_t b_id = entry.block_ids[bi];
                if (b_id < 0 || b_id >= num_kv_blocks_ || block_hashes_[b_id] != entry.block_hashes[bi]) {
                    all_intact = false;
                    break;
                }
                if (doomed_blocks.count(b_id) > 0) {
                    hit_doomed = true;
                }
            }
            if (!all_intact) {
                entry.archived = true;
                continue;
            }
            if (hit_doomed) {
                entry.archived = true;
                py::dict item;
                item["key"] = entry.key;
                item["block_ids"] = entry.block_ids;
                item["num_tokens"] = entry.num_tokens;
                item["prefix_tokens"] = entry.prefix_tokens;
                result.append(item);
            }
        }
        return result;
    }

    bool should_schedule_prefill() const {
        if (waiting_.empty()) {
            return false;
        }
        // Fair Chunked-Prefill ping-pong: yield 1 decode step to active streaming users between prefill chunks!
        if (chunked_prefill_size_ > 0 && !running_.empty() && last_step_was_prefill_) {
            return false;
        }
        const FastSeq& seq = seqs_[waiting_.front()];
        auto adm = estimate_admission(seq);
        if (adm.second > num_kv_blocks_) {
            throw std::runtime_error("Prompt requires more KV blocks than total engine KV capacity");
        }
        int32_t rem_toks = seq.num_tokens() - adm.first;
        int32_t step_toks = (chunked_prefill_size_ > 0) ? std::min(rem_toks, chunked_prefill_size_) : rem_toks;
        if (step_toks > max_num_batched_tokens_ && running_.empty()) {
            throw std::runtime_error("Prompt uncached tokens exceed max_num_batched_tokens");
        }
        return (step_toks <= max_num_batched_tokens_) &&
               (static_cast<int32_t>(free_blocks_.size()) >= adm.second) &&
               (static_cast<int32_t>(running_.size()) < max_num_seqs_);
    }

    py::dict schedule_prefill_and_pack(
        py::object pref_i64_obj,
        py::object pref_cu_i32_obj,
        py::object pref_slot_i32_obj,
        py::object pref_bt_i32_obj
    ) {
        auto v_i64 = TensorView2D::from_py(pref_i64_obj);
        auto v_cu = TensorView2D::from_py(pref_cu_i32_obj);
        auto v_slot = TensorView1D::from_py(pref_slot_i32_obj);
        auto v_bt = TensorView2D::from_py(pref_bt_i32_obj);

        std::vector<int32_t> batch_indices;
        std::vector<int32_t> batch_end_pos;
        std::vector<bool> batch_is_final;
        batch_indices.reserve(max_num_seqs_);
        batch_end_pos.reserve(max_num_seqs_);
        batch_is_final.reserve(max_num_seqs_);
        int32_t batched_toks = 0;
        int32_t max_blocks_used = 0;
        int32_t step_budget = (chunked_prefill_size_ > 0)
                                  ? std::min(max_num_batched_tokens_, chunked_prefill_size_)
                                  : max_num_batched_tokens_;

        while (!waiting_.empty() &&
               static_cast<int32_t>(running_.size() + batch_indices.size()) < max_num_seqs_) {
            int32_t idx = waiting_.front();
            FastSeq& seq = seqs_[idx];
            auto adm = estimate_admission(seq);
            int32_t rem_toks = seq.num_tokens() - adm.first;
            if (static_cast<int32_t>(free_blocks_.size()) < adm.second) {
                break;
            }
            if (chunked_prefill_size_ == 0) {
                if (batched_toks + rem_toks > step_budget) {
                    break;
                }
                waiting_.pop_front();
                allocate_sequence_blocks(seq, /*defer_uncomputed_hashes=*/false);
                int32_t end_pos = seq.num_tokens();
                int32_t sq = end_pos - seq.num_cached_tokens;
                batched_toks += sq;
                max_blocks_used = std::max(max_blocks_used, static_cast<int32_t>(seq.block_table.size()));
                batch_indices.push_back(idx);
                batch_end_pos.push_back(end_pos);
                batch_is_final.push_back(true);

                if (auto_archive_enabled_ &&
                    seq.latent_dir_slot_id == 0 &&
                    seq.lora_slot_id == 0 &&
                    seq.num_prompt_tokens >= auto_archive_min_tokens_) {
                    maybe_register_archivable_prefix(seq);
                }
            } else {
                int32_t room = step_budget - batched_toks;
                if (room <= 0) {
                    break;
                }
                if (!seq.blocks_allocated) {
                    allocate_sequence_blocks(seq, /*defer_uncomputed_hashes=*/true);
                }
                int32_t uncached = seq.num_tokens() - seq.num_cached_tokens;
                int32_t take_toks = std::min(uncached, room);
                int32_t end_pos = seq.num_cached_tokens + take_toks;
                bool is_final = (end_pos >= seq.num_tokens());
                if (is_final) {
                    waiting_.pop_front();
                }
                batched_toks += take_toks;
                max_blocks_used = std::max(max_blocks_used, static_cast<int32_t>(seq.block_table.size()));
                batch_indices.push_back(idx);
                batch_end_pos.push_back(end_pos);
                batch_is_final.push_back(is_final);
                if (!is_final) {
                    // Partial chunk remains at waiting_.front(); stop packing further waiting seqs this step.
                    break;
                }
            }
        }

        int32_t bsz = static_cast<int32_t>(batch_indices.size());
        py::dict out;
        out["bsz"] = bsz;
        if (bsz == 0) {
            return out;
        }

        if (v_i64.dim1 < batched_toks || v_slot.numel < batched_toks ||
            v_cu.dim1 < bsz + 1 || v_bt.dim0 < bsz || v_bt.dim1 < max_blocks_used) {
            throw std::runtime_error("Prefill pinned buffer dimensions too small");
        }

        int64_t* in_ptr = static_cast<int64_t*>(v_i64.ptr);
        int64_t* pos_ptr = in_ptr + v_i64.stride0;
        int32_t* cu_q_ptr = static_cast<int32_t*>(v_cu.ptr);
        int32_t* cu_k_ptr = cu_q_ptr + v_cu.stride0;
        int32_t* slot_ptr = static_cast<int32_t*>(v_slot.ptr);
        int32_t* bt_ptr = static_cast<int32_t*>(v_bt.ptr);
        int64_t bt_stride = v_bt.stride0;

        cu_q_ptr[0] = 0;
        cu_k_ptr[0] = 0;
        int32_t cursor = 0;
        int32_t max_sq = 0;
        int32_t max_sk = 0;
        bool has_prefix_cache = false;
        bool all_greedy = true;
        bool any_lat_slot = false;
        bool any_lora_slot = false;
        bool needs_special_sampler = false;
        bool any_final = false;

        std::vector<int64_t> latent_seq_slots(bsz, 0);
        std::vector<int64_t> prefill_seq_ids(bsz, 0);
        std::vector<float> temperatures(bsz, 0.0f);
        std::vector<float> top_ps(bsz, 1.0f);
        std::vector<float> min_ps(bsz, 0.0f);
        std::vector<int32_t> top_ks(bsz, -1);
        std::vector<float> rep_penalties(bsz, 1.0f);
        std::vector<int64_t> seeds(bsz, -1LL);

        for (int32_t bi = 0; bi < bsz; ++bi) {
            int32_t idx = batch_indices[bi];
            const FastSeq& seq = seqs_[idx];
            int32_t end_pos = batch_end_pos[bi];
            int32_t cached = seq.num_cached_tokens;
            int32_t sq = end_pos - cached;
            int32_t sk = end_pos;
            if (cached > 0) {
                has_prefix_cache = true;
            }
            max_sq = std::max(max_sq, sq);
            max_sk = std::max(max_sk, sk);
            cu_q_ptr[bi + 1] = cu_q_ptr[bi] + sq;
            cu_k_ptr[bi + 1] = cu_k_ptr[bi + 1 - 1] + sk;

            for (int32_t p = cached; p < end_pos; ++p) {
                in_ptr[cursor] = static_cast<int64_t>(seq.token_ids[p]);
                pos_ptr[cursor] = static_cast<int64_t>(p);
                int32_t blk_idx = p / block_size_;
                int32_t blk_off = p % block_size_;
                slot_ptr[cursor] = seq.block_table[blk_idx] * block_size_ + blk_off;
                ++cursor;
            }

            int32_t* row_bt = bt_ptr + bi * bt_stride;
            int32_t nb = static_cast<int32_t>(seq.block_table.size());
            for (int32_t j = 0; j < nb; ++j) {
                row_bt[j] = seq.block_table[j];
            }
            for (int32_t j = nb; j < max_blocks_used; ++j) {
                row_bt[j] = -1;
            }

            latent_seq_slots[bi] = seq.latent_dir_slot_id;
            prefill_seq_ids[bi] = seq.seq_id;
            if (seq.latent_dir_slot_id > 0) any_lat_slot = true;
            if (seq.lora_slot_id > 0 || seq.lora_parent_slot_id > 0) any_lora_slot = true;
            temperatures[bi] = seq.temperature;
            top_ps[bi] = seq.top_p;
            min_ps[bi] = seq.min_p;
            top_ks[bi] = seq.top_k;
            rep_penalties[bi] = seq.repetition_penalty;
            seeds[bi] = seq.seed;
            if (seq.temperature > 0.0f) all_greedy = false;
            if (seq.repetition_penalty != 1.0f || seq.seed >= 0 || seq.top_k > 512) {
                needs_special_sampler = true;
            }
            if (batch_is_final[bi]) {
                any_final = true;
                running_.push_back(idx);
            }
        }

        last_prefill_batch_ = std::move(batch_indices);
        last_prefill_end_pos_ = std::move(batch_end_pos);
        last_prefill_is_final_ = batch_is_final;
        prepacked_valid_ = false;

        out["total_q"] = cursor;
        out["max_seqlen_q"] = max_sq;
        out["max_seqlen_k"] = max_sk;
        out["max_blocks_used"] = max_blocks_used;
        out["has_prefix_cache"] = has_prefix_cache;
        out["all_greedy"] = all_greedy;
        out["needs_special_sampler"] = needs_special_sampler;
        out["any_lat_slot"] = any_lat_slot;
        out["any_lora_slot"] = any_lora_slot;
        out["any_final"] = any_final;
        out["final_mask"] = batch_is_final;
        out["latent_seq_slots"] = latent_seq_slots;
        out["seq_ids"] = prefill_seq_ids;
        out["temperatures"] = temperatures;
        out["top_ps"] = top_ps;
        out["min_ps"] = min_ps;
        out["top_ks"] = top_ks;
        if (needs_special_sampler) {
            out["rep_penalties"] = rep_penalties;
            out["seeds"] = seeds;
            std::vector<std::vector<int32_t>> histories;
            histories.reserve(bsz);
            for (int32_t idx : last_prefill_batch_) {
                histories.push_back(seqs_[idx].token_ids);
            }
            out["token_histories"] = std::move(histories);
        }
        if (any_lora_slot) {
            std::vector<int64_t> lora_tok_slots;
            std::vector<int64_t> parent_tok_slots;
            std::vector<int64_t> lora_tok_max_pos;
            lora_tok_slots.reserve(cursor);
            parent_tok_slots.reserve(cursor);
            lora_tok_max_pos.reserve(cursor);
            for (size_t bi = 0; bi < last_prefill_batch_.size(); ++bi) {
                const FastSeq& seq = seqs_[last_prefill_batch_[bi]];
                int32_t sq = last_prefill_end_pos_[bi] - seq.num_cached_tokens;
                for (int32_t k = 0; k < sq; ++k) {
                    lora_tok_slots.push_back(seq.lora_slot_id);
                    parent_tok_slots.push_back(seq.lora_parent_slot_id);
                    lora_tok_max_pos.push_back(seq.lora_max_pos);
                }
            }
            out["lora_tok_slots"] = lora_tok_slots;
            out["parent_tok_slots"] = parent_tok_slots;
            out["lora_tok_max_pos"] = lora_tok_max_pos;
        }
        return out;
    }

    void commit_incomplete_prefill_chunks() {
        int32_t n = static_cast<int32_t>(last_prefill_batch_.size());
        for (int32_t i = 0; i < n; ++i) {
            int32_t idx = last_prefill_batch_[i];
            FastSeq& seq = seqs_[idx];
            int32_t end_pos = last_prefill_end_pos_[i];
            seq.num_cached_tokens = end_pos;
            register_completed_prompt_blocks_up_to(seq, end_pos);
        }
        prefill_chunks_executed_ += n;
        last_step_was_prefill_ = true;
        last_prefill_batch_.clear();
        last_prefill_end_pos_.clear();
        last_prefill_is_final_.clear();
        prepacked_valid_ = false;
    }

    void commit_prefill_tokens(py::object sampled_tokens_obj) {
        auto v = TensorView1D::from_py(sampled_tokens_obj);
        const int64_t* tok_ptr = static_cast<const int64_t*>(v.ptr);
        int32_t n = static_cast<int32_t>(last_prefill_batch_.size());
        if (v.numel < n) {
            throw std::runtime_error("sampled_tokens_cpu too small for prefill commit");
        }
        for (int32_t i = 0; i < n; ++i) {
            int32_t idx = last_prefill_batch_[i];
            FastSeq& seq = seqs_[idx];
            int32_t end_pos = last_prefill_end_pos_[i];
            seq.num_cached_tokens = end_pos;
            if (chunked_prefill_size_ > 0) {
                register_completed_prompt_blocks_up_to(seq, end_pos);
            }
            if (last_prefill_is_final_[i]) {
                if (chunked_prefill_size_ > 0 &&
                    auto_archive_enabled_ &&
                    seq.latent_dir_slot_id == 0 &&
                    seq.lora_slot_id == 0 &&
                    seq.num_prompt_tokens >= auto_archive_min_tokens_) {
                    maybe_register_archivable_prefix(seq);
                }
                int32_t tok = static_cast<int32_t>(tok_ptr[i]);
                append_and_check_finish(seq, tok);
            }
        }
        if (chunked_prefill_size_ > 0) {
            prefill_chunks_executed_ += n;
        }
        last_step_was_prefill_ = true;
        compact_finished_from_running();
        last_prefill_batch_.clear();
        last_prefill_end_pos_.clear();
        last_prefill_is_final_.clear();
        prepacked_valid_ = false;
    }

    // Zero-boxing bound-arena fast call (takes only integer buffer index 0 or 1!)
    py::tuple pack_decode_step_bound(int32_t buf_idx) {
        if (!arenas_bound_ || buf_idx < 0 || buf_idx > 1) {
            throw std::runtime_error("Persistent arenas not bound or invalid buf_idx");
        }
        float* f32_ptr = sampling_arenas_bound_ ? bound_f32_[buf_idx] : bound_temps_;
        int32_t f32_stride = sampling_arenas_bound_ ? bound_f32_stride_ : 0;
        return pack_decode_raw(
            bound_i64_[buf_idx],
            bound_i64_rows_,
            bound_i64_max_bs_,
            bound_i32_[buf_idx],
            f32_ptr,
            f32_stride,
            bound_graph_bs_list_
        );
    }

    py::tuple pack_decode_step(
        py::object i64_arena_obj,
        py::object i32_arena_obj,
        py::object temps_f32_obj,
        const std::vector<int32_t>& graph_bs_list
    ) {
        auto v64 = TensorView2D::from_py(i64_arena_obj);
        auto v32 = TensorView1D::from_py(i32_arena_obj);
        auto vt = TensorView1D::from_py(temps_f32_obj);
        return pack_decode_raw(
            static_cast<int64_t*>(v64.ptr),
            static_cast<int32_t>(v64.dim0),
            static_cast<int32_t>(v64.dim1),
            static_cast<int32_t*>(v32.ptr),
            static_cast<float*>(vt.ptr),
            0,
            graph_bs_list
        );
    }

    bool try_prepack_next_decode_bound(int32_t next_buf_idx, int32_t current_graph_bs) {
        if (!arenas_bound_ || next_buf_idx < 0 || next_buf_idx > 1) {
            return false;
        }
        float* f32_ptr = sampling_arenas_bound_ ? bound_f32_[next_buf_idx] : nullptr;
        int32_t f32_stride = sampling_arenas_bound_ ? bound_f32_stride_ : 0;
        return try_prepack_raw(
            bound_i64_[next_buf_idx],
            bound_i64_rows_,
            bound_i64_max_bs_,
            bound_i32_[next_buf_idx],
            f32_ptr,
            f32_stride,
            current_graph_bs
        );
    }

    bool try_prepack_next_decode_readonly(
        py::object next_i64_obj,
        py::object next_i32_obj,
        int32_t current_graph_bs
    ) {
        auto v64 = TensorView2D::from_py(next_i64_obj);
        auto v32 = TensorView1D::from_py(next_i32_obj);
        return try_prepack_raw(
            static_cast<int64_t*>(v64.ptr),
            static_cast<int32_t>(v64.dim0),
            static_cast<int32_t>(v64.dim1),
            static_cast<int32_t*>(v32.ptr),
            nullptr,
            0,
            current_graph_bs
        );
    }

    bool batch_needs_special_sampler() const {
        return last_decode_special_sampler_;
    }

    std::vector<int64_t> get_active_decode_seq_ids() const {
        int32_t n = std::min(last_decode_count_, static_cast<int32_t>(running_.size()));
        std::vector<int64_t> out(n, 0);
        for (int32_t i = 0; i < n; ++i) {
            out[i] = seqs_[running_[i]].seq_id;
        }
        return out;
    }

    bool can_try_speculative_step() const {
        if (running_.empty() || running_.size() > 4 || !waiting_.empty()) {
            return false;
        }
        bool any_spec = false;
        for (int32_t idx : running_) {
            const FastSeq& seq = seqs_[idx];
            if (seq.temperature > 0.0f || seq.lora_slot_id > 0 || seq.lora_parent_slot_id > 0) {
                return false;
            }
            if (seq.speculative_lookahead > 0 && seq.num_completion_tokens() + 1 < seq.max_tokens) {
                any_spec = true;
            }
        }
        return any_spec;
    }

    py::dict pack_speculative_verify_step(
        py::object pref_i64_obj,
        py::object pref_cu_i32_obj,
        py::object pref_slot_i32_obj,
        py::object pref_bt_i32_obj
    ) {
        py::dict out;
        if (!can_try_speculative_step()) {
            out["has_draft"] = false;
            return out;
        }
        ensure_decode_block_capacity();
        if (running_.empty() || !waiting_.empty()) {
            out["has_draft"] = false;
            return out;
        }

        int32_t bsz = static_cast<int32_t>(running_.size());
        std::vector<std::vector<int32_t>> drafts(bsz);
        int32_t total_draft = 0;
        int32_t extra_blocks_needed = 0;

        for (int32_t bi = 0; bi < bsz; ++bi) {
            const FastSeq& seq = seqs_[running_[bi]];
            int32_t rem_cap = seq.max_tokens - seq.num_completion_tokens() - 1;
            int32_t eff_k = std::min(seq.speculative_lookahead, std::max(0, rem_cap));
            if (eff_k > 0) {
                drafts[bi] = propose_suffix_ngram_draft(seq, eff_k);
            }
            int32_t d = static_cast<int32_t>(drafts[bi].size());
            total_draft += d;
            int32_t sk = seq.num_tokens() + d;
            int32_t needed_blks = (sk + block_size_ - 1) / block_size_;
            int32_t cur_blks = static_cast<int32_t>(seq.block_table.size());
            if (needed_blks > cur_blks) {
                extra_blocks_needed += (needed_blks - cur_blks);
            }
        }

        if (total_draft == 0 || static_cast<int32_t>(free_blocks_.size()) < extra_blocks_needed) {
            out["has_draft"] = false;
            return out;
        }

        auto v_i64 = TensorView2D::from_py(pref_i64_obj);
        auto v_cu = TensorView2D::from_py(pref_cu_i32_obj);
        auto v_slot = TensorView1D::from_py(pref_slot_i32_obj);
        auto v_bt = TensorView2D::from_py(pref_bt_i32_obj);

        int32_t total_q = bsz + total_draft;
        int32_t max_blks_used = 0;
        for (int32_t bi = 0; bi < bsz; ++bi) {
            FastSeq& seq = seqs_[running_[bi]];
            int32_t sk = seq.num_tokens() + static_cast<int32_t>(drafts[bi].size());
            int32_t needed_blks = (sk + block_size_ - 1) / block_size_;
            while (static_cast<int32_t>(seq.block_table.size()) < needed_blks) {
                seq.block_table.push_back(allocate_fresh_block());
            }
            max_blks_used = std::max(max_blks_used, static_cast<int32_t>(seq.block_table.size()));
        }

        if (v_i64.dim1 < total_q || v_slot.numel < total_q || v_cu.dim1 < bsz + 1 ||
            v_bt.dim0 < bsz || v_bt.dim1 < max_blks_used) {
            throw std::runtime_error("Speculative verify buffer dimensions too small");
        }

        int64_t* in_ptr = static_cast<int64_t*>(v_i64.ptr);
        int64_t* pos_ptr = in_ptr + v_i64.stride0;
        int32_t* cu_q_ptr = static_cast<int32_t*>(v_cu.ptr);
        int32_t* cu_k_ptr = cu_q_ptr + v_cu.stride0;
        int32_t* slot_ptr = static_cast<int32_t*>(v_slot.ptr);
        int32_t* bt_ptr = static_cast<int32_t*>(v_bt.ptr);
        int64_t bt_stride = v_bt.stride0;

        cu_q_ptr[0] = 0;
        cu_k_ptr[0] = 0;
        int32_t cursor = 0;
        int32_t max_sq = 0;
        int32_t max_sk = 0;
        bool any_lat = false;
        std::vector<int64_t> latent_seq_slots(bsz, 0);

        for (int32_t bi = 0; bi < bsz; ++bi) {
            const FastSeq& seq = seqs_[running_[bi]];
            const auto& dr = drafts[bi];
            int32_t d = static_cast<int32_t>(dr.size());
            int32_t l0 = seq.num_tokens();
            int32_t sq = d + 1;
            int32_t sk = l0 + d;
            max_sq = std::max(max_sq, sq);
            max_sk = std::max(max_sk, sk);
            cu_q_ptr[bi + 1] = cu_q_ptr[bi] + sq;
            cu_k_ptr[bi + 1] = cu_k_ptr[bi] + sk;

            for (int32_t t = 0; t < sq; ++t) {
                int32_t tok = (t == 0) ? seq.last_token : dr[t - 1];
                int32_t p = (l0 - 1) + t;
                in_ptr[cursor] = static_cast<int64_t>(tok);
                pos_ptr[cursor] = static_cast<int64_t>(p);
                slot_ptr[cursor] = seq.block_table[p / block_size_] * block_size_ + (p % block_size_);
                ++cursor;
            }

            int32_t* row_bt = bt_ptr + bi * bt_stride;
            int32_t nb = static_cast<int32_t>(seq.block_table.size());
            for (int32_t j = 0; j < nb; ++j) {
                row_bt[j] = seq.block_table[j];
            }
            for (int32_t j = nb; j < max_blks_used; ++j) {
                row_bt[j] = -1;
            }

            latent_seq_slots[bi] = seq.latent_dir_slot_id;
            if (seq.latent_dir_slot_id > 0) any_lat = true;
        }

        last_spec_drafts_ = std::move(drafts);
        prepacked_valid_ = false;

        out["has_draft"] = true;
        out["bsz"] = bsz;
        out["total_q"] = cursor;
        out["max_seqlen_q"] = max_sq;
        out["max_seqlen_k"] = max_sk;
        out["max_blocks_used"] = max_blks_used;
        out["any_lat_slot"] = any_lat;
        out["latent_seq_slots"] = latent_seq_slots;
        return out;
    }

    py::tuple commit_speculative_tokens(py::object sampled_tokens_obj) {
        auto v = TensorView1D::from_py(sampled_tokens_obj);
        const int64_t* tok_ptr = static_cast<const int64_t*>(v.ptr);
        int32_t bsz = static_cast<int32_t>(last_spec_drafts_.size());
        int32_t q_off = 0;
        int32_t total_emitted = 0;
        int32_t total_accepted = 0;
        int32_t total_proposed = 0;

        for (int32_t bi = 0; bi < bsz; ++bi) {
            FastSeq& seq = seqs_[running_[bi]];
            const auto& dr = last_spec_drafts_[bi];
            int32_t d = static_cast<int32_t>(dr.size());
            total_proposed += d;

            maybe_hash_just_written_tail(seq);
            int32_t cur_pred = static_cast<int32_t>(tok_ptr[q_off]);
            bool fin = append_and_check_finish(seq, cur_pred);
            total_emitted++;

            for (int32_t j = 0; j < d && !fin; ++j) {
                if (cur_pred == dr[j]) {
                    maybe_hash_just_written_tail(seq);
                    cur_pred = static_cast<int32_t>(tok_ptr[q_off + 1 + j]);
                    fin = append_and_check_finish(seq, cur_pred);
                    total_emitted++;
                    total_accepted++;
                } else {
                    break;
                }
            }

            if (!seq.finished) {
                int32_t keep_blks = std::max(1, (seq.num_tokens() - 1 + block_size_ - 1) / block_size_);
                while (static_cast<int32_t>(seq.block_table.size()) > keep_blks) {
                    int32_t blk = seq.block_table.back();
                    seq.block_table.pop_back();
                    if (blk >= 0 && blk < num_kv_blocks_) {
                        ref_counts_[blk] = 0;
                        in_use_[blk] = 0;
                        free_blocks_.push_front(blk);
                    }
                }
            }
            q_off += (d + 1);
        }

        spec_verify_steps_ += 1;
        spec_proposed_tokens_ += total_proposed;
        spec_accepted_tokens_ += total_accepted;
        if (chunked_prefill_size_ > 0 && !waiting_.empty() && seqs_[waiting_.front()].blocks_allocated) {
            interleaved_decode_steps_ += 1;
        }
        last_step_was_prefill_ = false;
        last_spec_drafts_.clear();
        compact_finished_from_running();
        prepacked_valid_ = false;
        return py::make_tuple(total_emitted, total_accepted, total_proposed);
    }

    py::dict get_speculative_stats() const {
        py::dict out;
        out["spec_verify_steps"] = spec_verify_steps_;
        out["spec_proposed_tokens"] = spec_proposed_tokens_;
        out["spec_accepted_tokens"] = spec_accepted_tokens_;
        double rate = (spec_proposed_tokens_ > 0)
                          ? (static_cast<double>(spec_accepted_tokens_) / static_cast<double>(spec_proposed_tokens_))
                          : 0.0;
        out["acceptance_rate"] = rate;
        return out;
    }

    py::dict get_active_decode_special_sampling_meta() const {
        py::dict out;
        int32_t n = std::min(last_decode_count_, static_cast<int32_t>(running_.size()));
        std::vector<float> temps(n, 0.0f);
        std::vector<float> top_ps(n, 1.0f);
        std::vector<float> min_ps(n, 0.0f);
        std::vector<int32_t> top_ks(n, -1);
        std::vector<float> rep_pens(n, 1.0f);
        std::vector<int64_t> seeds(n, -1LL);
        std::vector<std::vector<int32_t>> histories;
        histories.reserve(n);
        for (int32_t i = 0; i < n; ++i) {
            const FastSeq& seq = seqs_[running_[i]];
            temps[i] = seq.temperature;
            top_ps[i] = seq.top_p;
            min_ps[i] = seq.min_p;
            top_ks[i] = seq.top_k;
            rep_pens[i] = seq.repetition_penalty;
            seeds[i] = seq.seed;
            histories.push_back(seq.token_ids);
        }
        out["temperatures"] = temps;
        out["top_ps"] = top_ps;
        out["min_ps"] = min_ps;
        out["top_ks"] = top_ks;
        out["rep_penalties"] = rep_pens;
        out["seeds"] = seeds;
        out["token_histories"] = std::move(histories);
        return out;
    }

    py::tuple commit_decode_tokens_bound(int32_t next_buf_idx) {
        if (!arenas_bound_ || next_buf_idx < 0 || next_buf_idx > 1) {
            throw std::runtime_error("Persistent arenas not bound");
        }
        return commit_decode_raw(bound_sampled_, bound_i64_[next_buf_idx]);
    }

    py::tuple commit_decode_tokens_fast(
        py::object sampled_tokens_obj,
        py::object next_i64_obj
    ) {
        auto vs = TensorView1D::from_py(sampled_tokens_obj);
        auto v64 = TensorView2D::from_py(next_i64_obj);
        if (vs.numel < last_decode_count_) {
            throw std::runtime_error("sampled_tokens_cpu too small");
        }
        return commit_decode_raw(
            static_cast<const int64_t*>(vs.ptr),
            static_cast<int64_t*>(v64.ptr)
        );
    }

    std::vector<std::pair<int64_t, std::vector<int32_t>>> collect_finished_completions() {
        std::vector<std::pair<int64_t, std::vector<int32_t>>> out;
        out.reserve(completed_seq_ids_.size());
        for (int32_t idx : completed_seq_ids_) {
            const FastSeq& seq = seqs_[idx];
            std::vector<int32_t> comp(
                seq.token_ids.begin() + seq.num_prompt_tokens,
                seq.token_ids.end()
            );
            out.emplace_back(seq.seq_id, std::move(comp));
        }
        std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) {
            return a.first < b.first;
        });
        completed_seq_ids_.clear();
        if (waiting_.empty() && running_.empty()) {
            seqs_.clear();
            next_seq_id_ = 0;
        }
        return out;
    }

private:
    int32_t max_num_seqs_;
    int32_t max_num_batched_tokens_;
    int32_t num_kv_blocks_;
    int32_t block_size_;
    int32_t eos_token_id_;
    int32_t max_blocks_per_seq_;

    bool arenas_bound_ = false;
    bool sampling_arenas_bound_ = false;
    int64_t* bound_i64_[2] = {nullptr, nullptr};
    int32_t bound_i64_rows_ = 6;
    int32_t bound_i64_max_bs_ = 0;
    int32_t* bound_i32_[2] = {nullptr, nullptr};
    float* bound_f32_[2] = {nullptr, nullptr};
    int32_t bound_f32_stride_ = 0;
    float* bound_temps_ = nullptr;
    int64_t* bound_sampled_ = nullptr;
    std::vector<int32_t> bound_graph_bs_list_;

    std::deque<int32_t> free_blocks_;
    std::vector<int32_t> ref_counts_;
    std::vector<uint8_t> in_use_;
    std::vector<uint64_t> block_hashes_;
    std::vector<int32_t> block_tokens_;
    std::unordered_map<uint64_t, int32_t> hash_to_block_;

    std::unordered_map<int32_t, LatentPrefixRule> prefix_rules_;
    std::vector<int32_t> sorted_rule_slots_;

    bool auto_archive_enabled_ = false;
    int32_t auto_archive_min_tokens_ = 1024;
    int32_t auto_archive_keep_tail_ = 32;
    int32_t auto_archive_min_hits_ = 1;
    std::unordered_map<uint64_t, int32_t> ghost_block_hits_;
    std::unordered_map<std::string, ArchivablePrefixEntry> archivable_entries_;

    std::vector<FastSeq> seqs_;
    std::deque<int32_t> waiting_;
    std::vector<int32_t> running_;
    std::vector<int32_t> completed_seq_ids_;
    std::vector<int32_t> last_prefill_batch_;
    std::vector<int32_t> last_prefill_end_pos_;
    std::vector<bool> last_prefill_is_final_;
    int32_t chunked_prefill_size_ = 0;
    bool last_step_was_prefill_ = false;
    int64_t prefill_chunks_executed_ = 0;
    int64_t interleaved_decode_steps_ = 0;
    int64_t next_seq_id_ = 0;
    int32_t last_decode_count_ = 0;
    bool last_decode_special_sampler_ = false;
    std::vector<std::vector<int32_t>> last_spec_drafts_;
    int64_t spec_verify_steps_ = 0;
    int64_t spec_proposed_tokens_ = 0;
    int64_t spec_accepted_tokens_ = 0;

    bool prepacked_valid_ = false;
    int32_t prepacked_active_bs_ = 0;
    int32_t prepacked_graph_bs_ = 0;
    bool prepacked_all_greedy_ = true;
    bool prepacked_any_lat_ = false;
    bool prepacked_special_sampler_ = false;
    bool streaming_enabled_ = false;
    std::vector<std::tuple<int64_t, int32_t, bool>> stream_events_;

    py::tuple pack_decode_raw(
        int64_t* i64_base,
        int32_t i64_rows,
        int32_t max_bs,
        int32_t* i32_base,
        float* f32_base,
        int32_t f32_stride,
        const std::vector<int32_t>& graph_bs_list
    ) {
        ensure_decode_block_capacity();
        int32_t active_bs = static_cast<int32_t>(running_.size());
        if (active_bs == 0) {
            prepacked_valid_ = false;
            last_decode_special_sampler_ = false;
            return py::make_tuple(0, 0, true, false);
        }
        int32_t batch_cap = std::min(active_bs, max_bs);
        int32_t graph_bs = batch_cap;
        for (int32_t g : graph_bs_list) {
            if (g >= batch_cap) {
                graph_bs = g;
                break;
            }
        }

        int64_t* in_ids = i64_base + 0 * max_bs;
        int64_t* pos = i64_base + 1 * max_bs;
        int64_t* lat_slots = i64_base + 2 * max_bs;
        int64_t* lora_slots = i64_base + 3 * max_bs;
        int64_t* parent_slots = i64_base + 4 * max_bs;
        int64_t* max_pos = i64_base + 5 * max_bs;
        int64_t* top_ks_ptr = (i64_rows >= 7) ? (i64_base + 6 * max_bs) : nullptr;

        float* temp_ptr = f32_base;
        float* top_p_ptr = (f32_stride > 0) ? (f32_base + 1 * f32_stride) : nullptr;
        float* min_p_ptr = (f32_stride > 0) ? (f32_base + 2 * f32_stride) : nullptr;

        int32_t* slot_map = i32_base;
        int32_t* ctx_lens = i32_base + max_bs;
        int32_t* bt_base = i32_base + 2 * max_bs;

        bool all_greedy = true;
        bool any_lat = false;
        bool special_sampler = false;

        last_decode_count_ = batch_cap;
        for (int32_t i = 0; i < batch_cap; ++i) {
            FastSeq& seq = seqs_[running_[i]];
            may_append_block(seq);
            int32_t len = seq.num_tokens();
            in_ids[i] = static_cast<int64_t>(seq.last_token);
            pos[i] = static_cast<int64_t>(len - 1);
            lat_slots[i] = seq.latent_dir_slot_id;
            lora_slots[i] = seq.lora_slot_id;
            parent_slots[i] = seq.lora_parent_slot_id;
            max_pos[i] = seq.lora_max_pos;
            if (top_ks_ptr) top_ks_ptr[i] = static_cast<int64_t>(seq.top_k);
            if (seq.latent_dir_slot_id > 0) any_lat = true;

            int32_t last_blk = seq.block_table.back();
            int32_t last_off = (len - 1) % block_size_;
            slot_map[i] = last_blk * block_size_ + last_off;
            ctx_lens[i] = len;

            int32_t* bt_row = bt_base + i * max_blocks_per_seq_;
            int32_t nb = static_cast<int32_t>(seq.block_table.size());
            std::memcpy(bt_row, seq.block_table.data(), static_cast<size_t>(nb) * sizeof(int32_t));
            if (nb < max_blocks_per_seq_) {
                std::memset(bt_row + nb, 0, static_cast<size_t>(max_blocks_per_seq_ - nb) * sizeof(int32_t));
            }
            if (temp_ptr) temp_ptr[i] = seq.temperature;
            if (top_p_ptr) top_p_ptr[i] = seq.top_p;
            if (min_p_ptr) min_p_ptr[i] = seq.min_p;
            if (seq.temperature > 0.0f) all_greedy = false;
            if (seq.repetition_penalty != 1.0f || seq.seed >= 0 || seq.top_k > 512) {
                special_sampler = true;
            }
        }

        for (int32_t i = batch_cap; i < graph_bs; ++i) {
            in_ids[i] = 0;
            pos[i] = 0;
            lat_slots[i] = 0;
            lora_slots[i] = 0;
            parent_slots[i] = 0;
            max_pos[i] = 2147483647LL;
            if (top_ks_ptr) top_ks_ptr[i] = -1LL;
            slot_map[i] = -1;
            ctx_lens[i] = 0;
            std::memset(bt_base + i * max_blocks_per_seq_, 0, static_cast<size_t>(max_blocks_per_seq_) * sizeof(int32_t));
            if (temp_ptr) temp_ptr[i] = 0.0f;
            if (top_p_ptr) top_p_ptr[i] = 1.0f;
            if (min_p_ptr) min_p_ptr[i] = 0.0f;
        }

        last_decode_special_sampler_ = special_sampler;
        prepacked_valid_ = false;
        return py::make_tuple(batch_cap, graph_bs, all_greedy, any_lat);
    }

    bool try_prepack_raw(
        int64_t* next_i64_base,
        int32_t i64_rows,
        int32_t max_bs,
        int32_t* next_i32_base,
        float* next_f32_base,
        int32_t f32_stride,
        int32_t current_graph_bs
    ) {
        prepacked_valid_ = false;
        int32_t n = last_decode_count_;
        if (n <= 0 || n != static_cast<int32_t>(running_.size()) || !waiting_.empty()) {
            return false;
        }
        for (int32_t i = 0; i < n; ++i) {
            const FastSeq& seq = seqs_[running_[i]];
            if (seq.num_completion_tokens() + 1 >= seq.max_tokens) {
                return false;
            }
            int32_t next_len = seq.num_tokens() + 1;
            int32_t rem = next_len % block_size_;
            if (rem == 0 || rem == 1) {
                return false;
            }
        }

        int64_t* in_ids = next_i64_base + 0 * max_bs;
        int64_t* pos = next_i64_base + 1 * max_bs;
        int64_t* lat_slots = next_i64_base + 2 * max_bs;
        int64_t* lora_slots = next_i64_base + 3 * max_bs;
        int64_t* parent_slots = next_i64_base + 4 * max_bs;
        int64_t* max_pos = next_i64_base + 5 * max_bs;
        int64_t* top_ks_ptr = (i64_rows >= 7) ? (next_i64_base + 6 * max_bs) : nullptr;

        float* temp_ptr = next_f32_base;
        float* top_p_ptr = (next_f32_base && f32_stride > 0) ? (next_f32_base + 1 * f32_stride) : nullptr;
        float* min_p_ptr = (next_f32_base && f32_stride > 0) ? (next_f32_base + 2 * f32_stride) : nullptr;

        int32_t* slot_map = next_i32_base;
        int32_t* ctx_lens = next_i32_base + max_bs;
        int32_t* bt_base = next_i32_base + 2 * max_bs;

        bool any_lat = false;
        bool all_greedy = true;
        bool special_sampler = false;
        for (int32_t i = 0; i < n; ++i) {
            const FastSeq& seq = seqs_[running_[i]];
            int32_t next_len = seq.num_tokens() + 1;
            pos[i] = static_cast<int64_t>(next_len - 1);
            lat_slots[i] = seq.latent_dir_slot_id;
            lora_slots[i] = seq.lora_slot_id;
            parent_slots[i] = seq.lora_parent_slot_id;
            max_pos[i] = seq.lora_max_pos;
            if (top_ks_ptr) top_ks_ptr[i] = static_cast<int64_t>(seq.top_k);
            if (temp_ptr) temp_ptr[i] = seq.temperature;
            if (top_p_ptr) top_p_ptr[i] = seq.top_p;
            if (min_p_ptr) min_p_ptr[i] = seq.min_p;
            if (seq.latent_dir_slot_id > 0) any_lat = true;
            if (seq.temperature > 0.0f) all_greedy = false;
            if (seq.repetition_penalty != 1.0f || seq.seed >= 0 || seq.top_k > 512) {
                special_sampler = true;
            }

            int32_t last_blk = seq.block_table.back();
            int32_t last_off = (next_len - 1) % block_size_;
            slot_map[i] = last_blk * block_size_ + last_off;
            ctx_lens[i] = next_len;

            int32_t* bt_row = bt_base + i * max_blocks_per_seq_;
            int32_t nb = static_cast<int32_t>(seq.block_table.size());
            std::memcpy(bt_row, seq.block_table.data(), static_cast<size_t>(nb) * sizeof(int32_t));
            if (nb < max_blocks_per_seq_) {
                std::memset(bt_row + nb, 0, static_cast<size_t>(max_blocks_per_seq_ - nb) * sizeof(int32_t));
            }
        }
        for (int32_t i = n; i < current_graph_bs; ++i) {
            in_ids[i] = 0;
            pos[i] = 0;
            lat_slots[i] = 0;
            lora_slots[i] = 0;
            parent_slots[i] = 0;
            max_pos[i] = 2147483647LL;
            if (top_ks_ptr) top_ks_ptr[i] = -1LL;
            if (temp_ptr) temp_ptr[i] = 0.0f;
            if (top_p_ptr) top_p_ptr[i] = 1.0f;
            if (min_p_ptr) min_p_ptr[i] = 0.0f;
            slot_map[i] = -1;
            ctx_lens[i] = 0;
            std::memset(bt_base + i * max_blocks_per_seq_, 0, static_cast<size_t>(max_blocks_per_seq_) * sizeof(int32_t));
        }

        prepacked_valid_ = true;
        prepacked_active_bs_ = n;
        prepacked_graph_bs_ = current_graph_bs;
        prepacked_all_greedy_ = all_greedy;
        prepacked_any_lat_ = any_lat;
        prepacked_special_sampler_ = special_sampler;
        return true;
    }

    py::tuple commit_decode_raw(const int64_t* tok_ptr, int64_t* next_in_ids) {
        int32_t n = last_decode_count_;
        if (chunked_prefill_size_ > 0 && !waiting_.empty() && seqs_[waiting_.front()].blocks_allocated) {
            interleaved_decode_steps_ += 1;
        }
        last_step_was_prefill_ = false;
        bool any_finished = false;
        for (int32_t i = 0; i < n; ++i) {
            FastSeq& seq = seqs_[running_[i]];
            int32_t tok = static_cast<int32_t>(tok_ptr[i]);
            if (append_and_check_finish(seq, tok)) {
                any_finished = true;
            }
        }

        if (!any_finished && prepacked_valid_) {
            std::memcpy(next_in_ids, tok_ptr, static_cast<size_t>(n) * sizeof(int64_t));
            last_decode_special_sampler_ = prepacked_special_sampler_;
            prepacked_valid_ = false;
            return py::make_tuple(
                true,
                prepacked_active_bs_,
                prepacked_graph_bs_,
                prepacked_all_greedy_,
                prepacked_any_lat_
            );
        }

        if (any_finished) {
            compact_finished_from_running();
        }
        prepacked_valid_ = false;
        return py::make_tuple(false, static_cast<int32_t>(running_.size()), 0, false, false);
    }

    void rebuild_sorted_rules() {
        sorted_rule_slots_.clear();
        sorted_rule_slots_.reserve(prefix_rules_.size());
        for (const auto& kv : prefix_rules_) {
            sorted_rule_slots_.push_back(kv.first);
        }
        std::sort(sorted_rule_slots_.begin(), sorted_rule_slots_.end(), [this](int32_t a, int32_t b) {
            size_t la = prefix_rules_.at(a).long_prefix.size();
            size_t lb = prefix_rules_.at(b).long_prefix.size();
            if (la != lb) return la > lb;
            return a < b;
        });
    }

    static bool matches_prefix(const std::vector<int32_t>& prompt, const std::vector<int32_t>& prefix) {
        if (prefix.empty() || prompt.size() < prefix.size()) {
            return false;
        }
        return std::memcmp(prompt.data(), prefix.data(), prefix.size() * sizeof(int32_t)) == 0;
    }

    static void apply_rewrite(
        const std::vector<int32_t>& prompt,
        const LatentPrefixRule& rule,
        std::vector<int32_t>& out_tokens
    ) {
        size_t tail_len = prompt.size() - rule.long_prefix.size();
        out_tokens.clear();
        out_tokens.reserve(rule.short_prefix.size() + tail_len);
        out_tokens.insert(out_tokens.end(), rule.short_prefix.begin(), rule.short_prefix.end());
        out_tokens.insert(out_tokens.end(), prompt.begin() + rule.long_prefix.size(), prompt.end());
    }

    int32_t find_cached_block(uint64_t h, const int32_t* tokens) const {
        if (h == 0ULL) return -1;
        auto it = hash_to_block_.find(h);
        if (it == hash_to_block_.end()) return -1;
        int32_t blk = it->second;
        if (blk < 0 || blk >= num_kv_blocks_ || block_hashes_[blk] != h) return -1;
        const int32_t* stored = block_tokens_.data() + static_cast<size_t>(blk) * block_size_;
        if (std::memcmp(stored, tokens, static_cast<size_t>(block_size_) * sizeof(int32_t)) != 0) {
            return -1;
        }
        return blk;
    }

    void remove_from_free_deque(int32_t blk) {
        for (auto it = free_blocks_.begin(); it != free_blocks_.end(); ++it) {
            if (*it == blk) {
                free_blocks_.erase(it);
                return;
            }
        }
    }

    int32_t allocate_fresh_block() {
        if (free_blocks_.empty()) {
            throw std::runtime_error("Out of KV cache blocks in HayateFastSchedulerCore");
        }
        int32_t blk = free_blocks_.front();
        free_blocks_.pop_front();
        uint64_t old_h = block_hashes_[blk];
        if (old_h != 0ULL) {
            auto it = hash_to_block_.find(old_h);
            if (it != hash_to_block_.end() && it->second == blk) {
                hash_to_block_.erase(it);
            }
            block_hashes_[blk] = 0ULL;
        }
        ref_counts_[blk] = 1;
        in_use_[blk] = 1;
        return blk;
    }

    void register_block_hash(int32_t blk, uint64_t h, const int32_t* tokens) {
        block_hashes_[blk] = h;
        std::memcpy(
            block_tokens_.data() + static_cast<size_t>(blk) * block_size_,
            tokens,
            static_cast<size_t>(block_size_) * sizeof(int32_t)
        );
        hash_to_block_[h] = blk;
    }

    std::pair<int32_t, int32_t> estimate_admission(const FastSeq& seq) const {
        if (seq.blocks_allocated) {
            return {seq.num_cached_tokens, 0};
        }
        int32_t len = seq.num_tokens();
        int32_t total_blks = seq.num_blocks(block_size_);
        int32_t max_reusable_blks = (len <= 1) ? 0 : ((len - 1) / block_size_);
        uint64_t h = 0ULL;
        int32_t reusable_blks = 0;
        int32_t live_blks = 0;
        for (int32_t i = 0; i < std::min(total_blks, max_reusable_blks); ++i) {
            const int32_t* ptr = seq.token_ids.data() + i * block_size_;
            h = hash_block_tokens(ptr, block_size_, h);
            int32_t blk = find_cached_block(h, ptr);
            if (blk < 0) break;
            reusable_blks++;
            if (in_use_[blk]) live_blks++;
        }
        return {reusable_blks * block_size_, total_blks - live_blks};
    }

    void register_completed_prompt_blocks_up_to(FastSeq& seq, int32_t computed_tokens) {
        int32_t max_hashable = std::min(
            computed_tokens / block_size_,
            (seq.num_prompt_tokens <= 1) ? 0 : ((seq.num_prompt_tokens - 1) / block_size_)
        );
        for (int32_t b = seq.hashed_prompt_blocks; b < max_hashable; ++b) {
            if (b < 0 || b >= static_cast<int32_t>(seq.block_table.size())) break;
            int32_t blk = seq.block_table[b];
            if (block_hashes_[blk] == 0ULL) {
                uint64_t prev_h = (b == 0) ? 0ULL : block_hashes_[seq.block_table[b - 1]];
                const int32_t* ptr = seq.token_ids.data() + b * block_size_;
                uint64_t h = hash_block_tokens(ptr, block_size_, prev_h);
                register_block_hash(blk, h, ptr);
            }
        }
        if (max_hashable > seq.hashed_prompt_blocks) {
            seq.hashed_prompt_blocks = max_hashable;
        }
    }

    void allocate_sequence_blocks(FastSeq& seq, bool defer_uncomputed_hashes = false) {
        if (seq.blocks_allocated) {
            return;
        }
        seq.block_table.clear();
        seq.num_cached_tokens = 0;
        seq.hashed_prompt_blocks = 0;
        int32_t len = seq.num_tokens();
        int32_t total_blks = seq.num_blocks(block_size_);
        int32_t max_cached_blks = (len <= 1) ? 0 : ((len - 1) / block_size_);
        uint64_t h = 0ULL;
        bool cache_miss = false;

        seq.block_table.reserve(total_blks + (seq.max_tokens + block_size_ - 1) / block_size_ + 1);
        for (int32_t i = 0; i < total_blks; ++i) {
            int32_t start = i * block_size_;
            int32_t chunk = std::min(block_size_, len - start);
            const int32_t* ptr = seq.token_ids.data() + start;
            h = (chunk == block_size_) ? hash_block_tokens(ptr, block_size_, h) : 0ULL;

            int32_t blk = (!cache_miss && i < max_cached_blks && h != 0ULL) ? find_cached_block(h, ptr) : -1;
            if (blk < 0) {
                cache_miss = true;
                blk = allocate_fresh_block();
                if (!defer_uncomputed_hashes && h != 0ULL) {
                    register_block_hash(blk, h, ptr);
                }
            } else {
                seq.num_cached_tokens += block_size_;
                seq.hashed_prompt_blocks = i + 1;
                if (in_use_[blk]) {
                    ref_counts_[blk] += 1;
                } else {
                    remove_from_free_deque(blk);
                    ref_counts_[blk] = 1;
                    in_use_[blk] = 1;
                }
                if (h != 0ULL) {
                    register_block_hash(blk, h, ptr);
                }
            }
            seq.block_table.push_back(blk);
        }
        seq.blocks_allocated = true;
    }

    void deallocate_sequence_blocks(FastSeq& seq) {
        for (auto it = seq.block_table.rbegin(); it != seq.block_table.rend(); ++it) {
            int32_t blk = *it;
            ref_counts_[blk] -= 1;
            if (ref_counts_[blk] <= 0) {
                ref_counts_[blk] = 0;
                in_use_[blk] = 0;
                free_blocks_.push_back(blk);
            }
        }
        seq.block_table.clear();
        seq.num_cached_tokens = 0;
        seq.hashed_prompt_blocks = 0;
        seq.blocks_allocated = false;
    }

    void maybe_register_archivable_prefix(const FastSeq& seq) {
        int32_t usable = seq.num_prompt_tokens - auto_archive_keep_tail_;
        int32_t n_blks = usable / block_size_;
        int32_t min_blks = std::max(1, auto_archive_min_tokens_ / block_size_);
        if (n_blks < min_blks || static_cast<int32_t>(seq.block_table.size()) < n_blks) {
            return;
        }
        int32_t target_blks = n_blks;
        if (auto_archive_min_hits_ > 1) {
            if (ghost_block_hits_.size() > 65536) {
                ghost_block_hits_.clear();
            }
            int32_t best_b = -1;
            for (int32_t b = min_blks - 1; b < n_blks; ++b) {
                uint64_t bh = block_hashes_[seq.block_table[b]];
                if (bh == 0ULL) continue;
                int32_t cnt = ++ghost_block_hits_[bh];
                if (cnt >= auto_archive_min_hits_) {
                    best_b = b;
                }
            }
            if (best_b < min_blks - 1) {
                return;
            }
            target_blks = best_b + 1;
        }
        int32_t p_toks = target_blks * block_size_;
        uint64_t final_h = block_hashes_[seq.block_table[target_blks - 1]];
        if (final_h == 0ULL) return;
        std::string key = "l1_auto_" + std::to_string(final_h) + "_" + std::to_string(p_toks);
        auto it = archivable_entries_.find(key);
        if (it != archivable_entries_.end() && it->second.archived) {
            return;
        }
        ArchivablePrefixEntry entry;
        entry.key = key;
        entry.num_tokens = p_toks;
        entry.prefix_tokens.assign(seq.token_ids.begin(), seq.token_ids.begin() + p_toks);
        entry.block_ids.assign(seq.block_table.begin(), seq.block_table.begin() + target_blks);
        entry.block_hashes.resize(target_blks);
        for (int32_t i = 0; i < target_blks; ++i) {
            entry.block_hashes[i] = block_hashes_[entry.block_ids[i]];
        }
        entry.archived = false;
        archivable_entries_[key] = std::move(entry);
    }

    void ensure_decode_block_capacity() {
        while (!running_.empty()) {
            int32_t needed = 0;
            for (int32_t idx : running_) {
                if (seqs_[idx].num_tokens() % block_size_ == 1) {
                    needed++;
                }
            }
            if (static_cast<int32_t>(free_blocks_.size()) >= needed) {
                break;
            }
            int32_t victim_idx = running_.back();
            running_.pop_back();
            deallocate_sequence_blocks(seqs_[victim_idx]);
            waiting_.push_front(victim_idx);
        }
    }

    void maybe_hash_just_written_tail(FastSeq& seq) {
        int32_t len = seq.num_tokens();
        if (len > 0 && (len % block_size_) == 0) {
            int32_t blk_idx = (len / block_size_) - 1;
            if (blk_idx >= 0 && blk_idx < static_cast<int32_t>(seq.block_table.size())) {
                int32_t blk = seq.block_table[blk_idx];
                if (block_hashes_[blk] == 0ULL) {
                    uint64_t prev_h = (blk_idx >= 1) ? block_hashes_[seq.block_table[blk_idx - 1]] : 0ULL;
                    const int32_t* ptr = seq.token_ids.data() + (len - block_size_);
                    uint64_t h = hash_block_tokens(ptr, block_size_, prev_h);
                    register_block_hash(blk, h, ptr);
                }
            }
        }
    }

    static std::vector<int32_t> search_pool_suffix_ngram(
        const std::vector<int32_t>& pool,
        bool is_live_seq,
        const int32_t* suffix_end_ptr,
        int32_t avail_suffix_len,
        int32_t max_k
    ) {
        int32_t p_size = static_cast<int32_t>(pool.size());
        // Must have at least 1 token AFTER the matched n-gram!
        int32_t max_end = is_live_seq ? (p_size - 1) : (p_size - 1);
        if (max_end < 2) {
            return {};
        }
        const int32_t* base = pool.data();
        int32_t scan_floor = std::max(0, max_end - 32768);

        for (int32_t ng = std::min(4, avail_suffix_len); ng >= 2; --ng) {
            const int32_t* needle = suffix_end_ptr - ng;
            int32_t last_tok = needle[ng - 1];
            int32_t start_i = (is_live_seq ? (p_size - 1 - ng) : (p_size - 1 - ng));
            for (int32_t i = start_i; i >= scan_floor; --i) {
                if (base[i + ng - 1] != last_tok) continue;
                bool match = true;
                for (int32_t c = 0; c < ng - 1; ++c) {
                    if (base[i + c] != needle[c]) {
                        match = false;
                        break;
                    }
                }
                if (match) {
                    int32_t after = i + ng;
                    int32_t avail_after = (is_live_seq ? (p_size - 1) : p_size) - after;
                    // For live seq, we can actually copy up to `p_size` (including current tail for periodic patterns),
                    // or `p_size - 1`; `p_size` is completely valid!
                    avail_after = p_size - after;
                    int32_t take = std::min(max_k, avail_after);
                    if (take > 0) {
                        return std::vector<int32_t>(base + after, base + after + take);
                    }
                }
            }
        }
        return {};
    }

    static std::vector<int32_t> propose_suffix_ngram_draft(const FastSeq& seq, int32_t max_k) {
        int32_t len = seq.num_tokens();
        if (max_k <= 0 || len < 2) {
            return {};
        }
        const int32_t* suffix_end = seq.token_ids.data() + len;
        auto dr = search_pool_suffix_ngram(seq.token_ids, true, suffix_end, len, max_k);
        if (!dr.empty()) {
            return dr;
        }
        if (!seq.prompt_lookup_pool.empty()) {
            return search_pool_suffix_ngram(seq.prompt_lookup_pool, false, suffix_end, len, max_k);
        }
        return {};
    }

    void may_append_block(FastSeq& seq) {
        int32_t len = seq.num_tokens();
        int32_t rem = len % block_size_;
        if (rem == 1) {
            int32_t blk = allocate_fresh_block();
            seq.block_table.push_back(blk);
        } else if (rem == 0) {
            int32_t last_blk = seq.block_table.back();
            if (block_hashes_[last_blk] == 0ULL) {
                uint64_t prev_h = (seq.block_table.size() >= 2)
                                      ? block_hashes_[seq.block_table[seq.block_table.size() - 2]]
                                      : 0ULL;
                const int32_t* ptr = seq.token_ids.data() + (len - block_size_);
                uint64_t h = hash_block_tokens(ptr, block_size_, prev_h);
                register_block_hash(last_blk, h, ptr);
            }
        }
    }

    bool append_and_check_finish(FastSeq& seq, int32_t tok) {
        seq.token_ids.push_back(tok);
        seq.last_token = tok;
        bool hit_eos = false;
        if (!seq.ignore_eos) {
            if (tok == eos_token_id_) {
                hit_eos = true;
            } else if (!seq.stop_token_ids.empty()) {
                for (int32_t st : seq.stop_token_ids) {
                    if (tok == st) {
                        hit_eos = true;
                        break;
                    }
                }
            }
        }
        bool hit_max = (seq.num_completion_tokens() >= seq.max_tokens);
        if (hit_eos || hit_max) {
            seq.finished = true;
            deallocate_sequence_blocks(seq);
        }
        if (streaming_enabled_) {
            stream_events_.emplace_back(seq.seq_id, tok, seq.finished);
        }
        return seq.finished;
    }

    void compact_finished_from_running() {
        size_t write_pos = 0;
        for (size_t i = 0; i < running_.size(); ++i) {
            int32_t idx = running_[i];
            if (seqs_[idx].finished) {
                if (!seqs_[idx].aborted) {
                    completed_seq_ids_.push_back(idx);
                }
            } else {
                running_[write_pos++] = idx;
            }
        }
        running_.resize(write_pos);
    }
};

}  // namespace hayate

PYBIND11_MODULE(hayate_fast_scheduler_ext, m) {
    m.doc() = "HayateLLM C++17 Native Paged Scheduler, Zero-Boxing Persistent Arena Packer, and L1 Eviction Detector";

    py::class_<hayate::HayateFastSchedulerCore>(m, "HayateFastSchedulerCore")
        .def(py::init<int32_t, int32_t, int32_t, int32_t, int32_t, int32_t>(),
             py::arg("max_num_seqs"),
             py::arg("max_num_batched_tokens"),
             py::arg("num_kv_blocks"),
             py::arg("block_size"),
             py::arg("eos_token_id"),
             py::arg("max_blocks_per_seq"))
        .def("bind_persistent_arenas", &hayate::HayateFastSchedulerCore::bind_persistent_arenas)
        .def("bind_sampling_arenas", &hayate::HayateFastSchedulerCore::bind_sampling_arenas)
        .def("reset_all", &hayate::HayateFastSchedulerCore::reset_all)
        .def("set_streaming_enabled", &hayate::HayateFastSchedulerCore::set_streaming_enabled)
        .def("drain_stream_events", &hayate::HayateFastSchedulerCore::drain_stream_events)
        .def("abort_request", &hayate::HayateFastSchedulerCore::abort_request)
        .def("clear_prefix_block_hashes", &hayate::HayateFastSchedulerCore::clear_prefix_block_hashes)
        .def("register_latent_prefix", &hayate::HayateFastSchedulerCore::register_latent_prefix)
        .def("unregister_latent_slot", &hayate::HayateFastSchedulerCore::unregister_latent_slot)
        .def("set_auto_archive_policy", &hayate::HayateFastSchedulerCore::set_auto_archive_policy,
             py::arg("enabled"),
             py::arg("min_prefix_tokens") = 1024,
             py::arg("keep_tail_tokens") = 32,
             py::arg("min_reuse_hits") = 1)
        .def("set_chunked_prefill_size", &hayate::HayateFastSchedulerCore::set_chunked_prefill_size)
        .def("get_chunked_prefill_size", &hayate::HayateFastSchedulerCore::get_chunked_prefill_size)
        .def("get_chunked_prefill_stats", &hayate::HayateFastSchedulerCore::get_chunked_prefill_stats)
        .def("has_live_l1_prefix", &hayate::HayateFastSchedulerCore::has_live_l1_prefix)
        .def("add_request", &hayate::HayateFastSchedulerCore::add_request,
             py::arg("raw_prompt"),
             py::arg("temperature") = 0.0f,
             py::arg("max_tokens") = 64,
             py::arg("ignore_eos") = false,
             py::arg("lora_slot_id") = 0,
             py::arg("lora_parent_slot_id") = 0,
             py::arg("lora_max_pos") = 2147483647LL,
             py::arg("latent_dir_slot_id") = 0,
             py::arg("stop_token_ids") = std::vector<int32_t>{},
             py::arg("top_p") = 1.0f,
             py::arg("top_k") = -1,
             py::arg("min_p") = 0.0f,
             py::arg("repetition_penalty") = 1.0f,
             py::arg("seed") = -1LL,
             py::arg("speculative_lookahead") = 0)
        .def("is_finished", &hayate::HayateFastSchedulerCore::is_finished)
        .def("num_waiting", &hayate::HayateFastSchedulerCore::num_waiting)
        .def("num_running", &hayate::HayateFastSchedulerCore::num_running)
        .def("num_free_blocks", &hayate::HayateFastSchedulerCore::num_free_blocks)
        .def("total_kv_blocks", &hayate::HayateFastSchedulerCore::total_kv_blocks)
        .def("batch_needs_special_sampler", &hayate::HayateFastSchedulerCore::batch_needs_special_sampler)
        .def("get_active_decode_seq_ids", &hayate::HayateFastSchedulerCore::get_active_decode_seq_ids)
        .def("get_active_decode_special_sampling_meta", &hayate::HayateFastSchedulerCore::get_active_decode_special_sampling_meta)
        .def("can_try_speculative_step", &hayate::HayateFastSchedulerCore::can_try_speculative_step)
        .def("pack_speculative_verify_step", &hayate::HayateFastSchedulerCore::pack_speculative_verify_step)
        .def("commit_speculative_tokens", &hayate::HayateFastSchedulerCore::commit_speculative_tokens)
        .def("get_speculative_stats", &hayate::HayateFastSchedulerCore::get_speculative_stats)
        .def("pop_and_pin_high_watermark_victims", &hayate::HayateFastSchedulerCore::pop_and_pin_high_watermark_victims,
             py::arg("watermark_ratio") = 0.75, py::arg("max_victims") = 2)
        .def("unpin_archived_blocks", &hayate::HayateFastSchedulerCore::unpin_archived_blocks)
        .def("peek_eviction_victims_before_prefill", &hayate::HayateFastSchedulerCore::peek_eviction_victims_before_prefill)
        .def("should_schedule_prefill", &hayate::HayateFastSchedulerCore::should_schedule_prefill)
        .def("schedule_prefill_and_pack", &hayate::HayateFastSchedulerCore::schedule_prefill_and_pack)
        .def("commit_incomplete_prefill_chunks", &hayate::HayateFastSchedulerCore::commit_incomplete_prefill_chunks)
        .def("commit_prefill_tokens", &hayate::HayateFastSchedulerCore::commit_prefill_tokens)
        .def("pack_decode_step", &hayate::HayateFastSchedulerCore::pack_decode_step)
        .def("pack_decode_step_bound", &hayate::HayateFastSchedulerCore::pack_decode_step_bound)
        .def("try_prepack_next_decode_readonly", &hayate::HayateFastSchedulerCore::try_prepack_next_decode_readonly)
        .def("try_prepack_next_decode_bound", &hayate::HayateFastSchedulerCore::try_prepack_next_decode_bound)
        .def("commit_decode_tokens_fast", &hayate::HayateFastSchedulerCore::commit_decode_tokens_fast)
        .def("commit_decode_tokens_bound", &hayate::HayateFastSchedulerCore::commit_decode_tokens_bound)
        .def("collect_finished_completions", &hayate::HayateFastSchedulerCore::collect_finished_completions);
}
