from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any
import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _apply_vocab_bitmask_kernel(
        logits_ptr,
        bitmask_table_ptr,
        row_states_ptr,
        VOCAB_SIZE,
        NUM_WORDS,
        LOGITS_STRIDE,
        BLOCK_W: tl.constexpr,
    ):
        """Apply packed int32 token bitmask [num_states, ceil(V/32)] to logits [B, V] in ~8 us."""
        pid_b = tl.program_id(0)
        pid_w = tl.program_id(1)

        st = tl.load(row_states_ptr + pid_b).to(tl.int64)
        if st < 0:
            return

        w_offs = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
        w_mask = w_offs < NUM_WORDS
        words = tl.load(bitmask_table_ptr + st * NUM_WORDS + w_offs, mask=w_mask, other=0).to(tl.int32)

        for bit in tl.static_range(0, 32):
            tok_ids = w_offs * 32 + bit
            v_mask = tok_ids < VOCAB_SIZE
            allowed = ((words >> bit) & 1) != 0
            should_mask = v_mask & (~allowed)
            tl.store(logits_ptr + pid_b * LOGITS_STRIDE + tok_ids, float("-inf"), mask=should_mask)


def apply_packed_vocab_bitmask(
    logits: torch.Tensor,
    bitmask_table: torch.Tensor,
    row_states: torch.Tensor,
) -> torch.Tensor:
    """Mask disallowed vocabulary logits to -inf in-place (skips rows with state < 0)."""
    bsz, vocab_size = logits.shape
    num_words = int(bitmask_table.shape[1])
    if logits.is_cuda and HAS_TRITON:
        blk_w = 128
        grid = (bsz, (num_words + blk_w - 1) // blk_w)
        _apply_vocab_bitmask_kernel[grid](
            logits,
            bitmask_table,
            row_states,
            vocab_size,
            num_words,
            logits.stride(0),
            BLOCK_W=blk_w,
            num_warps=4,
        )
        return logits

    states_cpu = row_states.tolist()
    tok_grid = torch.arange(vocab_size, device=logits.device, dtype=torch.int64)
    w_idx = tok_grid >> 5
    b_shift = (tok_grid & 31).to(torch.int32)
    for b_i, st in enumerate(states_cpu):
        if int(st) < 0:
            continue
        row_words = bitmask_table[int(st)]
        allowed = ((row_words[w_idx] >> b_shift) & 1) != 0
        logits[b_i].masked_fill_(~allowed, float("-inf"))
    return logits


_WS_CHARS = (" ", "\t", "\n", "\r")
_DIGITS_ALL = tuple("0123456789")
_DIGITS_1_9 = tuple("123456789")
_SAFE_STR_CHARS = tuple(chr(c) for c in range(32, 127) if chr(c) not in ('"', "\\"))
_ESC_SECOND_CHARS = ('"', "\\", "/", "b", "f", "n", "r", "t")


class _DFABuilder:
    """Deterministic character-level automaton builder for JSON Schema compilation."""

    def __init__(self) -> None:
        self.transitions: list[dict[str, int]] = []
        self.accepting: set[int] = set()

    def new_state(self) -> int:
        sid = len(self.transitions)
        self.transitions.append({})
        return sid

    def add_edge(self, src: int, ch: str, dst: int) -> None:
        self.transitions[src][ch] = dst

    def add_edges(self, src: int, chars: tuple[str, ...] | list[str], dst: int) -> None:
        d = self.transitions[src]
        for ch in chars:
            d[ch] = dst

    def add_ws_loop(self, sid: int) -> None:
        self.add_edges(sid, _WS_CHARS, sid)

    def compile_literal(self, start: int, text: str) -> int:
        cur = start
        for ch in text:
            nxt = self.new_state()
            self.add_edge(cur, ch, nxt)
            cur = nxt
        return cur

    def compile_string_value(self, start: int) -> int:
        """Match standard JSON string literal starting at `start` (optional leading ws allowed on `start`)."""
        body = self.new_state()
        esc = self.new_state()
        end = self.new_state()
        self.add_edge(start, '"', body)
        self.add_edges(body, _SAFE_STR_CHARS, body)
        # Also allow UTF-8 multibyte / non-ASCII codepoints inside strings
        self.transitions[body]["__NON_ASCII__"] = body
        self.add_edge(body, "\\", esc)
        self.add_edges(esc, _ESC_SECOND_CHARS, body)
        self.add_edge(body, '"', end)
        return end

    def compile_boolean_value(self, start: int) -> int:
        end = self.new_state()
        t1 = self.compile_literal(start, "tru")
        self.add_edge(t1, "e", end)
        f1 = self.compile_literal(start, "fals")
        self.add_edge(f1, "e", end)
        return end

    def compile_null_value(self, start: int) -> int:
        end = self.new_state()
        n1 = self.compile_literal(start, "nul")
        self.add_edge(n1, "l", end)
        return end

    def compile_integer_value(self, start: int, *, post_delims: tuple[str, ...]) -> dict[str, int]:
        """Compile `-?(0|[1-9][0-9]*)` followed by optional whitespace and one of `post_delims`!
        Returning `{delim: next_state}` resolves self-loop lookahead deterministically in pure DFA!"""
        neg = self.new_state()
        zero_done = self.new_state()
        int_loop = self.new_state()
        ws_after = self.new_state()
        self.add_ws_loop(ws_after)

        self.add_edge(start, "-", neg)
        self.add_edge(start, "0", zero_done)
        self.add_edges(start, _DIGITS_1_9, int_loop)

        self.add_edge(neg, "0", zero_done)
        self.add_edges(neg, _DIGITS_1_9, int_loop)
        self.add_edges(int_loop, _DIGITS_ALL, int_loop)

        self.add_edges(zero_done, _WS_CHARS, ws_after)
        self.add_edges(int_loop, _WS_CHARS, ws_after)

        delim_targets: dict[str, int] = {}
        for dl in post_delims:
            dst = self.new_state()
            self.add_edge(zero_done, dl, dst)
            self.add_edge(int_loop, dl, dst)
            self.add_edge(ws_after, dl, dst)
            delim_targets[dl] = dst
        return delim_targets

    def compile_number_value(self, start: int, *, post_delims: tuple[str, ...]) -> dict[str, int]:
        """Compile `-?(0|[1-9][0-9]*)(\\.[0-9]+)?` followed by optional whitespace and one of `post_delims`."""
        neg = self.new_state()
        zero_done = self.new_state()
        int_loop = self.new_state()
        dot = self.new_state()
        frac_loop = self.new_state()
        ws_after = self.new_state()
        self.add_ws_loop(ws_after)

        self.add_edge(start, "-", neg)
        self.add_edge(start, "0", zero_done)
        self.add_edges(start, _DIGITS_1_9, int_loop)

        self.add_edge(neg, "0", zero_done)
        self.add_edges(neg, _DIGITS_1_9, int_loop)
        self.add_edges(int_loop, _DIGITS_ALL, int_loop)

        self.add_edge(zero_done, ".", dot)
        self.add_edge(int_loop, ".", dot)
        self.add_edges(dot, _DIGITS_ALL, frac_loop)
        self.add_edges(frac_loop, _DIGITS_ALL, frac_loop)

        for st in (zero_done, int_loop, frac_loop):
            self.add_edges(st, _WS_CHARS, ws_after)

        delim_targets: dict[str, int] = {}
        for dl in post_delims:
            dst = self.new_state()
            for st in (zero_done, int_loop, frac_loop, ws_after):
                self.add_edge(st, dl, dst)
            delim_targets[dl] = dst
        return delim_targets

    def compile_enum_value(self, start: int, values: list[Any], *, post_delims: tuple[str, ...]) -> dict[str, int]:
        """Build deterministic prefix-shared trie for enum literals + post_delims."""
        serialized = [json.dumps(v, ensure_ascii=False) for v in values]
        ws_after = self.new_state()
        self.add_ws_loop(ws_after)
        delim_targets = {dl: self.new_state() for dl in post_delims}
        for dl, dst in delim_targets.items():
            self.add_edge(ws_after, dl, dst)

        for lit in serialized:
            cur = start
            for ch in lit:
                nxt = self.transitions[cur].get(ch)
                if nxt is None or nxt == cur:
                    nxt = self.new_state()
                    self.add_edge(cur, ch, nxt)
                cur = nxt
            self.add_edges(cur, _WS_CHARS, ws_after)
            for dl, dst in delim_targets.items():
                self.add_edge(cur, dl, dst)
        return delim_targets

    def compile_value_with_delims(
        self,
        start: int,
        sub_schema: dict[str, Any],
        *,
        post_delims: tuple[str, ...],
    ) -> dict[str, int]:
        self.add_ws_loop(start)
        if "enum" in sub_schema and sub_schema["enum"]:
            return self.compile_enum_value(start, list(sub_schema["enum"]), post_delims=post_delims)

        val_type = str(sub_schema.get("type", "string")).lower()
        if val_type == "integer":
            return self.compile_integer_value(start, post_delims=post_delims)
        if val_type == "number":
            return self.compile_number_value(start, post_delims=post_delims)

        if val_type == "boolean":
            val_end = self.compile_boolean_value(start)
        elif val_type == "null":
            val_end = self.compile_null_value(start)
        elif val_type == "object":
            val_end = self.compile_object(start, sub_schema)
        elif val_type == "array":
            val_end = self.compile_array(start, sub_schema)
        else:
            val_end = self.compile_string_value(start)

        self.add_ws_loop(val_end)
        delim_targets: dict[str, int] = {}
        for dl in post_delims:
            dst = self.new_state()
            self.add_edge(val_end, dl, dst)
            delim_targets[dl] = dst
        return delim_targets

    def compile_array(self, start: int, arr_schema: dict[str, Any]) -> int:
        self.add_ws_loop(start)
        after_open = self.new_state()
        self.add_edge(start, "[", after_open)
        self.add_ws_loop(after_open)

        arr_end = self.new_state()
        min_items = int(arr_schema.get("minItems", 0))
        if min_items <= 0:
            # Empty array `[]` allowed unless item also starts with `]` (never in JSON)
            self.add_edge(after_open, "]", arr_end)

        item_schema = arr_schema.get("items", {"type": "string"})
        loop_item_start = after_open if min_items <= 0 else after_open
        delims = self.compile_value_with_delims(loop_item_start, item_schema, post_delims=(",", "]"))
        comma_state = delims[","]
        close_state = delims["]"]

        # Route `]` to `arr_end` by merging `close_state -> arr_end`
        for trans in self.transitions:
            for k, v in list(trans.items()):
                if v == close_state:
                    trans[k] = arr_end

        # Loop `,` back into a dedicated non-empty item state so `[1,]` trailing comma is strictly forbidden!
        next_item = self.new_state()
        for trans in self.transitions:
            for k, v in list(trans.items()):
                if v == comma_state:
                    trans[k] = next_item
        next_delims = self.compile_value_with_delims(next_item, item_schema, post_delims=(",", "]"))
        c2 = next_delims[","]
        cl2 = next_delims["]"]
        for trans in self.transitions:
            for k, v in list(trans.items()):
                if v == c2:
                    trans[k] = next_item
                elif v == cl2:
                    trans[k] = arr_end
        return arr_end

    def compile_object(self, start: int, obj_schema: dict[str, Any]) -> int:
        self.add_ws_loop(start)
        props: dict[str, Any] = obj_schema.get("properties") or {}
        if not props:
            s_open = self.new_state()
            s_end = self.new_state()
            self.add_edge(start, "{", s_open)
            self.add_ws_loop(s_open)
            self.add_edge(s_open, "}", s_end)
            return s_end

        prop_items = list(props.items())
        cur_after_delim = self.new_state()
        self.add_edge(start, "{", cur_after_delim)

        obj_end = self.new_state()
        for idx, (prop_name, prop_schema) in enumerate(prop_items):
            is_last = idx == len(prop_items) - 1
            self.add_ws_loop(cur_after_delim)
            key_lit = json.dumps(str(prop_name), ensure_ascii=False)
            after_key = self.compile_literal(cur_after_delim, key_lit)
            self.add_ws_loop(after_key)
            val_start = self.new_state()
            self.add_edge(after_key, ":", val_start)

            needed_delim = ("}",) if is_last else (",",)
            d_map = self.compile_value_with_delims(val_start, prop_schema, post_delims=needed_delim)
            if is_last:
                cl = d_map["}"]
                for trans in self.transitions:
                    for k, v in list(trans.items()):
                        if v == cl:
                            trans[k] = obj_end
            else:
                cur_after_delim = d_map[","]

        return obj_end

    def compile_freeform_json_object(self, start: int, *, depth: int = 2) -> int:
        """Compile arbitrary-key JSON object `{ (string : any_json_val (, string : any_json_val)*)? }`."""
        self.add_ws_loop(start)
        after_open = self.new_state()
        obj_end = self.new_state()
        self.add_edge(start, "{", after_open)
        self.add_ws_loop(after_open)
        self.add_edge(after_open, "}", obj_end)

        def _compile_pair_into(entry_s: int) -> tuple[int, int]:
            after_k = self.compile_string_value(entry_s)
            self.add_ws_loop(after_k)
            val_s = self.new_state()
            self.add_edge(after_k, ":", val_s)
            d_targets = self.compile_any_json_value_with_delims(val_s, post_delims=(",", "}"), depth=depth)
            return d_targets[","], d_targets["}"]

        c1, cl1 = _compile_pair_into(after_open)
        next_pair = self.new_state()
        self.add_ws_loop(next_pair)
        c2, cl2 = _compile_pair_into(next_pair)
        for trans in self.transitions:
            for k, v in list(trans.items()):
                if v in (cl1, cl2):
                    trans[k] = obj_end
                elif v in (c1, c2):
                    trans[k] = next_pair
        return obj_end

    def compile_any_json_value_with_delims(
        self,
        start: int,
        *,
        post_delims: tuple[str, ...],
        depth: int = 2,
    ) -> dict[str, int]:
        self.add_ws_loop(start)
        num_d = self.compile_number_value(start, post_delims=post_delims)
        str_end = self.compile_string_value(start)
        bool_end = self.compile_boolean_value(start)
        null_end = self.compile_null_value(start)
        ends = [str_end, bool_end, null_end]
        if depth > 0:
            sub_obj_s = self.new_state()
            # Merge start's `{` edge into sub_obj_s
            nested_end = self.compile_freeform_json_object(start, depth=depth - 1)
            _ = sub_obj_s
            ends.append(nested_end)

            # Array of primitives/objects
            arr_open = self.new_state()
            arr_end = self.new_state()
            self.add_edge(start, "[", arr_open)
            self.add_ws_loop(arr_open)
            self.add_edge(arr_open, "]", arr_end)
            ad1 = self.compile_any_json_value_with_delims(arr_open, post_delims=(",", "]"), depth=depth - 1)
            arr_next = self.new_state()
            self.add_ws_loop(arr_next)
            ad2 = self.compile_any_json_value_with_delims(arr_next, post_delims=(",", "]"), depth=depth - 1)
            for trans in self.transitions:
                for k, v in list(trans.items()):
                    if v in (ad1["]"], ad2["]"]):
                        trans[k] = arr_end
                    elif v in (ad1[","], ad2[","]):
                        trans[k] = arr_next
            ends.append(arr_end)

        for e_s in ends:
            self.add_ws_loop(e_s)
            for dl, dst in num_d.items():
                self.add_edge(e_s, dl, dst)
        return num_d


def _advance_dfa(transitions: list[dict[str, int]], state: int, text: str) -> int:
    cur = state
    for ch in text:
        tmap = transitions[cur]
        nxt = tmap.get(ch)
        if nxt is None and ord(ch) >= 128:
            nxt = tmap.get("__NON_ASCII__")
        if nxt is None:
            return -1
        cur = nxt
    return cur


class _VocabCharTrie:
    """Reusable vocabulary character trie per tokenizer (~150K tokens built once, queried in microseconds)."""

    def __init__(self, tok_strings: list[str], eos_ids: list[int], vocab_size: int) -> None:
        self.vocab_size = int(vocab_size)
        self.num_words = (self.vocab_size + 31) // 32
        self.num_bytes = self.num_words * 4
        self.tok_strings = tok_strings
        self.eos_ids = [int(e) for e in eos_ids if 0 <= int(e) < self.vocab_size]

        self.children: list[dict[str, int]] = [{}]
        self.non_ascii_children: list[list[tuple[str, int]]] = [[]]
        self.token_ids_at_node: list[list[int]] = [[]]

        pure_bytes = bytearray(self.num_bytes)
        for tid, s in enumerate(tok_strings):
            if not s:
                continue
            is_pure_str = True
            for ch in s:
                oc = ord(ch)
                if ch in ('"', "\\") or oc < 32:
                    is_pure_str = False
                    break
            if is_pure_str:
                pure_bytes[tid >> 3] |= 1 << (tid & 7)

            node = 0
            for ch in s:
                nxt = self.children[node].get(ch)
                if nxt is None:
                    nxt = len(self.children)
                    self.children.append({})
                    self.non_ascii_children.append([])
                    self.token_ids_at_node.append([])
                    self.children[node][ch] = nxt
                    if ord(ch) >= 128:
                        self.non_ascii_children[node].append((ch, nxt))
                node = nxt
            self.token_ids_at_node[node].append(tid)

        self.pure_string_interior_bytes = bytes(pure_bytes)


def _extract_vocab_strings(tokenizer, vocab_size: int) -> _VocabCharTrie:
    cached = getattr(tokenizer, "_hayate_vocab_char_trie", None)
    if cached is not None and cached.vocab_size == int(vocab_size):
        return cached

    tok_strs = [""] * int(vocab_size)
    special_ids = set(getattr(tokenizer, "all_special_ids", ()) or ())

    # Fast batch decode in chunks if supported, otherwise individual decode
    batch_size = 4096
    for start in range(0, int(vocab_size), batch_size):
        end = min(int(vocab_size), start + batch_size)
        ids_chunk = [[tid] for tid in range(start, end)]
        if hasattr(tokenizer, "batch_decode"):
            decoded = tokenizer.batch_decode(ids_chunk, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        else:
            decoded = [tokenizer.decode(x) for x in ids_chunk]
        for off, s in enumerate(decoded):
            tid = start + off
            if tid in special_ids:
                tok_strs[tid] = ""
            else:
                tok_strs[tid] = s

    eos_list: list[int] = []
    raw_eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(raw_eos, int):
        eos_list.append(raw_eos)
    elif isinstance(raw_eos, (list, tuple)):
        eos_list.extend(int(x) for x in raw_eos)

    trie = _VocabCharTrie(tok_strs, eos_list, int(vocab_size))
    try:
        setattr(tokenizer, "_hayate_vocab_char_trie", trie)
    except Exception:
        pass
    return trie


@dataclass
class CompiledJSONSchemaFSM:
    schema_hash: str
    transitions: list[dict[str, int]]
    accepting_states: frozenset[int]
    tok_strings: list[str]
    bitmask_table_cpu: torch.Tensor
    _gpu_cache: dict[torch.device, torch.Tensor]

    def get_gpu_table(self, device: torch.device) -> torch.Tensor:
        if device.type != "cuda":
            return self.bitmask_table_cpu
        tbl = self._gpu_cache.get(device)
        if tbl is None:
            tbl = self.bitmask_table_cpu.to(device=device, non_blocking=True)
            self._gpu_cache[device] = tbl
        return tbl

    def advance_token(self, state: int, token_id: int) -> int:
        if state < 0:
            return -1
        if state in self.accepting_states:
            t_str = self.tok_strings[token_id] if 0 <= token_id < len(self.tok_strings) else ""
            if not t_str:
                return -1
        t_str = self.tok_strings[token_id] if 0 <= token_id < len(self.tok_strings) else ""
        if not t_str:
            return -1
        return _advance_dfa(self.transitions, state, t_str)


_COMPILED_FSM_CACHE: dict[tuple[int, int, str], CompiledJSONSchemaFSM] = {}


def compile_json_schema_fsm(
    schema: dict[str, Any],
    tokenizer,
    vocab_size: int,
    *,
    extra_eos_ids: list[int] | tuple[int, ...] = (),
) -> CompiledJSONSchemaFSM:
    """Compile a JSON Schema into a minimal character DFA + packed `[num_states, ceil(V/32)]` int32 bitmask table."""
    canon = json.dumps(schema, sort_keys=True, ensure_ascii=True)
    s_hash = hashlib.sha256(canon.encode("utf-8")).hexdigest()[:16]
    cache_key = (id(tokenizer), int(vocab_size), s_hash)
    cached = _COMPILED_FSM_CACHE.get(cache_key)
    if cached is not None:
        return cached

    builder = _DFABuilder()
    root_dfa = builder.new_state()
    end_dfa = builder.compile_object(root_dfa, schema)
    builder.add_ws_loop(end_dfa)
    builder.accepting.add(end_dfa)

    trie = _extract_vocab_strings(tokenizer, int(vocab_size))
    num_states = len(builder.transitions)
    n_bytes = trie.num_bytes
    flat_buf = bytearray(num_states * n_bytes)

    all_eos = set(trie.eos_ids) | {int(e) for e in extra_eos_ids if 0 <= int(e) < int(vocab_size)}

    for dfa_s in range(num_states):
        row_off = dfa_s * n_bytes
        tmap_root = builder.transitions[dfa_s]
        if "__NON_ASCII__" in tmap_root and tmap_root.get("a") == dfa_s:
            flat_buf[row_off : row_off + n_bytes] = trie.pure_string_interior_bytes

        # Intersect Vocabulary Trie with DFA transitions starting at `dfa_s`
        stack: list[tuple[int, int]] = [(0, dfa_s)]
        while stack:
            t_node, cur_d = stack.pop()
            d_edges = builder.transitions[cur_d]
            t_edges = trie.children[t_node]
            non_ascii_dst = d_edges.get("__NON_ASCII__")

            if non_ascii_dst is None and len(d_edges) < len(t_edges):
                for ch, nxt_d in d_edges.items():
                    nxt_t = t_edges.get(ch)
                    if nxt_t is not None:
                        for tid in trie.token_ids_at_node[nxt_t]:
                            flat_buf[row_off + (tid >> 3)] |= 1 << (tid & 7)
                        if trie.children[nxt_t]:
                            stack.append((nxt_t, nxt_d))
            else:
                for ch, nxt_t in t_edges.items():
                    nxt_d = d_edges.get(ch)
                    if nxt_d is None and non_ascii_dst is not None and ord(ch) >= 128:
                        nxt_d = non_ascii_dst
                    if nxt_d is not None:
                        for tid in trie.token_ids_at_node[nxt_t]:
                            flat_buf[row_off + (tid >> 3)] |= 1 << (tid & 7)
                        if trie.children[nxt_t]:
                            stack.append((nxt_t, nxt_d))

        if dfa_s in builder.accepting:
            for eid in all_eos:
                flat_buf[row_off + (eid >> 3)] |= 1 << (eid & 7)

    # Note: little-endian 4 bytes -> int32 maps byte `(tid >> 3)` bit `(tid & 7)` to word `(tid >> 5)` bit `(tid & 31)`!
    table = torch.frombuffer(flat_buf, dtype=torch.uint8).clone().view(torch.int32).view(num_states, trie.num_words)

    compiled = CompiledJSONSchemaFSM(
        schema_hash=s_hash,
        transitions=builder.transitions,
        accepting_states=frozenset(builder.accepting),
        tok_strings=trie.tok_strings,
        bitmask_table_cpu=table,
        _gpu_cache={},
    )
    _COMPILED_FSM_CACHE[cache_key] = compiled
    return compiled


def compile_response_format_fsm(
    response_format: dict[str, Any],
    tokenizer,
    vocab_size: int,
    *,
    extra_eos_ids: list[int] | tuple[int, ...] = (),
) -> CompiledJSONSchemaFSM | None:
    """Compile an OpenAI-compatible `response_format` (`json_schema` or `json_object`) into a `CompiledJSONSchemaFSM`."""
    if not response_format or not isinstance(response_format, dict):
        return None
    rf_type = str(response_format.get("type", "text")).lower()
    if rf_type == "text":
        return None
    if rf_type == "json_schema":
        js_spec = response_format.get("json_schema") or {}
        schema = js_spec.get("schema", js_spec) if isinstance(js_spec, dict) else {}
        if isinstance(schema, dict) and schema.get("properties"):
            return compile_json_schema_fsm(schema, tokenizer, vocab_size, extra_eos_ids=extra_eos_ids)

    # Generic `json_object` (or `json_schema` without fixed properties): compile free-form JSON object grammar!
    cache_key = (id(tokenizer), int(vocab_size), "__FREEFORM_JSON_OBJECT__")
    cached = _COMPILED_FSM_CACHE.get(cache_key)
    if cached is not None:
        return cached

    builder = _DFABuilder()
    root_dfa = builder.new_state()
    end_dfa = builder.compile_freeform_json_object(root_dfa, depth=2)
    builder.add_ws_loop(end_dfa)
    builder.accepting.add(end_dfa)

    trie = _extract_vocab_strings(tokenizer, int(vocab_size))
    num_states = len(builder.transitions)
    n_bytes = trie.num_bytes
    flat_buf = bytearray(num_states * n_bytes)
    all_eos = set(trie.eos_ids) | {int(e) for e in extra_eos_ids if 0 <= int(e) < int(vocab_size)}

    for dfa_s in range(num_states):
        row_off = dfa_s * n_bytes
        tmap_root = builder.transitions[dfa_s]
        if "__NON_ASCII__" in tmap_root and tmap_root.get("a") == dfa_s:
            flat_buf[row_off : row_off + n_bytes] = trie.pure_string_interior_bytes

        stack: list[tuple[int, int]] = [(0, dfa_s)]
        while stack:
            t_node, cur_d = stack.pop()
            d_edges = builder.transitions[cur_d]
            t_edges = trie.children[t_node]
            non_ascii_dst = d_edges.get("__NON_ASCII__")
            if non_ascii_dst is None and len(d_edges) < len(t_edges):
                for ch, nxt_d in d_edges.items():
                    nxt_t = t_edges.get(ch)
                    if nxt_t is not None:
                        for tid in trie.token_ids_at_node[nxt_t]:
                            flat_buf[row_off + (tid >> 3)] |= 1 << (tid & 7)
                        if trie.children[nxt_t]:
                            stack.append((nxt_t, nxt_d))
            else:
                for ch, nxt_t in t_edges.items():
                    nxt_d = d_edges.get(ch)
                    if nxt_d is None and non_ascii_dst is not None and ord(ch) >= 128:
                        nxt_d = non_ascii_dst
                    if nxt_d is not None:
                        for tid in trie.token_ids_at_node[nxt_t]:
                            flat_buf[row_off + (tid >> 3)] |= 1 << (tid & 7)
                        if trie.children[nxt_t]:
                            stack.append((nxt_t, nxt_d))

        if dfa_s in builder.accepting:
            for eid in all_eos:
                flat_buf[row_off + (eid >> 3)] |= 1 << (eid & 7)

    table = torch.frombuffer(flat_buf, dtype=torch.uint8).clone().view(torch.int32).view(num_states, trie.num_words)
    compiled = CompiledJSONSchemaFSM(
        schema_hash="freeform_json",
        transitions=builder.transitions,
        accepting_states=frozenset(builder.accepting),
        tok_strings=trie.tok_strings,
        bitmask_table_cpu=table,
        _gpu_cache={},
    )
    _COMPILED_FSM_CACHE[cache_key] = compiled
    return compiled


def dfa_body_target(tmap: dict[str, int]) -> int:
    return tmap.get("__NON_ASCII__", -2)
