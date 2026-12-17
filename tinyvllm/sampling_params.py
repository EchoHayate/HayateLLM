from dataclasses import dataclass


@dataclass
class SamplingParams:
    temperature: float = 1.0
    max_tokens: int = 64
    ignore_eos: bool = False
    top_p: float = 1.0
    top_k: int = -1
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    stop_token_ids: tuple[int, ...] | list[int] = ()
    seed: int | None = None
    response_format: dict | None = None
    speculative_lookahead: int = 0
    lora_slot_id: int = 0
    lora_parent_slot_id: int = 0
    lora_max_pos: int = 2147483647
    latent_dir_slot_id: int = 0
