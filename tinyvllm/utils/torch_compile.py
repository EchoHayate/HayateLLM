import os

import torch

if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
    try:
        torch._dynamo.config.cache_size_limit = max(
            int(getattr(torch._dynamo.config, "cache_size_limit", 64)), 1024
        )
        torch._dynamo.config.accumulated_cache_size_limit = max(
            int(getattr(torch._dynamo.config, "accumulated_cache_size_limit", 256)), 4096
        )
    except Exception:
        pass


def compile_if_enabled(*args, **kwargs):
    if os.environ.get("TORCH_COMPILE_DISABLE") == "1":
        return lambda function: function
    return torch.compile(*args, **kwargs)
