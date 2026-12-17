__all__ = ["MultiprocessAsyncLLMEngine", "OpenAIServingServer"]


def __getattr__(name: str):
    if name == "MultiprocessAsyncLLMEngine":
        from tinyvllm.engine.multiprocess_engine import MultiprocessAsyncLLMEngine

        return MultiprocessAsyncLLMEngine
    if name == "OpenAIServingServer":
        from tinyvllm.entrypoints.openai_server import OpenAIServingServer

        return OpenAIServingServer
    raise AttributeError(f"module 'tinyvllm.entrypoints' has no attribute {name!r}")
