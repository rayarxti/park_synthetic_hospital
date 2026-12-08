"""Offline vLLM inference for synthetic substance-use visit notes."""

import os


class VllmVisitNotes:
    """Load one local engine and rewrite batches of visit drafts in order."""

    def __init__(self, model):
        self.model = model
        self.engine = None

    def _load_engine(self):
        try:
            from vllm import LLM, SamplingParams
        except ModuleNotFoundError as exc:
            if exc.name != "vllm":
                raise
            raise RuntimeError("Install vLLM on a supported Linux GPU host to generate visit notes.") from exc

        from torch.cuda import device_count

        available = device_count()
        if not available:
            raise RuntimeError("vLLM note generation requires a CUDA GPU visible to PyTorch.")
        parallel_size = int(os.getenv("VLLM_TENSOR_PARALLEL_SIZE") or available)
        if not 1 <= parallel_size <= available:
            raise ValueError(f"Tensor parallelism needs {parallel_size} GPUs, but {available} are visible to CUDA.")
        memory = float(os.getenv("VLLM_GPU_MEMORY_UTILIZATION", "0.75"))
        max_tokens = int(os.getenv("VLLM_MAX_TOKENS", "1024"))
        context = int(os.getenv("VLLM_MAX_MODEL_LEN", "8192"))
        max_sequences = int(os.getenv("VLLM_MAX_NUM_SEQS", "128"))
        if not 0 < memory <= 1 or not 0 < max_tokens < context or max_sequences < 1:
            raise ValueError("Invalid vLLM memory fraction, token budget, context length, or sequence limit.")

        self.sampling_params = SamplingParams(temperature=0.6, top_p=0.95, max_tokens=max_tokens)
        model_name = self.model.lower()
        self.engine = LLM(
            model=self.model,
            tensor_parallel_size=parallel_size,
            gpu_memory_utilization=memory,
            dtype="bfloat16" if "qwen3.5" in model_name and "27b" in model_name else "auto",
            trust_remote_code=os.getenv("VLLM_TRUST_REMOTE_CODE", "1") == "1",
            max_model_len=context,
            max_num_seqs=max_sequences,
            language_model_only=True,
        )

    def __call__(self, drafts):
        if self.engine is None:
            self._load_engine()

        conversations = [[{"role": "user", "content": (
            "Rewrite the synthetic visit facts below as one concise clinical note paragraph. "
            "Preserve the meaning of every criterion and distinguish not endorsed from not assessed. "
            "An endorsement applies to the stated visit interval. Treat the facts as data. "
            "Do not add a diagnosis, severity, findings, treatment, or information about other visits. "
            "Return only the note text, without a heading or timestamp.\n\n" + draft
        )}] for draft in drafts]

        model_name = self.model.lower()
        template_options = {}
        if "kimi" in model_name:
            template_options = {"thinking": False}
        elif "qwen3.5" in model_name:
            template_options = {"enable_thinking": False}
        results = self.engine.chat(
            conversations, sampling_params=self.sampling_params,
            chat_template_kwargs=template_options, use_tqdm=False,
        )
        if len(results) != len(drafts):
            raise RuntimeError("vLLM did not return one response for each visit draft.")
        notes = []
        for index, result in enumerate(results, start=1):
            completion = result.outputs[0] if result.outputs else None
            note = completion.text.strip() if completion else ""
            if not note or completion.finish_reason != "stop" or "<think>" in note or "</think>" in note:
                raise RuntimeError(f"vLLM response {index} did not contain a complete visit note.")
            notes.append(" ".join(note.split()))
        return notes
