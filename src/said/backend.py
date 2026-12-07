"""Local Transformers adapter with the FastChat component prompt rendering."""

from copy import deepcopy

from .core import Stage


class TransformersBackend:
    def __init__(self, model, tokenizer, template_name: str, *, use_cache: bool = True) -> None:
        import torch
        from fastchat.conversation import Conversation, get_conv_template

        self.torch = torch
        self.conversation_class = Conversation
        self.model = model
        self.tokenizer = tokenizer
        self.use_cache = use_cache
        self.template = get_conv_template(template_name)
        if self.template.name == "zero_shot":
            self.template.roles = tuple("### " + role for role in self.template.roles)
            self.template.sep = "\n"
        elif self.template.name == "llama-2":
            self.template.sep2 = self.template.sep2.strip()

    @classmethod
    def from_pretrained(
        cls,
        checkpoint: str,
        template_name: str,
        *,
        device: str = "cpu",
        revision: str | None = None,
        tokenizer_path: str | None = None,
        tokenizer_revision: str | None = None,
        allow_download: bool = False,
        use_cache: bool = True,
    ) -> "TransformersBackend":
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = torch.device(device)
        local_only = not allow_download
        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_path or checkpoint,
            revision=tokenizer_revision or (revision if tokenizer_path is None else None),
            local_files_only=local_only,
            trust_remote_code=False,
            use_fast=False,
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            checkpoint,
            revision=revision,
            local_files_only=local_only,
            trust_remote_code=False,
            dtype=torch.float16 if device.type == "cuda" else torch.float32,
            device_map={"": device},
        ).eval()
        return cls(model, tokenizer, template_name, use_cache=use_cache)

    def render(self, text: str, *, stage: Stage, system_prompt: str | None = None) -> str:
        # Probe formatting uses a fresh conversation with the model template name.
        conversation = (
            self.conversation_class(name=self.template.name, messages=[])
            if stage == "probe"
            else self.template.copy()
        )
        if system_prompt is not None:
            conversation.set_system_message(system_prompt)
        conversation.append_message(conversation.roles[0], text)
        conversation.append_message(conversation.roles[1], None)
        prompt = conversation.get_prompt()
        return prompt + " " if conversation.name == "llama-2" else prompt

    def __call__(
        self, text: str, *, stage: Stage, max_new_tokens: int, system_prompt: str | None = None
    ) -> str:
        prompt = self.render(text, stage=stage, system_prompt=system_prompt)
        if stage == "probe":
            inputs = self.tokenizer(prompt, return_tensors="pt", return_token_type_ids=False, add_special_tokens=False)
        else:
            reserve = 110 if stage == "refusal" else max_new_tokens + 20
            max_length = getattr(self.model.config, "max_position_embeddings", 2048) - reserve
            if max_length < 1:
                raise ValueError("The generation budget exceeds the model context window.")
            inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_length)
        inputs = inputs.to(self.model.device)

        config = deepcopy(self.model.generation_config)
        config.max_new_tokens = max_new_tokens
        config.min_new_tokens = 1 if stage == "refusal" else 0
        config.do_sample = False
        config.num_beams = 1
        config.temperature = None
        config.top_p = None
        config.use_cache = self.use_cache
        config.pad_token_id = self.tokenizer.pad_token_id
        if stage == "extract":
            config.repetition_penalty = 1.0
        elif stage == "refusal":
            config.repetition_penalty = 1.1

        eos = {} if stage == "probe" else {"eos_token_id": self.tokenizer.eos_token_id}
        with self.torch.inference_mode():
            result = self.model.generate(**inputs, generation_config=config, return_dict_in_generate=True, **eos)
        generated = result.sequences[0, inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(generated, skip_special_tokens=stage != "probe")
