"""Local Qwen image requests; adapted from the existing runtime/call transport."""
import copy
import json
import os
from pathlib import Path
from unittest.mock import patch

from PIL import Image

if __package__:
    from .config import MODEL_ARCHITECTURES
    from .session_state import file_sha256
else:
    from config import MODEL_ARCHITECTURES
    from session_state import file_sha256


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


class QwenClient:
    def __init__(self, model_path: Path, device="cuda:1", *, model=None):
        import torch
        import transformers
        import transformers.modeling_utils as modeling

        model_path = Path(model_path).resolve()
        config = transformers.AutoConfig.from_pretrained(str(model_path), local_files_only=True)
        self.processor = transformers.AutoProcessor.from_pretrained(str(model_path), local_files_only=True)
        checkpoint_model = None
        if "Qwen3VLForConditionalGeneration" in (config.architectures or []):
            suffix = self.processor.apply_chat_template([dict(role="user", content="test")],
                                                       tokenize=False, add_generation_prompt=True)
            checkpoint_model = "Qwen3-VL-32B-" + ("Thinking" if suffix.rstrip().endswith("<think>") else "Instruct")
        if model is None:
            model = checkpoint_model or next((name for name, architecture in MODEL_ARCHITECTURES.items()
                                              if architecture in (config.architectures or [])), None)
        if model not in MODEL_ARCHITECTURES:
            raise ValueError(f"Unsupported Qwen model: {model}; choose from {tuple(MODEL_ARCHITECTURES)}")
        architecture = MODEL_ARCHITECTURES[model]
        if architecture not in (config.architectures or []):
            raise ValueError(f"Selected {model} requires {architecture}; checkpoint declares {config.architectures}")
        if checkpoint_model is not None and checkpoint_model != model:
            raise ValueError(f"Selected {model}, but the checkpoint chat template is for {checkpoint_model}")
        self.thinking = model != "Qwen3-VL-32B-Instruct"
        self.template_options = (dict(enable_thinking=True, reasoning_effort="medium", preserve_thinking=False)
                                 if model == "qwen3.8-27B" else {})
        self.max_new_tokens = 40960 if model == "Qwen3-VL-32B-Thinking" else 8192
        from reproducibility import GREEDY_SETTINGS, configure_determinism
        configure_determinism()
        self.generation_settings = dict(GREEDY_SETTINGS)
        self.config = config
        original = modeling.safe_open

        def pread(*args, **kwargs):
            return original(*args, **(kwargs | {"backend": "pread"}))

        os.environ["HF_DEACTIVATE_ASYNC_LOAD"] = "1"
        print("Loading Qwen comparison runtime", flush=True)
        with patch.object(modeling, "safe_open", side_effect=pread):
            self.model = getattr(transformers, architecture).from_pretrained(
                str(model_path), dtype=torch.bfloat16,
                device_map=device if device in ("auto", "balanced") else {"": device},
                attn_implementation="sdpa", local_files_only=True).eval()
        self.device = self.model.device
        self.provenance = dict(model=model, architecture=architecture, thinking=self.thinking,
                               generation_settings=self.generation_settings, seed=42,
                               max_new_tokens=self.max_new_tokens,
                               model_path=str(model_path), device=device,
                               config_sha256=file_sha256(model_path / "config.json"),
                               torch=torch.__version__, transformers=transformers.__version__)

    def start_conversation(self, system_prompt):
        """Initialize one case's history once, before the first evaluation."""
        if getattr(self, "messages", None):
            raise RuntimeError("This Qwen client already has a conversation; use a new client for another case")
        if not isinstance(system_prompt, str) or not system_prompt.strip():
            raise ValueError("A nonempty system prompt is required")
        self.messages = [dict(role="system", content=system_prompt)]
        self.history = copy.deepcopy(self.messages)  # Audit archive; never passed to the model.
        self._seen_images = {}

    def record_tool_result(self, name, result):
        """Archive full tool results; model context is built from current state and summaries."""
        self.history.append(dict(role="user", content="Tool execution result:\n" + json.dumps(
            dict(tool=name, result=result), allow_nan=False)))

    def save_history(self, path):
        write_json(path, self.history)

    def ask(self, prompt, image_paths, folder, validator, max_new_tokens=None):
        """Use the fixed system instructions plus only this stage's supplied context."""
        if not getattr(self, "messages", None):
            raise RuntimeError("Start the conversation before asking Qwen")
        if max_new_tokens is None:
            max_new_tokens = getattr(self, "max_new_tokens", 8192)
        from canonical_context import canonical_prompt, public_image_references
        original_prompt = prompt
        prompt = canonical_prompt(prompt, image_paths)
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=False)
        write_json(folder / "model.json", self.provenance)
        (folder / "prompt_original_audit.txt").write_text(original_prompt, encoding="utf-8")
        factor = self.processor.image_processor.patch_size * self.processor.image_processor.merge_size
        content = [dict(type="text", text=prompt)]
        seen = dict(self._seen_images)
        references = []
        for i, path in enumerate(image_paths):
            path = Path(path).resolve()
            key = (str(path), file_sha256(path))
            if key not in seen:
                with Image.open(path) as source:
                    image = source.convert("RGB")
                width, height = image.size
                padded = Image.new("RGB", (width + (-width) % factor, height + (-height) % factor), "#10151c")
                padded.paste(image, (0, 0))
                if padded.crop((0, 0, width, height)).tobytes() != image.tobytes():
                    raise RuntimeError("Image transport changed original pixels")
                transmitted = folder / f"image_{i + 1:02d}.png"
                padded.save(transmitted)
                seen[key] = dict(source_path=str(path), source_sha256=key[1],
                                 transmitted_path=str(transmitted.resolve()), transmitted_sha256=file_sha256(transmitted),
                                 source_size=[width, height], transmitted_size=list(padded.size),
                                 padding_right_bottom=[padded.width - width, padded.height - height],
                                 original_pixels_preserved=True, resize=False)
            if seen[key] not in references:
                content.extend([dict(type="text", text=f"Image: image_{i + 1:02d}"),
                                dict(type="image", image=seen[key]["transmitted_path"])])
                references.append(seen[key])
        content[0]["text"] += "\nCurrent image references:\n" + json.dumps(public_image_references(references), sort_keys=True, separators=(",", ":"))
        (folder / "prompt.txt").write_text(content[0]["text"], encoding="utf-8")
        messages = [copy.deepcopy(self.messages[0]), dict(role="user", content=content)]
        all_paths = [block["image"] for message in messages if isinstance(message["content"], list)
                     for block in message["content"] if block["type"] == "image"]
        by_path = {item["transmitted_path"]: item for item in seen.values()}
        write_json(folder / "image_manifest.json", [by_path[path] for path in all_paths])
        for attempt in range(2):
            target = folder / f"attempt_{attempt:02d}"
            target.mkdir()
            write_json(target / "messages.json", messages)
            final = ""
            try:
                final = self._generate(messages, target, max_new_tokens)
                if not final:
                    raise ValueError("Incomplete final response")
                result = validator(final)
            except ValueError as exc:
                write_json(target / "validation.json", dict(valid=False, error=str(exc)))
                if attempt == 1:
                    raise RuntimeError(f"Qwen response failed validation: {target}") from exc
                messages.extend([dict(role="assistant", content=final), dict(role="user", content=(
                    f"Validation error: {exc}. Return a complete corrected JSON instance only. "
                    "Keep the same task, images, target and baseline; do not invent evidence."))])
                continue
            write_json(target / "validation.json", dict(valid=True))
            write_json(folder / "response.json", result)
            self.messages = messages + [dict(role="assistant", content=final)]
            self._seen_images = seen
            self.history.extend(copy.deepcopy(self.messages[1:]))
            write_json(folder / "conversation.json", self.messages)
            return result

    def _generate(self, messages, target, max_new_tokens):
        """Run inference over the current stage context; no cross-call KV cache."""
        import torch

        images = []
        for message in messages:
            if isinstance(message["content"], list):
                for block in message["content"]:
                    if block["type"] == "image":
                        with Image.open(block["image"]) as source:
                            images.append(source.convert("RGB"))
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                 **self.template_options)
        with patch.object(self.processor.image_processor, "resize", wraps=self.processor.image_processor.resize) as resize:
            inputs = self.processor(text=[text], images=images, images_kwargs={"do_resize": False}, return_tensors="pt")
        grid = inputs["image_grid_thw"].tolist()
        patch_size = self.processor.image_processor.patch_size
        actual_sizes = [[w * patch_size, h * patch_size] for t, h, w in grid]
        expected_tokens = sum(t * h * w for t, h, w in grid) // self.processor.image_processor.merge_size ** 2
        starts = int((inputs["input_ids"] == self.config.vision_start_token_id).sum())
        tokens = int((inputs["input_ids"] == self.config.image_token_id).sum())
        if (resize.call_count or actual_sizes != [list(i.size) for i in images]
                or starts != len(images) or tokens != expected_tokens):
            raise RuntimeError("Qwen processor resized or lost image content")
        length = inputs["input_ids"].shape[-1]
        limit = getattr(getattr(self.config, "text_config", self.config), "max_position_embeddings", None)
        if limit is not None and length + max_new_tokens > limit:
            raise RuntimeError("Request exceeds model context; images were not dropped")
        write_json(target / "input_audit.json", dict(image_count=len(images), image_grid_thw=grid,
                                                    image_tokens=tokens, input_tokens=length, resize_calls=0,
                                                    max_new_tokens=max_new_tokens))
        from reproducibility import input_fingerprint
        write_json(target / "repro_input_audit.json", input_fingerprint(text, inputs, messages))
        inputs = inputs.to(self.device)
        torch.manual_seed(42)
        with torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=max_new_tokens,
                                         **self.generation_settings, use_cache=True)
        ids = output[0, length:].cpu().tolist()
        raw = self.processor.decode(ids, skip_special_tokens=False)
        final = self._decode_response(ids)
        (target / "generated.raw.txt").write_text(raw, encoding="utf-8")
        (target / "response.raw.txt").write_text(final, encoding="utf-8")
        write_json(target / "generated_token_ids.json", ids)
        del inputs, output
        if len(ids) >= max_new_tokens:
            raise ValueError("Output token limit reached")
        return final

    def _decode_response(self, ids):
        if self.thinking:
            end = self.processor.tokenizer.encode("</think>", add_special_tokens=False)
            if len(end) != 1:
                raise ValueError("Cannot establish the Qwen thinking delimiter")
            cuts = [i for i, token in enumerate(ids) if token == end[0]]
            if not cuts:
                return ""
            ids = ids[cuts[-1] + 1:]
        return self.processor.decode(ids, skip_special_tokens=True).strip()
