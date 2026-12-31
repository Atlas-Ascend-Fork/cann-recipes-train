import base64
import io
import json
import logging
from pathlib import Path

from PIL import Image
from transformers import (
    AutoProcessor,
    AutoTokenizer,
    PreTrainedTokenizerFast,
    PretrainedConfig,
    ProcessorMixin,
)

logger = logging.getLogger(__name__)

# Default image patch size for vision-language models
# Note: Qwen3-VL uses 16, Qwen2.5-VL uses 14
# Reference: https://github.com/QwenLM/Qwen3-VL/blob/main/qwen-vl-utils/README.md
DEFAULT_PATCH_SIZE = 14


def _get_model_config(name_or_path: str, **kwargs) -> dict:
    try:
        config, _ = PretrainedConfig.get_config_dict(name_or_path, **kwargs)
    except (OSError, ValueError, TypeError):
        return {}
    return config


def load_tokenizer(name_or_path: str, **kwargs):
    config = _get_model_config(name_or_path, **kwargs)
    return _load_tokenizer(name_or_path, config, **kwargs)


def _load_tokenizer(name_or_path: str, config: dict, **kwargs):
    model_type = config.get("model_type")

    if model_type in ("deepseek_v4", "deepseek_v41"):
        try:
            if model_type == "deepseek_v4":
                from vllm.tokenizers.deepseek_v4 import DeepseekV4Tokenizer as tokenizer_cls
            else:
                from vllm.tokenizers.deepseek_v41 import DeepseekV41Tokenizer as tokenizer_cls
        except ImportError as exc:
            raise RuntimeError(
                f"Loading {model_type} requires a vLLM package with vllm.tokenizers.{model_type}"
            ) from exc
        return tokenizer_cls.from_pretrained(name_or_path, **kwargs)

    try:
        tokenizer = AutoTokenizer.from_pretrained(name_or_path, **kwargs)
        template_path = Path(name_or_path) / "chat_template.json"
        if getattr(tokenizer, "chat_template", None) is None and template_path.is_file():
            with template_path.open() as template_file:
                tokenizer.chat_template = json.load(template_file).get("chat_template")
        return tokenizer
    except (AttributeError, ValueError):
        # New architectures can ship a complete tokenizer.json before their
        # config class is registered in Transformers. Avoid making tokenizer
        # loading depend on AutoConfig in that case.
        tokenizer_json = Path(name_or_path) / "tokenizer.json"
        if not tokenizer_json.is_file():
            raise
        logger.warning(
            "AutoTokenizer could not resolve the model config for %s; "
            "loading its tokenizer.json directly",
            name_or_path,
        )
        return PreTrainedTokenizerFast.from_pretrained(name_or_path, **kwargs)


def build_processor_kwargs(multimodal_inputs: dict | None = None) -> dict:

    modality_forced = {"return_tensors": "pt"}

    result = dict(multimodal_inputs) if multimodal_inputs else {}

    # return_tensors=None for text (input_ids as lists), "pt" for modality-specific outputs
    result["text_kwargs"] = {
        **result.get("text_kwargs", {}),
        "return_tensors": None,
        "return_mm_token_type_ids": False,
    }
    for key in ("audio_kwargs", "images_kwargs", "videos_kwargs"):
        if key in result:
            result[key] = {**result[key], **modality_forced}
        else:
            result[key] = modality_forced.copy()

    audio_value = result.get("audio")
    if isinstance(audio_value, list):
        result["audio"] = [item[0] if isinstance(item, tuple) else item for item in audio_value]

    return result


def _extract_images_from_messages(messages):
    """Extract PIL images from chat messages containing multimodal content.

    Handles base64 strings (with or without data: URI prefix), file paths,
    and PIL Image objects embedded in message content dicts.
    """
    images = []
    for msg in messages:
        content = msg.get("content", [])
        if not isinstance(content, list):
            continue
        for item in content:
            if not isinstance(item, dict) or item.get("type") != "image":
                continue
            image_data = item.get("image")
            if image_data is None:
                continue
            if isinstance(image_data, Image.Image):
                images.append(image_data)
            elif isinstance(image_data, str):
                if image_data.startswith("data:"):
                    _, encoded = image_data.split(",", 1)
                    images.append(Image.open(io.BytesIO(base64.b64decode(encoded))))
                else:
                    try:
                        raw = base64.b64decode(image_data)
                        images.append(Image.open(io.BytesIO(raw)))
                    except Exception:
                        # Not base64 — try as file path
                        images.append(Image.open(image_data))
    return images


def _load_audio(source):
    import soundfile as sf

    audio, sample_rate = sf.read(source, dtype="float32")
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if sample_rate != 16000:
        from math import gcd

        from scipy.signal import resample_poly

        divisor = gcd(int(sample_rate), 16000)
        audio = resample_poly(audio, 16000 // divisor, int(sample_rate) // divisor).astype("float32")
        sample_rate = 16000
    return audio, sample_rate


def _extract_audios_from_messages(messages):
    audios = []
    for message in messages:
        content = message.get("content", [])
        if not isinstance(content, list):
            continue
        for item in content:
            if not isinstance(item, dict) or item.get("type") != "audio":
                continue
            audio = item.get("audio")
            if audio is None:
                audio = item.get("audio_url")
            if isinstance(audio, str) and audio.startswith("data:"):
                audio = io.BytesIO(base64.b64decode(audio.split(",", 1)[1]))
            if isinstance(audio, str) and audio.startswith(("http://", "https://", "file://")):
                audios.append(audio)
            elif isinstance(audio, str) or hasattr(audio, "read"):
                audios.append(_load_audio(audio))
            elif isinstance(audio, tuple):
                audios.append(audio)
            elif hasattr(audio, "shape"):
                audios.append((audio, 16000))
    return audios


def process_vision_info(prompt, processor):
    """Extract image, video, and audio inputs from chat messages."""
    audios = _extract_audios_from_messages(prompt) or None

    try:
        from qwen_vl_utils import process_vision_info as qwen_process_vision_info

        if hasattr(processor.image_processor, "patch_size"):
            image_patch_size = processor.image_processor.patch_size
        else:
            image_patch_size = DEFAULT_PATCH_SIZE
        images, videos = qwen_process_vision_info(prompt, image_patch_size=image_patch_size)
    except Exception:
        # Fallback: generic extraction for non-Qwen models
        images = _extract_images_from_messages(prompt) or None
        videos = None

    return {"images": images, "videos": videos, "audio": audios}


class ModelInputAdapter:
    """Prepare dataset prompts and encode multimodal samples with their native processor."""

    def __init__(self, tokenizer, processor):
        self.tokenizer = tokenizer
        self.processor = processor

    @staticmethod
    def load_processor(name_or_path: str, *, tokenizer=None, **kwargs):
        try:
            proc = AutoProcessor.from_pretrained(name_or_path, **kwargs)
        except (OSError, ValueError) as e:
            logger.warning(f"Failed to load processor from {name_or_path}: {e}")
            proc = None
        return proc if isinstance(proc, ProcessorMixin) else None

    def prepare_sample(self, prompt, render):
        text = render(prompt) if render else prompt
        if self.processor is None or not isinstance(prompt, list):
            return text, None
        return text, process_vision_info(prompt, self.processor)

    def encode_prompt(self, text: str, media: dict):
        return self.processor(text=text, **build_processor_kwargs(media))


class DSV41VisionAdapter(ModelInputAdapter):
    _IMAGE_TYPES = {"image", "image_url", "input_image", "image_pil"}

    @staticmethod
    def load_processor(name_or_path: str, *, tokenizer=None, **kwargs):
        from vllm.config import ModelConfig
        from vllm.multimodal import MULTIMODAL_REGISTRY
        from vllm.platforms import current_platform
        from vllm.plugins import load_general_plugins

        from vime.utils.hf_config import resolve_dsv41_image_config

        load_general_plugins()
        current_platform.pre_register_and_update()
        model = ModelConfig(
            model=name_or_path,
            dtype="bfloat16",
            tokenizer_mode="deepseek_v41",
            trust_remote_code=kwargs.get("trust_remote_code", False),
            revision=kwargs.get("revision"),
            code_revision=kwargs.get("code_revision"),
            hf_token=kwargs.get("token"),
        )
        _, expected_id = resolve_dsv41_image_config(model.hf_config)
        processor = MULTIMODAL_REGISTRY.create_processor(model, tokenizer=tokenizer)
        image_id = processor.info.get_image_placeholder_token_id()
        if image_id != expected_id:
            raise ValueError(
                f"DeepSeek-V4.1 processor image token ID {image_id} disagrees with checkpoint {expected_id}."
            )
        return processor

    @staticmethod
    def _load_image_part(role, part):
        """Load the image referenced by one content block."""
        # Native templates can reorder tool results; only user image order is preserved.
        if role != "user":
            raise ValueError("DeepSeek-V4.1 image blocks are only supported in user messages")
        source = part.get("image") or part.get("image_url") or part.get("image_pil") or part.get("path")
        if isinstance(source, dict):
            source = source.get("url")
        if source is None:
            raise ValueError(f"Missing image source for {part['type']!r} content block")
        from transformers.image_utils import load_image

        return load_image(str(source) if isinstance(source, Path) else source)

    def prepare_sample(self, prompt, render):
        if isinstance(prompt, str):
            return prompt, None

        messages, images = [], []
        for message in prompt:
            content = message.get("content")
            if not isinstance(content, list):
                messages.append(message)
                continue
            parts = []
            for part in content:
                if isinstance(part, dict) and part.get("type") in self._IMAGE_TYPES:
                    images.append(self._load_image_part(message.get("role"), part))
                    part = {"type": "image_pil"}
                parts.append(part)
            messages.append({**message, "content": parts})
        text = render(messages) if render else prompt
        return text, {"images": images or None, "videos": None, "audio": None}

    def encode_prompt(self, text: str, media: dict):
        if media.get("videos") or media.get("audio"):
            raise ValueError("DeepSeek-V4.1 only supports image inputs")
        images = media.get("images") or []
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        info = self.processor.info
        count = ids.count(info.get_image_placeholder_token_id())
        if count != len(images):
            raise ValueError(f"DeepSeek-V4.1 prompt has {count} image placeholders for {len(images)} images")
        if not images:
            return {"input_ids": [ids]}
        output = self.processor(ids, info.parse_mm_data({"image": images}))
        fields = output["mm_kwargs"].get_data()
        return {
            "input_ids": [output["prompt_token_ids"]],
            # Match vLLM PatchEmbed: keep one row per patch, flatten only its feature dimensions.
            "pixel_values": fields["patches"].flatten(1),
            "image_grid": fields["vit_grid"],
        }


def _adapter_class(config: dict) -> type[ModelInputAdapter]:
    vision = config.get("vision_config") or {}
    if config.get("model_type") == "deepseek_v41" and vision.get("num_hidden_layers"):
        return DSV41VisionAdapter
    return ModelInputAdapter


def load_processor(name_or_path: str, **kwargs):
    """Return the native processor (or None), without wrapping it in an adapter."""
    cls = _adapter_class(_get_model_config(name_or_path, **kwargs))
    return cls.load_processor(name_or_path, **kwargs)


def load_input_adapter(name_or_path: str, **kwargs) -> ModelInputAdapter:
    config = _get_model_config(name_or_path, **kwargs)
    tokenizer = _load_tokenizer(name_or_path, config, **kwargs)
    cls = _adapter_class(config)
    processor = cls.load_processor(name_or_path, tokenizer=tokenizer, **kwargs)
    return cls(tokenizer, processor)


def encode_image_for_rollout_engine(image) -> str:
    """Load an image from path, ensure RGB, encode as PNG base64 string."""
    buffer = io.BytesIO()
    if image.mode != "RGB":
        image = image.convert("RGB")
    image.save(buffer, format="PNG")
    image_base64 = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{image_base64}"


def encode_audio_for_rollout_engine(audio) -> str:
    if isinstance(audio, str):
        return audio
    if not isinstance(audio, tuple) or len(audio) != 2:
        raise ValueError(f"Unsupported audio type: {type(audio)}; expected tuple or URL str")
    import soundfile as sf

    buffer = io.BytesIO()
    sf.write(buffer, *audio, format="WAV", subtype="FLOAT")
    return f"data:audio/wav;base64,{base64.b64encode(buffer.getvalue()).decode('utf-8')}"


def encode_video_for_rollout_engine(video) -> str:
    """Encode frames with pixel values in 0..255, as returned by Qwen video loading."""
    if isinstance(video, str):
        return video

    import numpy as np
    import torch

    if isinstance(video, torch.Tensor):
        frames = video.detach().cpu()
        if frames.dim() == 4 and frames.shape[1] in (1, 3):
            frames = frames.permute(0, 2, 3, 1)  # (N, H, W, C)
        if frames.dtype == torch.uint8:
            frames = frames.numpy()
        else:
            frames = frames.float().clamp(0, 255).numpy().astype(np.uint8)
        if frames.shape[-1] == 1:
            frames = frames[..., 0]
        video = [Image.fromarray(frame) for frame in frames]

    if isinstance(video, list) and video:
        encoded = []
        for frame in video:
            if not isinstance(frame, Image.Image):
                raise ValueError(f"Unsupported video frame type: {type(frame)}")
            buffer = io.BytesIO()
            frame.save(buffer, format="JPEG")
            encoded.append(base64.b64encode(buffer.getvalue()).decode("utf-8"))
        return f"data:video/jpeg;base64,{','.join(encoded)}"

    raise ValueError(f"Unsupported video type: {type(video)}")


def build_multimodal_messages(prompt: str, multimodal_inputs: dict | None):
    multimodal_inputs = multimodal_inputs or {}
    content = [{"type": "text", "text": prompt}]
    encoders = {
        "images": ("image_url", encode_image_for_rollout_engine),
        "audio": ("audio_url", encode_audio_for_rollout_engine),
        "videos": ("video_url", encode_video_for_rollout_engine),
    }
    for key, (media_type, encoder) in encoders.items():
        for value in multimodal_inputs.get(key) or []:
            content.append({"type": media_type, media_type: {"url": encoder(value)}})
    return [{"role": "user", "content": content}] if len(content) > 1 else None
