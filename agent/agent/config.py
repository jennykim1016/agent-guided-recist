from dataclasses import dataclass
from pathlib import Path

MODEL_ARCHITECTURES = {
    "qwen3.8-27B": "Qwen3_5ForConditionalGeneration",
}
MODELS = tuple(MODEL_ARCHITECTURES)
DEFAULT_MODEL = "qwen3.8-27B"
MAX_REFINEMENTS = 5
DEFAULT_SKILL = Path(__file__).with_name("skill.md")


@dataclass(frozen=True)
class AgentInputs:
    ct: Path
    point: tuple[int, int, int]  # Input-array indices: [axis0, axis1, axis2] = [z, y, x].
    identifier: str
    output_dir: Path
    nninteractive_model: Path
    qwen_model: Path
    nninteractive_device: str = "cuda:0"
    qwen_device: str = "cuda:1"
    skill: Path = DEFAULT_SKILL
    model: str = DEFAULT_MODEL
