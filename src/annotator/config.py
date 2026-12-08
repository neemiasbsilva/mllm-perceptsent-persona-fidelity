from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class AnnotatorSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    image_dir: Path = Path("data/raw_images")
    dataset_json: Path = Path("data/perceptsent-raw/dataset.json")
    perceptions_vocab: Path = Path("data/unique_perceptions.json")
    personas_baseline_jsonl: Path = Path("data/personas/profiles_24.jsonl")
    output_dir: Path = Path("outputs")

    vision_model: str = "qwen3-vl:8b"
    no_persona_model: str = "qwen3-vl:8b"
    ollama_base_url: str = "http://localhost:11434"
    random_seed: int = 42

    max_parse_retries: int = 3
    sentiment_typo_correction: bool = True
    annotation_max_concurrent: int = 1
    num_ctx: int = 4096
    llm_timeout_s: int = 360
    annotation_num_predict: int = -1
    annotation_temperature: float = 0.1

    hf_max_new_tokens: int = 512
    hf_parity_max_new_tokens: int = 2048
    hf_think_max_new_tokens: int = 2048

    @property
    def log_file(self) -> Path:
        return self.output_dir / "run.log"

    @property
    def annotations_baseline_jsonl(self) -> Path:
        return self.output_dir / "annotations_baseline.jsonl"

    @property
    def annotations_nationality_jsonl(self) -> Path:
        return self.output_dir / "annotations_nationality.jsonl"

    def annotations_jsonl_for(self, condition: str) -> Path:
        if condition == "baseline":
            return self.annotations_baseline_jsonl
        if condition == "nationality":
            return self.annotations_nationality_jsonl
        raise ValueError(f"no persona output file for condition '{condition}'")

    @property
    def annotations_no_persona_think_jsonl(self) -> Path:
        return self.output_dir / "annotations_no_persona_think.jsonl"

    @property
    def annotations_no_persona_no_think_jsonl(self) -> Path:
        return self.output_dir / "annotations_no_persona_no_think.jsonl"

    @property
    def annotation_failures_jsonl(self) -> Path:
        return self.output_dir / "annotation_failures.jsonl"

    @property
    def annotation_failures_no_persona_jsonl(self) -> Path:
        return self.output_dir / "annotation_failures_no_persona.jsonl"

    def ensure_output_dirs(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)


annotator_settings = AnnotatorSettings()
