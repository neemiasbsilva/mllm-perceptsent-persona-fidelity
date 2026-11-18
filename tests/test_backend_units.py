import pytest
import torch

from annotator.nodes.hf_backend import (
    HFBackendError,
    HFVisionChat,
    extend_inputs,
    checkpoint_revision,
    load_hf_model,
    reasoning_unfinished,
    split_reasoning,
    system_prompt_missing_lines,
)


class FakeTokenizer:
    unk_token_id = 0

    def __init__(self, marker: str, marker_id: int = 101):
        self.vocab = {marker: marker_id}
        self.marker_id = marker_id

    def convert_tokens_to_ids(self, token):
        return self.vocab.get(token, self.unk_token_id)

    def decode(self, ids, skip_special_tokens=True):
        kept = [int(i) for i in ids if not (skip_special_tokens and int(i) == self.marker_id)]
        return " ".join(f"t{i}" for i in kept)


@pytest.mark.parametrize("marker", ["<channel|>", "</think>"])
def test_reasoning_is_split_at_the_close_marker_of_either_family(marker):
    tokenizer = FakeTokenizer(marker)
    answer, reasoning, n_reasoning = split_reasoning(torch.tensor([5, 6, 101, 7, 8]), tokenizer)
    assert (answer, reasoning, n_reasoning) == ("t7 t8", "t5 t6", 3)


def test_no_marker_means_no_reasoning():
    answer, reasoning, n_reasoning = split_reasoning(
        torch.tensor([5, 6, 7]), FakeTokenizer("<channel|>")
    )
    assert (answer, reasoning, n_reasoning) == ("t5 t6 t7", "", 0)


def test_marker_with_nothing_after_it_keeps_the_whole_generation():
    answer, reasoning, n_reasoning = split_reasoning(
        torch.tensor([5, 6, 101]), FakeTokenizer("<channel|>")
    )
    assert (answer, reasoning, n_reasoning) == ("t5 t6", "", 0)


def test_reasoning_is_unfinished_only_when_requested_unclosed_and_at_the_cap():
    assert reasoning_unfinished(True, 0, 2048, 2048)
    assert not reasoning_unfinished(True, 900, 2048, 2048)
    assert not reasoning_unfinished(True, 0, 300, 2048)
    assert not reasoning_unfinished(False, 0, 512, 512)


def test_the_revision_is_read_from_a_cache_that_lacks_the_readme(tmp_path):
    repo = tmp_path / "models--org--model"
    (repo / "refs").mkdir(parents=True)
    (repo / "refs" / "main").write_text("0c351dd01ed87e9c1b53cbc748cba10e6187ff3b")
    snapshot = repo / "snapshots" / "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
    snapshot.mkdir(parents=True)
    (snapshot / "config.json").write_text("{}")
    assert checkpoint_revision("org/model", cache_dir=str(tmp_path)) == snapshot.name
    assert checkpoint_revision("org/absent", cache_dir=str(tmp_path)) is None


def test_extend_inputs_keeps_per_token_tensors_aligned():
    inputs = {
        "input_ids": torch.tensor([[1, 2, 3]]),
        "attention_mask": torch.tensor([[1, 1, 1]]),
        "mm_token_type_ids": torch.tensor([[0, 1, 0]]),
        "pixel_values": torch.zeros(1, 3, 8),
        "image_position_ids": torch.zeros(1, 3, 2, dtype=torch.long),
    }
    extended = extend_inputs(inputs, torch.tensor([[9, 8]]))
    assert extended["input_ids"].tolist() == [[1, 2, 3, 9, 8]]
    assert extended["attention_mask"].tolist() == [[1, 1, 1, 1, 1]]
    assert extended["mm_token_type_ids"].tolist() == [[0, 1, 0, 0, 0]]
    assert extended["pixel_values"] is inputs["pixel_values"]
    assert extended["image_position_ids"].shape == (1, 3, 2)
    assert inputs["input_ids"].shape == (1, 3)
    assert extend_inputs(inputs, torch.zeros((1, 0), dtype=torch.long))["input_ids"].shape == (1, 3)


def test_missing_persona_lines_are_reported():
    system_prompt = (
        "You are a person with the following demographic profile:\n"
        "- Nationality: Brazilian\n\nCRITICAL RULES:\n1. You are this person."
    )
    rendered = f"<bos><|turn>system\n{system_prompt} <turn|>\n<|turn>user\nQ"
    assert system_prompt_missing_lines(rendered, system_prompt) == []
    assert system_prompt_missing_lines("<bos><|turn>user\nQ", system_prompt) == [
        "You are a person with the following demographic profile:",
        "- Nationality: Brazilian",
        "CRITICAL RULES:",
    ]
    reflowed = rendered.replace("\n", "  \n ")
    assert system_prompt_missing_lines(reflowed, system_prompt) == []


def test_unknown_precision_is_rejected_before_anything_loads():
    with pytest.raises(ValueError):
        HFVisionChat("org/model", precision="8bit")
    with pytest.raises(HFBackendError):
        load_hf_model("org/model", device="cpu", precision="8bit")


def test_four_bit_needs_a_cuda_gpu():
    if torch.cuda.is_available():
        pytest.skip("this machine has a CUDA GPU")
    with pytest.raises(HFBackendError, match="CUDA"):
        load_hf_model("org/does-not-exist", device="cpu", precision="4bit")
