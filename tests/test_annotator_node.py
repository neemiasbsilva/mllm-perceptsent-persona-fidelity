import asyncio
import json

from annotator.config import AnnotatorSettings
from annotator.nodes.annotator import _closest_sentiment, _run_annotation
from annotator.nodes.hf_backend import _Response

GOOD = json.dumps({
    "sentiment": "Slightly Negative", "perceptions": ["Trash"],
    "caption": "A street with litter.", "justification": "Nobody cleans this up.",
})


class FakeLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.messages = []

    async def ainvoke(self, messages):
        self.messages.append(messages)
        return self.responses[len(self.messages) - 1]


def scores(tag, context="prompt"):
    return {"probs": {"Neutral": 1.0}, "mass": 0.9, "prefix_logprob": -0.1,
            "context": context, "n_passes": 1, "sampled": None, "tag": tag}


def meta(tag, context="prompt", reasoning=""):
    return {"n_input_tokens": 3100, "n_output_tokens": 90, "n_reasoning_tokens": 0,
            "reasoning": reasoning, "generation_ms": 1200, "scoring_ms": 300,
            "think_switchable": True, "label_scores": scores(tag, context)}


def state():
    return {
        "persona_id": "p1", "image_id": "img1", "condition": "nationality",
        "persona_record": {}, "prompt_variant": "published", "image_b64": "aGk=",
        "system_prompt": "You are a person...", "predicted_sentiment": "",
        "predicted_perceptions": [], "caption": "", "justification": "",
        "raw_response": "", "parse_retries": 0, "label_scores": None, "generation": {},
    }


RUN_META = {"model": "org/model", "backend": "hf", "precision": "bf16",
            "think": False, "temperature": 0.1, "published_parity": False}


def run(llm, run_meta=RUN_META, **settings):
    cfg = AnnotatorSettings(max_parse_retries=3, llm_timeout_s=5, **settings)
    return asyncio.run(_run_annotation(state(), llm, cfg, run_meta))


def test_answer_label_scores_and_generation_are_stored():
    result = run(FakeLLM([_Response(GOOD, meta("first"))]))
    assert result["predicted_sentiment"] == "SlightlyNegative"
    assert result["predicted_perceptions"] == ["Trash"]
    assert result["raw_response"] == GOOD
    assert result["label_scores"]["tag"] == "first"
    generation = result["generation"]
    assert generation["model"] == "org/model" and generation["precision"] == "bf16"
    assert generation["n_input_tokens"] == 3100 and generation["scoring_ms"] == 300
    assert generation["reasoning"] == "" and generation["latency_ms"] >= 0


def test_prompt_scores_come_from_the_first_attempt():
    llm = FakeLLM([_Response("not json", meta("first")), _Response(GOOD, meta("retry"))])
    result = run(llm)
    assert result["parse_retries"] == 1
    assert result["label_scores"]["tag"] == "first"
    assert "not valid JSON" in llm.messages[1][1][1][0]["text"]


def test_post_reasoning_scores_come_from_the_accepted_attempt():
    llm = FakeLLM([
        _Response("not json", meta("first", "post_reasoning", "thinking one")),
        _Response(GOOD, meta("retry", "post_reasoning", "thinking two")),
    ])
    result = run(llm)
    assert result["label_scores"]["tag"] == "retry"
    assert result["generation"]["reasoning"] == "thinking two"


def test_exhausted_retries_keep_the_raw_response_and_metadata():
    llm = FakeLLM([_Response("still not json", meta(f"a{i}")) for i in range(4)])
    result = run(llm)
    assert result["predicted_sentiment"] == ""
    assert result["raw_response"] == "still not json"
    assert result["label_scores"]["tag"] == "a0"
    assert result["generation"]["n_output_tokens"] == 90


def test_a_plain_langchain_message_still_works():
    class Message:
        content = GOOD
        usage_metadata = {"input_tokens": 3400, "output_tokens": 950}
        additional_kwargs = {"reasoning_content": "step by step"}

    result = run(FakeLLM([Message()]))
    assert result["predicted_sentiment"] == "SlightlyNegative"
    assert result["label_scores"] is None
    assert result["generation"]["n_input_tokens"] == 3400
    assert result["generation"]["reasoning"] == "step by step"


def test_node_factory_wires_the_new_backend_options_without_loading_anything():
    import pytest

    from annotator.graph import build_annotation_graph
    from annotator.nodes.annotator import build_annotator_node

    node = build_annotator_node(
        model="org/model", think=False, backend="hf", precision="4bit", label_probs=True
    )
    assert callable(node) and "no_think" in node.__name__
    assert build_annotation_graph(
        model="org/model", think=False, backend="hf", precision="bf16", label_probs=True
    ) is not None
    with pytest.raises(ValueError, match="hf backend only"):
        build_annotator_node(model="qwen3-vl:8b", think=False, backend="ollama", label_probs=True)
    with pytest.raises(ValueError, match="hf backend only"):
        build_annotator_node(model="qwen3-vl:8b", think=False, backend="ollama", precision="4bit")
    with pytest.raises(ValueError, match="backend must be"):
        build_annotator_node(model="x", think=False, backend="vllm")


def test_cut_off_reasoning_is_retried_with_a_request_to_reason_briefly():
    unfinished = {**meta("none", reasoning="Got it, let's think {\"sentiment\": \"Positive\"}"),
                  "label_scores": None, "reasoning_unfinished": True}
    llm = FakeLLM([_Response("", unfinished), _Response(GOOD, meta("retry", "post_reasoning", "brief"))])
    result = run(llm)
    assert result["predicted_sentiment"] == "SlightlyNegative" and result["parse_retries"] == 1
    assert result["label_scores"]["tag"] == "retry"
    assert "reasoning_unfinished" not in result["generation"]
    assert "ran out of room" in llm.messages[1][1][1][0]["text"]


def test_reasoning_cut_off_on_every_attempt_is_a_failure_not_an_answer():
    unfinished = {**meta("none", reasoning="Wait, let's think again"),
                  "label_scores": None, "reasoning_unfinished": True}
    result = run(FakeLLM([_Response("", unfinished)] * 4))
    assert result["predicted_sentiment"] == "" and result["label_scores"] is None
    assert result["generation"]["reasoning_unfinished"] is True
    assert result["generation"]["reasoning"] == "Wait, let's think again"



MISSPELLED = GOOD.replace("Slightly Negative", "Slighly Negative")


def asked_again(result, llm):
    return (
        result["predicted_sentiment"] == "SlightlyNegative"
        and result["parse_retries"] == 1
        and "'Slighly Negative' is invalid" in llm.messages[1][1][1][0]["text"]
        and "sentiment_corrected_from" not in result["generation"]
    )


def test_a_misspelled_sentiment_is_corrected_and_recorded():
    llm = FakeLLM([_Response(MISSPELLED, meta("first"))])
    result = run(llm)
    assert result["predicted_sentiment"] == "SlightlyNegative"
    assert result["parse_retries"] == 0
    assert result["generation"]["sentiment_corrected_from"] == "Slighly Negative"


def test_a_misspelled_sentiment_is_asked_again_when_the_correction_is_off():
    llm = FakeLLM([_Response(MISSPELLED, meta("first")), _Response(GOOD, meta("retry"))])
    assert asked_again(run(llm, sentiment_typo_correction=False), llm)


def test_the_published_pipeline_still_asks_again():
    for published in ({**RUN_META, "published_parity": True},
                      {**RUN_META, "published_singleton": True}):
        llm = FakeLLM([_Response(MISSPELLED, meta("first")), _Response(GOOD, meta("retry"))])
        assert asked_again(run(llm, run_meta=published), llm)


def test_only_a_near_miss_of_a_single_label_is_corrected():
    assert _closest_sentiment("Positve") == "Positive"
    assert _closest_sentiment("Nuetral") == "Neutral"
    assert _closest_sentiment("Neutral.") == "Neutral"
    assert _closest_sentiment("Slightly-Positive") == "SlightlyPositive"
    assert _closest_sentiment("slightly negitive") == "SlightlyNegative"
    for unclear in ("", "Good", "Tolerant", "Slightly", "Very Positive",
                    "Mostly Positive", "Positive or Negative"):
        assert _closest_sentiment(unclear) is None


def test_a_negated_label_is_never_read_as_the_label():
    for negated in ("Not negative", "No negative", "Non-negative", "Unpositive",
                    "Not positive", "Not slightly negative"):
        assert _closest_sentiment(negated) is None
