from langgraph.graph import END, StateGraph

from annotator.nodes.annotator import vision_annotator, build_annotator_node
from annotator.nodes.assembler import prompt_assembler
from annotator.nodes.image_loader import image_loader
from annotator.state import AnnotationState

NODE_IMAGE_LOADER     = "image_loader"
NODE_PROMPT_ASSEMBLER = "prompt_assembler"
NODE_VISION_ANNOTATOR = "vision_annotator"


def build_annotation_graph(
    model: str | None = None,
    think: bool = True,
    cfg=None,
    temperature: float | None = None,
    backend: str = "ollama",
    published_parity: bool = False,
    precision: str = "bf16",
    label_probs: bool = False,
) -> "CompiledGraph":
    if model is not None:
        annotator_node = build_annotator_node(
            model=model, think=think, cfg=cfg,
            temperature=temperature, backend=backend,
            published_parity=published_parity,
            precision=precision, label_probs=label_probs,
        )
    else:
        annotator_node = vision_annotator

    graph = StateGraph(AnnotationState)
    graph.add_node(NODE_IMAGE_LOADER,     image_loader)
    graph.add_node(NODE_PROMPT_ASSEMBLER, prompt_assembler)
    graph.add_node(NODE_VISION_ANNOTATOR, annotator_node)

    graph.set_entry_point(NODE_IMAGE_LOADER)
    graph.add_edge(NODE_IMAGE_LOADER,     NODE_PROMPT_ASSEMBLER)
    graph.add_edge(NODE_PROMPT_ASSEMBLER, NODE_VISION_ANNOTATOR)
    graph.add_edge(NODE_VISION_ANNOTATOR, END)

    return graph.compile()
