from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from perceptsent.perceptions import indicator_matrix
from perceptsent.stats import (
    DEFAULT_BOOT,
    DEFAULT_SEED,
    bootstrap_mean,
    cosine_rows,
    jaccard_rows,
)
from perceptsent.tags import FORM_OPTIONS

ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
MULTILINGUAL_ENCODER = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MAX_TOKENS = 256
BATCH_SIZE = 256
FIELDS = ("caption", "justification")
LABEL = "label"
TAGS = "tags"
FORM = "form options"
MODALITIES = (LABEL, TAGS, FORM, *FIELDS)
EVERY_IMAGE = "all images"
BOTH_ENGLISH = "both in English"
PORTUGUESE = "pt"
ENGLISH = "en"
NO_WORDS = "none"
LEVEL = "form_rollup"
PORTUGUESE_WORDS = frozenset(
    "que não nao uma um de da das dos em na nos nas para com por é esse essa isso este esta "
    "muito mais mas como parece sem tem são foi ser está também já só bem ao pelo pela aqui "
    "onde quando porque pra lugar coisa gente sensação imagem".split()
)
ENGLISH_WORDS = frozenset(
    "the of and to in is it that this with for on at by from be are was looks like feels "
    "just really very place image there here which what but not so its an my i".split()
)
PORTUGUESE_LETTERS = frozenset("ãõçáéíóúâêô")
NATION = re.compile(
    r"\b(brazil\w*|brasil\w*|america\w*|united states|estados unidos|u\.s\.a?\.?|usa)\b",
    re.IGNORECASE,
)
_WORD = re.compile(r"[a-zA-ZÀ-ÿ']+")

Encoder = Callable[[list[str]], np.ndarray]


def language(text: str | None) -> str:
    words = [word.lower() for word in _WORD.findall(text or "")]
    if not words:
        return NO_WORDS
    portuguese = sum(word in PORTUGUESE_WORDS or bool(PORTUGUESE_LETTERS & set(word))
                     for word in words)
    english = sum(word in ENGLISH_WORDS for word in words)
    return PORTUGUESE if portuguese > english else ENGLISH


def names_a_nation(text: str | None) -> bool:
    return bool(NATION.search(text or ""))


def sentence_encoder(name: str = ENCODER, batch_size: int = BATCH_SIZE) -> Encoder:
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModel.from_pretrained(name).eval()

    def encode(texts: list[str]) -> np.ndarray:
        parts = []
        for start in range(0, len(texts), batch_size):
            batch = tokenizer(texts[start:start + batch_size], padding=True, truncation=True,
                              max_length=MAX_TOKENS, return_tensors="pt")
            with torch.no_grad():
                hidden = model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            parts.append(torch.nn.functional.normalize(pooled, dim=1).numpy())
        if not parts:
            return np.zeros((0, model.config.hidden_size), dtype=np.float32)
        return np.vstack(parts)

    return encode


def text_digest(texts: list[str], encoder_name: str) -> str:
    digest = hashlib.sha256(encoder_name.encode("utf-8"))
    for text in texts:
        digest.update(b"\x1f")
        digest.update(text.encode("utf-8"))
    return digest.hexdigest()


def embed(
    texts: list[str], encoder: Encoder, encoder_name: str = ENCODER, cache: Path | None = None
) -> np.ndarray:
    digest = text_digest(texts, encoder_name)
    if cache is not None:
        stamp = Path(cache).with_suffix(".sha256")
        if Path(cache).exists() and stamp.exists() and stamp.read_text().strip() == digest:
            return np.load(cache)
    vectors = np.asarray(encoder(texts), dtype=np.float32)
    if cache is not None:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, vectors)
        Path(cache).with_suffix(".sha256").write_text(digest + "\n", encoding="utf-8")
    return vectors


def by_image(frame: pd.DataFrame, images: pd.Index) -> pd.DataFrame:
    return frame.drop_duplicates("image_id").set_index("image_id").loc[images]


def raw_tag_matrix(rows: list[tuple], space: dict[str, int]) -> np.ndarray:
    matrix = np.zeros((len(rows), len(space)), dtype=np.float32)
    for i, row in enumerate(rows):
        for tag in row:
            matrix[i, space[tag.strip()]] = 1.0
    return matrix


def condition_pairs(names: list[str]) -> list[tuple[str, str]]:
    return [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]


def pair_similarity(
    frames: dict[str, pd.DataFrame], embeddings: dict[tuple[str, str], np.ndarray]
) -> pd.DataFrame:
    names = list(frames)
    vocabulary = sorted({tag.strip() for frame in frames.values()
                         for row in frame["perceptions"] for tag in row if tag.strip()})
    space = {tag: j for j, tag in enumerate(vocabulary)}
    options = list(FORM_OPTIONS)
    picked = {name: [tuple(tag for tag in row if tag.strip()) for row in frame["perceptions"]]
              for name, frame in frames.items()}
    raw = {name: raw_tag_matrix(rows, space) for name, rows in picked.items()}
    form = {name: indicator_matrix(frame["perceptions"], LEVEL, options)
            for name, frame in frames.items()}
    english = {name: np.array([language(text) == ENGLISH for text in frame["justification"]])
               for name, frame in frames.items()}
    parts = []
    for first, second in condition_pairs(names):
        a, b = frames[first], frames[second]
        tags = jaccard_rows(raw[first], raw[second])
        tagged = (raw[first].sum(axis=1) > 0) & (raw[second].sum(axis=1) > 0)
        ticked = (form[first].sum(axis=1) > 0) & (form[second].sum(axis=1) > 0)
        table = pd.DataFrame({
            "image_id": a.index,
            "first": first,
            "second": second,
            LABEL: (a["score"].to_numpy() == b["score"].to_numpy()).astype(float),
            TAGS: np.where(tagged, tags, np.nan),
            FORM: np.where(ticked, jaccard_rows(form[first], form[second]), np.nan),
            BOTH_ENGLISH: english[first] & english[second],
        })
        for field in FIELDS:
            table[field] = cosine_rows(embeddings[first, field], embeddings[second, field])
        parts.append(table)
    return pd.concat(parts, ignore_index=True)


def similarity_table(
    pairs: pd.DataFrame, n_boot: int = DEFAULT_BOOT, seed: int = DEFAULT_SEED
) -> pd.DataFrame:
    rows = []
    for (first, second), table in pairs.groupby(["first", "second"], sort=False):
        subsets = {EVERY_IMAGE: table, BOTH_ENGLISH: table[table[BOTH_ENGLISH]]}
        for subset, sub in subsets.items():
            for modality in MODALITIES:
                result = bootstrap_mean(sub[modality].to_numpy(dtype=float), n_boot, seed)
                rows.append({"first": first, "second": second, "subset": subset,
                             "modality": modality, "similarity": result["estimate"],
                             "lo": result["lo"], "hi": result["hi"], "n_images": result["n"]})
    return pd.DataFrame(rows)


def modality_contrasts(
    pairs: pd.DataFrame, n_boot: int = DEFAULT_BOOT, seed: int = DEFAULT_SEED
) -> pd.DataFrame:
    rows = []
    for (first, second), table in pairs.groupby(["first", "second"], sort=False):
        subsets = {EVERY_IMAGE: table, BOTH_ENGLISH: table[table[BOTH_ENGLISH]]}
        for subset, sub in subsets.items():
            gap = (sub["justification"] - sub["caption"]).to_numpy(dtype=float)
            result = bootstrap_mean(gap, n_boot, seed)
            rows.append({"first": first, "second": second, "subset": subset,
                         "contrast": "justification minus caption",
                         "difference": result["estimate"], "lo": result["lo"],
                         "hi": result["hi"], "n_images": result["n"]})
    return pd.DataFrame(rows)


def pair_contrasts(
    pairs: pd.DataFrame, own: tuple[str, str], n_boot: int = DEFAULT_BOOT,
    seed: int = DEFAULT_SEED,
) -> pd.DataFrame:
    wide = {key: table.set_index("image_id")
            for key, table in pairs.groupby(["first", "second"], sort=False)}
    between = wide.get(own) if own in wide else wide.get(own[::-1])
    others = [table for key, table in wide.items() if set(key) != set(own)]
    rows = []
    if between is None or not others:
        return pd.DataFrame(rows)
    for subset in (EVERY_IMAGE, BOTH_ENGLISH):
        for modality in MODALITIES:
            images = between.index
            for table in others:
                images = images.intersection(table.index)
            if subset == BOTH_ENGLISH:
                keep = between.loc[images, BOTH_ENGLISH]
                for table in others:
                    keep &= table.loc[images, BOTH_ENGLISH]
                images = images[keep.to_numpy()]
            reference = np.mean([table.loc[images, modality].to_numpy(dtype=float)
                                 for table in others], axis=0)
            gap = between.loc[images, modality].to_numpy(dtype=float) - reference
            result = bootstrap_mean(gap, n_boot, seed)
            rows.append({"subset": subset, "modality": modality,
                         "contrast": "between the personas minus persona and no persona",
                         "difference": result["estimate"], "lo": result["lo"],
                         "hi": result["hi"], "n_images": result["n"]})
    return pd.DataFrame(rows)


def language_table(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, frame in frames.items():
        for field in FIELDS:
            texts = frame[field].tolist()
            found = [language(text) for text in texts]
            rows.append({
                "condition": name, "field": field, "n_annotations": int(len(texts)),
                "portuguese": float(np.mean([code == PORTUGUESE for code in found])),
                "names_a_nation": float(np.mean([names_a_nation(text) for text in texts])),
                "words": float(np.mean([len(_WORD.findall(text or "")) for text in texts])),
            })
    return pd.DataFrame(rows)
