from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StarkDocument:
    doc_id: str
    node_type: str
    text: str
    attributes: dict[str, object]


@dataclass(frozen=True)
class StarkRelation:
    src: str
    relation: str
    dst: str


class StarkKARPipeline:
    """Skeleton for KAR-style STaRK experiments.

    STaRK requires a textual document store, an entity/node id mapping, KG edges,
    an embedding index, and dataset-specific document structures. This class is
    intentionally small until the concrete STaRK data layout is available.
    """

    def __init__(self) -> None:
        raise NotImplementedError(
            "KAR/STaRK support needs the STaRK document store and KG files. "
            "Use this module as the extension point for entity parsing, neighbor propagation, "
            "document-based relation filtering, and knowledge-aware generation."
        )

