"""Synthetic Vietnamese document generation, HTML/Playwright rendering, and augmentation."""

from typing import Any

from .augment import DocumentAugmentor, generate_negative_image
from .domains import (
    ALL_DOMAINS,
    DOMAIN_GROUPS,
    UNSEEN_VAL_DOMAINS,
    DocumentSpec,
    build_part1_schema_and_gt,
    build_part2_gt,
    generate_domain_spec,
    make_counterfactual_erased_spec,
)
from .templates import ALL_THEMES, HtmlRenderer, render_document_html
from .vi_faker import ViFaker

__all__ = [
    "ALL_DOMAINS",
    "ALL_THEMES",
    "DOMAIN_GROUPS",
    "PUBLIC_SOURCES",
    "UNSEEN_VAL_DOMAINS",
    "DocumentAugmentor",
    "DocumentSpec",
    "HtmlRenderer",
    "ViFaker",
    "build_part1_schema_and_gt",
    "build_part2_gt",
    "generate_domain_spec",
    "generate_negative_image",
    "import_public_datasets",
    "make_counterfactual_erased_spec",
    "render_document_html",
]


def __getattr__(name: str) -> Any:
    # Lazy import avoids runpy RuntimeWarning when running `python -m src.datagen.import_public`
    if name in ("PUBLIC_SOURCES", "import_public_datasets"):
        from .import_public import PUBLIC_SOURCES, import_public_datasets

        return PUBLIC_SOURCES if name == "PUBLIC_SOURCES" else import_public_datasets
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
