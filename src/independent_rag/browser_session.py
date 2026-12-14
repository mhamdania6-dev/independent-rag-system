
"""Browser-tab and page-instance identity component for HYRAG."""

from pathlib import Path
from typing import Any

import streamlit.components.v1 as components


PROJECT_ROOT = Path(__file__).resolve().parents[2]
COMPONENT_DIRECTORY = PROJECT_ROOT / "browser_component"

IDENTIFIER_LENGTH = 32
VALID_IDENTIFIER_CHARACTERS = frozenset("0123456789abcdef")


_browser_identity_component = components.declare_component(
    "hyrag_browser_tab_identity",
    path=str(COMPONENT_DIRECTORY),
)


def _is_valid_identifier(value: Any) -> bool:
    """Check whether an identifier is a 32-character lowercase UUID hex."""

    return (
        isinstance(value, str)
        and len(value) == IDENTIFIER_LENGTH
        and all(
            character in VALID_IDENTIFIER_CHARACTERS
            for character in value
        )
    )


def get_browser_tab_identity() -> dict[str, str] | None:
    """
    Return the browser tab ID and the current page-instance ID.

    The tab ID persists across refreshes. The page-instance ID must
    change whenever the browser component is loaded again.
    """

    result = _browser_identity_component(
        default=None,
        key="hyrag_browser_tab_identity",
    )

    if result is None or not isinstance(result, dict):
        return None

    if result.get("error"):
        raise RuntimeError(result["error"])

    tab_id = result.get("tab_id")
    page_instance_id = result.get("page_instance_id")

    if not _is_valid_identifier(tab_id):
        return None

    if not _is_valid_identifier(page_instance_id):
        return None

    return {
        "tab_id": tab_id,
        "page_instance_id": page_instance_id,
    }
