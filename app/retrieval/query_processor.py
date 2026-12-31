"""Optional query rewriting for ambiguous queries and conversational follow-ups."""

from __future__ import annotations

import re
from typing import Any, Optional

from app.logging_config import get_logger

logger = get_logger("retrieval.query_processor")

_FOLLOWUP_PRONOUNS = re.compile(r"\b(it|its|this|that|these|those|they|them|their)\b", re.IGNORECASE)


def needs_rewriting(query: str, history: Optional[list[dict[str, str]]] = None) -> bool:
    """Heuristic check for whether a query likely depends on conversation history."""
    if not history:
        return False
    stripped = query.strip()
    if len(stripped.split()) <= 4 and _FOLLOWUP_PRONOUNS.search(stripped):
        return True
    if _FOLLOWUP_PRONOUNS.search(stripped) and len(stripped.split()) <= 10:
        return True
    return False


class QueryProcessor:
    """Optionally rewrites follow-up queries while preserving the original query."""

    def __init__(self, llm: Any = None, enabled: bool = False):
        self.llm = llm
        self.enabled = enabled

    def process(
        self,
        query: str,
        history: Optional[list[dict[str, str]]] = None,
    ) -> tuple[str, Optional[str]]:
        """Return `(effective_query, rewritten_query_or_none)`.

        Always preserves the original query; rewriting only runs when enabled
        and an LLM client is available.
        """
        original = query.strip()
        if not self.enabled or not self.llm or not needs_rewriting(original, history):
            return original, None

        recent = (history or [])[-2:]
        history_text = "\n".join(
            f"{m.get('role', 'user')}: {m.get('content', '')[:300]}"
            for m in recent
        )
        prompt = (
            "Rewrite the follow-up question into a concise standalone search query "
            "using the conversation context. Output ONLY the rewritten question.\n\n"
            f"Conversation:\n{history_text}\n\n"
            f"Follow-up question: {original}\n"
            "Standalone question:"
        )
        try:
            rewritten = str(self.llm.invoke(prompt)).strip().splitlines()[0].strip()
            if rewritten and 2 <= len(rewritten.split()) <= 40:
                return rewritten, rewritten
        except Exception as exc:
            logger.warning("Query rewriting failed; using original query: %s", exc)
        return original, None
