from __future__ import annotations

import re
from decimal import Decimal
from enum import Enum
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from agent.schema.extraction import ExtractedIdentity, OrderStatusHint
from agent.schema.validation import ValidOrder

class _Base(BaseModel):
    #si le LLM invente un champ, on le détecte au lieu de l'ignorer.
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

class MatchStatus(str, Enum):
    MATCHED = "matched"
    AMBIGUOUS = "ambiguous"
    NOT_FOUND = "not_found"


class ResolvedItem(_Base):
    product_mention: str | None = None
    product_description: str | None = None
    quantity: int | None = None
    product_sku: str | None = None
    match_status: MatchStatus = MatchStatus.NOT_FOUND
    candidates: list[str] = Field(default_factory=list)  # SKUs candidats si ambigu


class OrderCandidate(_Base):
    """Entrée de l'outil de tri : extraction + contexte + résolution produit."""
    conversation_id: str
    customer_id: str
    identity: ExtractedIdentity
    items: list[ResolvedItem]
    discount: Decimal | None = None
    status: OrderStatusHint | None = None
    cancel_reason: str | None = None
    ambiguities: list[str] = Field(default_factory=list)


# ===========================================================================
# Sortie de l'outil de tri
# ===========================================================================
class TriageOutcome(str, Enum):
    COMPLETE = "complete"
    INCOMPLETE = "incomplete"
    NO_ORDER = "no_order"


class TriageResult(_Base):
    outcome: TriageOutcome
    valid_order: ValidOrder | None = None
    partial_payload: dict | None = None
    missing_fields: list[str] = Field(default_factory=list)