"""
Contrat des outils du workflow (signatures, enveloppe de retour, prompts conducteurs).

Outils exposés à l'orchestrateur :
  MCP lecture  : get_conversation, list_products
  Sous-agent   : extract_order        (LLM extracteur, AUCUN outil d'écriture)
  Local        : triage_order         (fonction pure et déterministe)
  MCP écriture : create_order, create_order_warning

Ce que le code garantit (jamais confié au LLM) : curseur last_processed_message,
Notification, WorkflowRun, calcul de unit_price / total_amount / payment_status.

Règle sur `next_step` : il est généré par le code à partir du statut et du type de
résultat uniquement. Il ne contient JAMAIS de contenu issu des messages (texte non fiable).
"""
from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from enum import Enum
from uuid import UUID
from typing import Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agent.schema.validation import ValidOrder
from agent.schema.extraction import ExtractionResult
from agent.schema.resolution import OrderCandidate, TriageResult, MatchStatus


T = TypeVar("T")


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


# ===========================================================================
# Enveloppe commune
# ===========================================================================
class ErrorCode(str, Enum):
    INVALID_INPUT = "invalid_input"          # arguments mal formés
    NOT_FOUND = "not_found"                  # conversation / produit introuvable
    VALIDATION_FAILED = "validation_failed"  # revalidation serveur (ValidOrder) échouée
    INTERNAL = "internal"                    # erreur inattendue (base, réseau…)


class ToolError(_Base):
    code: ErrorCode
    message: str
    retryable: bool = False


class ToolResponse(BaseModel, Generic[T]):
    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "noop", "error"]
    data: T | None = None
    error: ToolError | None = None


def ok(data: T) -> ToolResponse[T]:
    return ToolResponse(status="ok", data=data)


def noop(data: T | None = None) -> ToolResponse[T]:
    return ToolResponse(status="noop", data=data)


def fail(code: ErrorCode, message: str, retryable: bool = False) -> ToolResponse:
    return ToolResponse(
        status="error",
        error=ToolError(code=code, message=message, retryable=retryable),
    )


# ===========================================================================
# 1. get_conversation 
# ===========================================================================
class GetConversationInput(_Base):
    conversation_id: str
    after_message_id: str | None = Field(
        None, description="Ne renvoyer que les messages postérieurs à celui-ci."
    )


class CounterpartInfo(_Base):
    type: Literal["visitor", "customer"]
    id: str


class MessageView(_Base):
    id: str
    role: Literal["employee", "client"] = Field(
        description="employee si le message est envoyé par l'employee client si le message" \
        "est envoyé par un customer ou visitor"
        )
    content: str
    # sent_at: datetime


class ConversationView(_Base):
    conversation_id: str
    employee: str
    counterpart: CounterpartInfo
    last_processed_message_id: str
    customer_id: str | None
    messages: list[MessageView]


# Sortie : ToolResponse[ConversationView]  (status "noop" si aucun nouveau message)


# ===========================================================================
# 2. list_products  (MCP, lecture)
# ===========================================================================
class ListProductsInput(_Base):
    pass # assume un petit catalogue


class ProductView(_Base):
    sku: str
    title: str
    description: str | None = None
    price: Decimal
    category: str | None = None
    is_active: bool


class ProductListing(_Base):
    products: list[ProductView]


# Sortie : ToolResponse[ProductListing]


# ===========================================================================
# 3. extract_order  (sous-agent LLM extracteur)
# ===========================================================================
class ExtractOrderInput(_Base):
    conversation: ConversationView      

# Sortie : ExtractionResult


# ===========================================================================
# Résolution produit : étape de l'orchestrateur, pas un outil.
# ===========================================================================
class ResolveOrderInput(_Base):
    order: ExtractionResult
    catalogue: list[ProductView]

class ItemResolution(_Base):
    item_index: int = Field(ge=0, description="Position de la ligne dans extraction.order.items.")
    product_sku: str | None = Field(
        None, description="SKU choisi, présent dans le catalogue actif. Null si ambigu ou introuvable."
    )
    match_status: MatchStatus
    candidates: list[str] = Field(
        default_factory=list, description="SKUs plausibles, uniquement si match_status = ambiguous."
    )

    @model_validator(mode="after")
    def _coherent(self):
        # Normalise les incohérences fréquentes des LLM plutôt que de les laisser passer.
        if self.match_status is MatchStatus.MATCHED and not self.product_sku:
            self.match_status = MatchStatus.NOT_FOUND
        if self.match_status is not MatchStatus.MATCHED:
            self.product_sku = None
        if self.match_status is not MatchStatus.AMBIGUOUS:
            self.candidates = []
        return self


class ResolutionResult(_Base):
    """Schéma de sortie structurée du LLM à l'étape de résolution."""

    resolutions: list[ItemResolution] = Field(default_factory=list)


# sortie : list[ItemResolution]

# ===========================================================================
# 4. triage_order  (local, pure)
# ===========================================================================
class TriageOrderInput(_Base):
    candidate: OrderCandidate


# Sortie : ToolResponse[TriageResult]

# ===========================================================================
# 5. create_order 
# ===========================================================================
class CreateOrderInput(_Base):
    valid_order: ValidOrder


class CreateOrderOutput(_Base):
    order_id: str
    total_amount: Decimal
    payment_status: Literal["none", "partial", "complete"]
    already_existed: bool = False             # True si même idempotency_key


# Sortie : ToolResponse[CreateOrderOutput]


# ===========================================================================
# 6. create_order_warning 
# ===========================================================================
class CreateOrderWarningInput(_Base):
    conversation_id: str
    partial_payload: dict                     # TriageResult
    missing_fields: list[str] = Field(min_length=1)


class CreateOrderWarningOutput(_Base):
    warning_id: str
    already_existed: bool = False


# Sortie : ToolResponse[CreateOrderWarningOutput]


# ===========================================================================
# Réponse finale de l'orchestrateur (peut être consommée par le frontend)
# ===========================================================================
class WorkflowReply(_Base):
    status: Literal["created", "needs_review", "no_order", "up_to_date", "error"]
    conversation_id: str
    order_id: str | None = None
    warning_id: str | None = None
    missing_fields: list[str] = Field(default_factory=list)


# ===========================================================================
# Registre
# ===========================================================================
TOOL_REGISTRY: dict[str, tuple[type[BaseModel], type[BaseModel]]] = {
    "get_conversation": (GetConversationInput, ConversationView),
    "list_products": (ListProductsInput, ProductListing),
    "extract_order": (ExtractOrderInput, ExtractionResult),
    "triage_order": (TriageOrderInput, TriageResult),
    "create_order": (CreateOrderInput, CreateOrderOutput),
    "create_order_warning": (CreateOrderWarningInput, CreateOrderWarningOutput),
}
