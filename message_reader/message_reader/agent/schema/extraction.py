"""
Schémas Pydantic (v2) du workflow, en trois couches :

1. Extraction  : ce que le LLM extracteur produit. Tolérant (tout est optionnel).
"""

from __future__ import annotations

import re
from decimal import Decimal
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator



def _normalize_phone(value: str | None) -> str | None:
    """Garde les chiffres et un éventuel '+' initial ; None si vide."""
    if value is None:
        return None
    cleaned = re.sub(r"[^\d+]", "", value.strip())
    if cleaned.startswith("+"):
        cleaned = "+" + cleaned[1:].replace("+", "")
    else:
        cleaned = cleaned.replace("+", "")
    return cleaned or None


class _Base(BaseModel):
    # extra="forbid" : si le LLM invente un champ, on le détecte au lieu de l'ignorer.
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)



class ExtractedIdentity(_Base):
    customer_nom: str | None = Field(None, description="Nom de famille du client, tel qu'il l'a donné.")
    customer_prenom: str | None = Field(None, description="Prénom du client, tel qu'il l'a donné.")
    customer_phone: str | None = Field(None, description="Numéro de téléphone donné par le client.")
    customer_email: str | None = Field(None, description="Adresse e-mail donnée par le client.")
    customer_address: str | None = Field(None, description="Adresse donnée par le client.")

    @field_validator("customer_nom", "customer_prenom", "customer_email", mode="before")
    @classmethod
    def _empty_to_none(cls, v):
        # supprime les valeurs vides ou incinnues.
        if isinstance(v, str) and v.strip().lower() in {"", "inconnu", "n/a", "null", "none"}:
            return None
        return v

    @field_validator("customer_phone", mode="before")
    @classmethod
    def _clean_phone(cls, v):
        # normalise le numéro de téléphone (supprime les espaces, garde les chiffres et un '+' initial).
        return _normalize_phone(v) if isinstance(v, str) else v


class ExtractedItem(_Base):
    product_mention: str | None = Field(
        None,
        description="Le produit tel que le client l'a formulé (ex. 'la grande boîte'). "
        "Ne PAS inventer de SKU.",
    )
    product_description: str | None = Field(
        None,
        description="Courte description du produit visé, reconstituée depuis la conversation "
        "(taille, couleur, usage, prix évoqué, etc.). Uniquement ce qui est dit ou "
        "clairement impliqué. Une phrase maximum.",
    )
    quantity: int | None = Field(None, description="Quantité demandée, si elle est explicite.")

    # Nettoyage
    @field_validator("product_mention", "product_description", mode="before")
    @classmethod
    def _clean_text(cls, v):
        if not isinstance(v, str):
            return v
        v = v.strip()
        if v.lower() in {"", "inconnu", "n/a", "null", "none"}:
            return None
        return v[:300]



class OrderStatusHint(str, Enum):
    IN_PROGRESS = "in_progress"
    CANCELLED = "cancelled"


class ExtractedOrder(_Base):
    identity: ExtractedIdentity = Field(default_factory=ExtractedIdentity)
    items: list[ExtractedItem] = Field(default_factory=list)
    discount: Decimal | None = Field(None, description="Remise convenue, en montant, si mentionnée.")
    status: OrderStatusHint | None = Field(
        None, description="'cancelled' seulement si le client annule explicitement."
    )
    cancel_reason: str | None = Field(None, description="Motif d'annulation, si annulation.")
    ambiguities: list[str] = Field(
        default_factory=list,
        description="Points flous ou contradictoires repérés dans la conversation.",
    )


# ===========================================================================
# (sortie du LLM extracteur)
# ===========================================================================
class ExtractionResult(_Base):
    """Racine de la sortie de l'extracteur (à utiliser comme schéma de structured output)."""
    conversation_id: str = Field(
        description="L'id de la conversation retourné lors de l'appel de l'outil get_conversation"
        )
    employee_id: str = Field(
        description="L'id de l'employee qui participe à la conversation retourné lors de l'appel de" \
        "l'outil get_conversation"
    )

    counterpart_type: Literal["visitor", "customer"]

    counterpart_id: str = Field(
        description="L'id du client qui participe à la conversation retourné lors de l'appel de " \
        "l'outil get_conversation"
    )

    last_processed_message: str = Field(
        description="L'id du dernier message a traité, cet id est retourné lors de l'appel" \
        "de l'outil get_conversation"
    )

    customer_id: str | None = Field(
        description="Est definit seulement si le client est enregistré dans la database"
    )

    has_order_intent: bool = Field(
        description="True si la conversation contient un accord ou une demande de commande."
    )
    order: ExtractedOrder | None = Field(
        None, description="Null si has_order_intent est False."
    )

    @model_validator(mode="after")
    def _coherent(self):
        if self.has_order_intent and self.order is None:
            self.order = ExtractedOrder()  # intention détectée mais rien d'extrait → tout manquera
        if not self.has_order_intent:
            self.order = None
        return self