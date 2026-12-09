from __future__ import annotations

import re
from decimal import Decimal
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from agent.schema.extraction import ExtractedIdentity, OrderStatusHint


_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class ValidOrderItem(_Base):
    product_sku: str = Field(min_length=1)
    quantity: int = Field(ge=1)


class ValidOrder(_Base):
    conversation_id: str
    customer_id: str | None = None

    customer_nom: str = Field(min_length=1)
    customer_prenom: str = Field(min_length=1)
    customer_phone: str | None = None
    customer_email: str | None = None
    customer_address:str | None = None

    items: list[ValidOrderItem] = Field(min_length=1)
    discount: Decimal = Field(default=Decimal("0"), ge=0)
    status: Literal["in_progress", "cancelled"] = "in_progress"
    cancel_reason: str | None = None

    @field_validator("customer_email")
    @classmethod
    def _check_email(cls, v):
        if v is not None and not _EMAIL_RE.match(v):
            raise ValueError("email invalide")
        return v

    @field_validator("customer_phone")
    @classmethod
    def _check_phone(cls, v):
        # Le numéro de téléphone doit être au format international, avec un préfixe "+" et entre 6 et 15 chiffres.
        if v is not None and not 6 <= len(v.lstrip("+")) <= 15:
            raise ValueError("téléphone invalide")
        return v

    @model_validator(mode="after")
    def _business_rules(self):
        # Contact obligatoire pour un visiteur (la session de chat expire).
        if self.customer_id is None and not (self.customer_phone or self.customer_email):
            raise ValueError("contact manquant : téléphone ou email requis")
        # Motif obligatoire si annulation.
        if self.status == "cancelled" and not self.cancel_reason:
            raise ValueError("cancel_reason requis si la commande est annulée")
        # Un même produit ne doit pas apparaître deux fois (contrainte unique en base).
        skus = [i.product_sku for i in self.items]
        if len(skus) != len(set(skus)):
            raise ValueError("produit en double dans les lignes")
        return self