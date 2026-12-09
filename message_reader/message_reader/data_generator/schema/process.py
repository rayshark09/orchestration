from pydantic import BaseModel, ConfigDict, Field, field_validator
from decimal import Decimal
from typing import Any
import threading
from dataclasses import dataclass, field

class OrderItemGroundTruth(BaseModel):
    """Représentation des données de vérité terrain pour un item de commande simulée."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    product_id: str = Field(..., description="Identifiant unique du produit.")
    sku: str = Field(..., description="SKU du produit.")
    title: str = Field(..., description="Titre ou nom du produit.")
    quantity: int | None = Field(None, description="Quantité commandée.")
    unit_price: Decimal = Field(..., description="Prix unitaire du produit.")


class OrderGroundTruth(BaseModel):
    """Représentation des données de vérité terrain pour une commande simulée."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    customer_nom: str | None = Field(None, description="Nom de famille du client.")
    customer_prenom: str| None  = Field(None, description="Prénom du client.")
    customer_phone: str | None = Field(None, description="Numéro de téléphone du client.")
    customer_email: str | None = Field(None, description="Adresse e-mail du client.")
    customer_address: str | None = Field(None, description="Adresse postale du client.")

    items: list[OrderItemGroundTruth] | list[Any] = Field(
        default_factory=list,
        description="Liste des items de la commande.",
    )
    total_amount: Decimal | None = Field(
        None,
        description="Montant total de la commande.",
    )


class ConversationGroundTruth(BaseModel):
    """Représentation des données de vérité terrain pour une conversation simulée."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    conversation_id: str = Field(..., description="Identifiant unique de la conversation.")
    
    outcome: str = Field(..., 
            description="Résultat attendu de la conversation (ex: 'complete_order', 'incomplete_order', 'ask_info').")
    
    scenario: str = Field(..., description="""Scénario de la conversation. La conversation entre 
    client et l'agent est simulée selon ce scénario. Par exemple pour une commande directe le client
    va droit au pas de detour, par contre pour un scenario quantite manquante le client commande 
     mais ne precise pas le nombre d'article pour au moins un produit""")
    
    message_count: int = Field(
        ..., description="Nombre de messages dans la conversation."
    )
    
    order_ground_truth: OrderGroundTruth = Field(
        ..., description="Données de vérité terrain pour la commande associée."
    )



class LLMMessageItem(BaseModel):
    """Schéma d'un message individuel retourné par le LLM."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    id: str = Field(..., min_length=1, max_length=50, description="Identifiant du message, ex. M-CONV00001-001")
    sender_id: str = Field(
        ...,
        min_length=1,
        max_length=50,
        description="Identifiant SenderIdentity autorisé, ex. SI-C00001 ou SI-E00001",
    )
    content: str = Field(..., min_length=1, description="Contenu textuel non vide du message")

    @field_validator("id", "sender_id", "content")
    @classmethod
    def _ensure_non_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Le champ ne peut pas être vide ou composé uniquement d'espaces.")
        return value.strip()


class LLMConversationMessagesResponse(BaseModel):
    """Schéma global de la réponse JSON retournée par le LLM pour une conversation."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    conversation_id: str = Field(..., min_length=1, max_length=50, description="ID de la conversation, ex. CONV-00001")
    messages: list[LLMMessageItem] = Field(..., min_length=1, description="Liste ordonnée des messages")

    @field_validator("conversation_id")
    @classmethod
    def _ensure_conv_id_non_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("conversation_id ne peut pas être vide.")
        return value.strip()


@dataclass
class RunRegistry:
    """Enregistre uniquement les identifiants créés pendant le run courant."""

    visitor_ids: list[str] = field(default_factory=list)
    customer_ids: list[str] = field(default_factory=list)
    employee_ids: list[str] = field(default_factory=list)
    sender_identity_ids: list[str] = field(default_factory=list)
    product_ids: list[str] = field(default_factory=list)
    conversation_ids: list[str] = field(default_factory=list)
    message_ids: list[str] = field(default_factory=list)
    failed_conversation_ids: list[str] = field(default_factory=list)
    ground_truths: dict[str, dict[str, Any]] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def add_messages(self, msg_ids: list[str]) -> None:
        with self.lock:
            self.message_ids.extend(msg_ids)

    def record_ground_truth(self, conv_id: str, gt: dict[str, Any]) -> None:
        with self.lock:
            self.ground_truths[conv_id] = gt