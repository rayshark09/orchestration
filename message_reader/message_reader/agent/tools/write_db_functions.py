"""
Logique des deux outils d'écriture. Principes :

- Le serveur est l'autorité : il revalide tout (ValidOrder est déjà validé par Pydantic à
  l'entrée, on revérifie ici ce qui dépend de la base) et calcule unit_price, total_amount,
  payment_status, created_at.
- Idempotence : un rejeu (même conversation + même message déclencheur) renvoie
  l'objet existant avec already_existed=True, sans effet de bord.
- Effets de bord garantis par le code, dans la MÊME transaction que l'écriture :
  curseur last_processed_message, Notification, WorkflowRun.
"""
import json
import time
from decimal import Decimal

from django.db import IntegrityError, transaction
from django.shortcuts import get_object_or_404

from agent.models import (
    Conversation,
    Message,
    Notification,
    NotificationContent,
    Order,
    OrderItem,
    OrderWarning,
    Product,
    WorkflowRun,
)
from agent.schema.tools import (
    CreateOrderInput,
    CreateOrderOutput,
    CreateOrderWarningInput,
    CreateOrderWarningOutput,
    ErrorCode,
    ToolResponse,
    fail,
    ok,
)
from agent.schema.validation import ValidOrder

MAX_PAYLOAD_BYTES = 50_000  # garde-fou : un LLM ne doit pas pouvoir stocker n'importe quoi


class _Reject(Exception):
    def __init__(self, code: ErrorCode, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


# ---------------------------------------------------------------------------
# Helpers communs
# ---------------------------------------------------------------------------
def _elapsed_ms(started: float) -> int:
    return int((time.monotonic() - started) * 1000)


def _log_run(conv_id, outcome: str, started: float,  model: str,error: str = "") -> None:
    WorkflowRun.objects.create(
        conversation_id=conv_id,
        step=WorkflowRun.Step.WRITE,
        outcome=outcome,
        duration_ms=_elapsed_ms(started),
        model=model,
        error=error,
    )


def _advance_cursor(conv: Conversation, last_processed_message_id: str) -> None:
    """Fait avancer last_processed_message, jamais en arrière."""
    current = conv.last_processed_message
    if current is None or current.id != last_processed_message_id:
        conv.last_processed_message = get_object_or_404(
            Message,
            pk=last_processed_message_id
        )
        conv.save(update_fields=["last_processed_message"])





# ---------------------------------------------------------------------------
# create_order
# ---------------------------------------------------------------------------
def _order_output(order: Order, already_existed: bool) -> CreateOrderOutput:
    return CreateOrderOutput(
        order_id=str(order.id),
        total_amount=order.total_amount,
        payment_status=order.payment_status,
        already_existed=already_existed,
    )


def _insert_order(inp: ValidOrder, conv_id,
                  last_processed_message_id, started: float, model):
    """À exécuter dans transaction.atomic(). Renvoie (order, already_existed)."""
    vo = inp

    # Verrou par conversation : sérialise deux workflows concurrents sur la même conversation.
    conv = Conversation.objects.select_for_update().get(pk=conv_id)
    idempotency_key=f"{conv.id}:{last_processed_message_id}"

    existing = Order.objects.filter(idempotency_key=idempotency_key).first()
    if existing:
        return existing, True

    # Le client enregistré est déterminé par la conversation, pas par le LLM.
    if vo.customer_id is not None and vo.customer_id != conv.customer.id:
        raise _Reject(ErrorCode.VALIDATION_FAILED, "customer_id incohérent avec la conversation")
    
    # Chaque SKU doit exister ET être actif.
    skus = [i.product_sku for i in vo.items]
    products = {p.sku: p for p in Product.objects.filter(sku__in=skus, is_active=True)}
    for idx, item in enumerate(vo.items):
        if item.product_sku not in products:
            raise _Reject(ErrorCode.VALIDATION_FAILED, f"ligne {idx} : produit inconnu ou inactif")

    # Montants calculés côté serveur, prix unitaires lus en base.
    subtotal = sum((products[i.product_sku].price * i.quantity for i in vo.items), Decimal("0"))
    if vo.discount > subtotal:
        raise _Reject(ErrorCode.VALIDATION_FAILED, "discount supérieur au sous-total")
    total = subtotal - vo.discount


    order = Order.objects.create(
        conversation=conv,
        customer=conv.customer,
        customer_nom=vo.customer_nom,
        customer_prenom=vo.customer_prenom,
        customer_phone=vo.customer_phone or "",
        customer_email=vo.customer_email or "",
        customer_address=vo.customer_address or "",
        status=vo.status,
        total_amount=total,
        discount=vo.discount,
        cancel_reason=vo.cancel_reason or "",
        idempotency_key=idempotency_key,
    )
    OrderItem.objects.bulk_create(
        [
            OrderItem(
                order=order,
                product=products[i.product_sku],
                quantity=i.quantity,
                unit_price=products[i.product_sku].price,  # prix figé à la commande
            )
            for i in vo.items
        ]
    )

    _advance_cursor(conv, last_processed_message_id)

    content = NotificationContent.objects.create(
        type=NotificationContent.Type.ORDER_CREATED,
        order=order,
        conversation=conv
    )

    Notification.objects.create(
        content=content, conversation=conv
    )
    _log_run(conv.id, WorkflowRun.Outcome.SUCCESS, started, model=model)

    return order, False


def insert_order(inp: CreateOrderInput, last_processed_message_id, model) -> ToolResponse[CreateOrderOutput]:
    started = time.monotonic()
    vo = inp

    conv = get_object_or_404(
        Conversation,
        pk=vo.conversation_id,
    )
    if conv is None:
        return fail(ErrorCode.NOT_FOUND, "conversation introuvable")  

    # Chemin rapide d'idempotence (rejeu) : aucun effet de bord.
    idempotency_key = f"{conv.id}:{last_processed_message_id}"
    existing = Order.objects.filter(idempotency_key=idempotency_key).first()
    if existing:
        return ok(_order_output(existing, True))

    try:
        with transaction.atomic():
            order, existed = _insert_order(inp=vo, conv_id=conv.id, 
                last_processed_message_id=last_processed_message_id, started=started, model=model)
    except _Reject as r:
        with transaction.atomic():
            _log_run(conv.id, WorkflowRun.Outcome.ERROR, started, error=r.code.value, model=model)
        return fail(r.code, r.message)
    except IntegrityError:
        # Course entre deux workflows : l'autre a gagné → on renvoie sa commande.
        existing = Order.objects.filter(idempotency_key=idempotency_key).first()
        if existing:
            return ok(_order_output(existing, True))
        # Sinon : une contrainte de base a été violée, rejouer ne servirait à rien.
        with transaction.atomic():
            _log_run(conv.id, WorkflowRun.Outcome.ERROR, started, error="db_constraint", model=model)
        return fail(ErrorCode.VALIDATION_FAILED, "contrainte de base violée")

    return ok(_order_output(order, existed))


# ---------------------------------------------------------------------------
# create_order_warning
# ---------------------------------------------------------------------------
def insert_order_warning(inp: CreateOrderWarningInput, last_processed_message_id,
                         model) -> ToolResponse[CreateOrderWarningOutput]:
    started = time.monotonic()

    if len(json.dumps(inp.partial_payload, default=str)) > MAX_PAYLOAD_BYTES:
        return fail(ErrorCode.INVALID_INPUT, "partial_payload trop volumineux")

    conv = get_object_or_404(
        Conversation,
        pk=inp.conversation_id,
    )

    # Dédoublonne en conservant l'ordre.
    missing = list(dict.fromkeys(inp.missing_fields))

    def existing_warning():
        return OrderWarning.objects.filter(conversation=conv).first()

    def reply(warning: OrderWarning, existed: bool):
        return ok(
            CreateOrderWarningOutput(warning_id=str(warning.id), already_existed=existed)
        )
    w = existing_warning()
    if w is not None:
        return reply(w, True)

    try:
        with transaction.atomic():
            conv = Conversation.objects.select_for_update().get(pk=conv.id)
            warning = OrderWarning.objects.create(
                conversation=conv,
                partial_payload=json.dumps(inp.partial_payload),
                missing_fields=json.dumps(missing),
            )
            _advance_cursor(conv, last_processed_message_id=last_processed_message_id)
            content = NotificationContent.objects.create(
                type=NotificationContent.Type.ORDER_WARNING,
                order_warning=warning,
                conversation=conv
            )

            Notification.objects.create(
                content=content, conversation=conv
            )
            _log_run(conv.id, WorkflowRun.Outcome.INCOMPLETE, started, model=model)
    except IntegrityError as e:
        raise e
        with transaction.atomic():
            _log_run(conv.id, WorkflowRun.Outcome.ERROR, started, error="db_constraint", model=model)
        return fail(ErrorCode.VALIDATION_FAILED, "contrainte de base violée")

    return reply(warning, False)