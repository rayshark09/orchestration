"""
Logique métier des deux outils de lecture. Fonctions synchrones et pures côté MCP :
elles prennent des schémas Pydantic, renvoient une ToolResponse, et n'écrivent rien.
Testables sans serveur MCP (django.test.TestCase suffit).
"""
from django.db.models import Q

from agent.models import Conversation, Message, Product, SenderIdentity
from agent.schema.tools import (
    CounterpartInfo,
    ConversationView,
    ErrorCode,
    GetConversationInput,
    MessageView,
    ProductListing,
    ProductView,
    ToolResponse,
    fail,
    noop,
    ok,
)


def _counterpart(conv: Conversation) -> CounterpartInfo:
    if conv.customer_id:
        c = conv.customer
        return CounterpartInfo(
            type="customer",
            id=c.id,
        )
    return CounterpartInfo(type="visitor", id=conv.engagedVisitor.id)


def _role(sender_type: str) -> str:
    return "employee" if sender_type == SenderIdentity.SenderType.EMPLOYEE else "client"


def fetch_conversation(inp: GetConversationInput) -> ToolResponse[ConversationView]:
    try:
        conv = Conversation.objects.select_related("employee", "engagedVisitor", "customer").get(
            pk=inp.conversation_id
        )
    except Conversation.DoesNotExist:
        return fail(ErrorCode.NOT_FOUND, "conversation introuvable")

    all_messages = Message.objects.filter(conversation=conv).order_by("sent_at", "id")

    # Dernier message de la conversation.
    latest = all_messages.order_by("-sent_at", "-id").first()
    if latest is None or latest.id == conv.last_processed_message_id:
        return noop()

    # Par défaut on renvoie TOUTE la conversation : l'accord peut s'étendre sur plusieurs
    # messages déjà traités. `after_message_id` ne sert qu'à restreindre explicitement.
    qs = all_messages
    if inp.after_message_id is not None:
        try:
            ref = all_messages.get(pk=inp.after_message_id)
        except Message.DoesNotExist:
            return fail(ErrorCode.INVALID_INPUT, "after_message_id n'appartient pas à cette conversation")
        qs = qs.filter(Q(sent_at__gt=ref.sent_at))

    messages = [
        MessageView(id=m.id, role=_role(m.sender.sender_type), content=m.content ) #sent_at=m.sent_at
        for m in qs
    ]
    if not messages:
        return noop()

    view = ConversationView(
        conversation_id=conv.id,
        employee=conv.employee.id,
        counterpart=_counterpart(conv),
        customer_id=conv.customer.id if conv.customer else None,
        messages=messages,
        last_processed_message_id=latest.id,
    )
    return ok(view)


def fetch_products() -> ToolResponse[ProductListing]:
    """Tout le catalogue, y compris is_active=False."""
    products = list(Product.objects.all())
    if not products:
        return fail(ErrorCode.NOT_FOUND, "catalogue vide", retryable=False)

    listing = ProductListing(
        products=[
            ProductView(
                sku=p.sku,
                title=p.title,
                description=p.description or None,
                price=p.price,
                category=p.category or None,
                is_active=p.is_active,
            )
            for p in products
        ]
    )
    return ok(listing)
