"""
Outil de tri : fonction pure et déterministe (aucun accès base, aucun appel LLM).

    triage(candidate, catalogue) -> TriageResult

- COMPLETE   : toutes les règles passent → valid_order prêt pour create_order
- INCOMPLETE : au moins un champ manque ou est douteux → partial_payload + missing_fields
- NO_ORDER   : candidat entièrement vide, rien à faire valider

Les raisons détaillées sont dans partial_payload["issues"] = [{"field", "reason"}, ...].
Codes de raison : missing, invalid, not_found, ambiguous, unknown_sku, inactive, duplicate,
negative, exceeds_subtotal, exceeds_total, flagged_by_extractor, schema.

Seuls product_sku et match_status décident de la validité d'une ligne ;
product_mention et product_description ne servent que d'information pour l'humain.
"""
from decimal import Decimal

from pydantic import ValidationError

from agent.schema.resolution import (ResolvedItem, TriageOutcome, TriageResult, 
                OrderCandidate, MatchStatus)
from agent.schema.extraction import OrderStatusHint, _normalize_phone
from agent.schema.validation import (_EMAIL_RE, ValidOrder, ValidOrderItem)
from agent.schema.tools import (
    ErrorCode,
    ProductView,
    ToolError,
    ToolResponse,
    TriageOrderInput,
    ok,
)

# Une ambiguïté signalée par l'extracteur (contradiction, point flou) bloque la création
# automatique et envoie la commande en validation humaine. Mettre False pour l'ignorer.
AMBIGUITIES_BLOCK = True


class _Problems:
    def __init__(self) -> None:
        self.fields: list[str] = []
        self.issues: list[dict] = []

    def add(self, field: str, reason: str) -> None:
        if field not in self.fields:
            self.fields.append(field)
        self.issues.append({"field": field, "reason": reason})


def _item_has_content(it: ResolvedItem) -> bool:
    """Écarte les lignes totalement vides (bruit fréquent des LLM)."""
    return any([it.product_mention, it.product_description, it.quantity, it.product_sku])


def _loc_to_field(loc: tuple) -> str:
    if not loc:
        return "order"
    if loc[0] == "items" and len(loc) >= 3:
        return f"items[{loc[1]}].{loc[2]}"
    if loc[0] == "items":
        return "items"
    if loc[0] in ("customer_phone", "customer_email"):
        return "contact"
    return str(loc[0])


def _incomplete(candidate: OrderCandidate, problems: _Problems) -> TriageResult:
    payload = candidate.model_dump(mode="json")
    payload["issues"] = problems.issues
    return TriageResult(
        outcome=TriageOutcome.INCOMPLETE,
        partial_payload=payload,
        missing_fields=problems.fields,
    )

# we use state['cadidate'], [catalogue], [conversation_id], [conversation]
def triage(candidate:OrderCandidate, catalog:list[ProductView]) -> TriageResult:
    catalog = {p.sku: p for p in catalog}
    pb = _Problems()
    items = [it for it in candidate.items if _item_has_content(it)]
    identity = candidate.identity
    nom = (identity.customer_nom or "").strip()
    prenom = (identity.customer_prenom or "").strip()

    # Contacts : on ne garde que les valeurs exploitables.
    raw_phone = _normalize_phone(identity.customer_phone)
    phone = raw_phone if raw_phone and 6 <= len(raw_phone.lstrip("+")) <= 15 else None
    email = (identity.customer_email 
        if identity.customer_email and _EMAIL_RE.match(identity.customer_email) else None)
    contact_given = bool(raw_phone or identity.customer_email)

    # --- Candidat entièrement vide : rien à faire valider -------------------------------
    if not any(
        [items, nom, prenom, contact_given, candidate.discount,
         candidate.status, candidate.cancel_reason, candidate.ambiguities]
    ):
        return TriageResult(outcome=TriageOutcome.NO_ORDER)

    # --- Identité ----------------------------------------------------------------------
    if not nom:
        pb.add("customer_nom", "missing")
    if not prenom:
        pb.add("customer_prenom", "missing")
    if not (phone or email):
        pb.add("contact", "invalid" if contact_given else "missing")

    # --- Lignes ------------------------------------------------------------------------
    if not items:
        pb.add("items", "missing")

    seen: set[str] = set()
    lines: list[tuple[str, int, Decimal]] = []  # (sku, quantité, prix) des lignes valides
    all_resolved = bool(items)

    for i, it in enumerate(items):
        sku = (it.product_sku or "").strip() or None
        sku_field = f"items[{i}].product_sku"
        product: ProductView | None = None

        if it.match_status is MatchStatus.MATCHED and sku:
            product = catalog.get(sku)
            if product is None:
                pb.add(sku_field, "unknown_sku")
            elif not product.is_active:
                pb.add(sku_field, "inactive")
                product = None
            elif sku in seen:
                pb.add(sku_field, "duplicate")  # même produit deux fois : l'humain tranche
                product = None
            else:
                seen.add(sku)
        elif it.match_status is MatchStatus.AMBIGUOUS:
            pb.add(sku_field, "ambiguous")
        else:
            pb.add(sku_field, "not_found")

        qty_ok = it.quantity is not None and it.quantity >= 1
        if not qty_ok:
            pb.add(f"items[{i}].quantity", "missing" if it.quantity is None else "invalid")

        if product is not None and qty_ok:
            lines.append((product.sku, it.quantity, product.price))
        else:
            all_resolved = False

    # --- Statut et annulation ------------------------------------------------------------
    status = "cancelled" if candidate.status is OrderStatusHint.CANCELLED else "in_progress"
    cancel_reason = (candidate.cancel_reason or "").strip() or None
    if status == "cancelled" and not cancel_reason:
        pb.add("cancel_reason", "missing")
    if status != "cancelled":
        cancel_reason = None  # un motif sans annulation n'a pas de sens, on l'écarte

    # --- Montants (jamais extraits : total et prix viennent du catalogue) --------------------
    discount = candidate.discount if candidate.discount is not None else Decimal("0")
    money_ok = True
    if discount < 0:
        pb.add("discount", "negative")
        money_ok = False
    if money_ok and all_resolved and lines:
        subtotal = sum((price * qty for _, qty, price in lines), Decimal("0"))
        if discount > subtotal:
            pb.add("discount", "exceeds_subtotal")

    # --- Ambiguïtés signalées par l'extracteur ---------------------------------------------
    if AMBIGUITIES_BLOCK and candidate.ambiguities:
        pb.add("ambiguities", "flagged_by_extractor")

    if pb.fields:
        return _incomplete(candidate, pb)

    # --- Tout passe : on construit l'objet strict ---------------------------------------------
    try:
        valid = ValidOrder(
            conversation_id=candidate.conversation_id,
            customer_id=candidate.customer_id,
            customer_nom=nom,
            customer_prenom=prenom,
            customer_phone=phone,
            customer_email=email,
            items=[ValidOrderItem(product_sku=sku, quantity=qty) for sku, qty, _ in lines],
            discount=discount,
            status=status,
            cancel_reason=cancel_reason,
        )
    except ValidationError as err:
        # Filet de sécurité : une règle de ValidOrder non couverte ci-dessus.
        for e in err.errors():
            pb.add(_loc_to_field(tuple(e["loc"])), "schema")
        return _incomplete(candidate, pb)

    return TriageResult(outcome=TriageOutcome.COMPLETE, valid_order=valid)


# ---------------------------------------------------------------------------
# Enveloppe d'outil. Le catalogue est injecté par le wrapper du runtime
# (dernier résultat de list_products du run), jamais recopié par le LLM.
# ---------------------------------------------------------------------------
def run_triage_tool(
    inp: TriageOrderInput, catalogue: list[ProductView] | None
) -> ToolResponse[TriageResult]:
    if not catalogue:
        return ToolResponse(
            status="error",
            error=ToolError(code=ErrorCode.NOT_FOUND, message="catalogue absent du run", retryable=False),
        )
    result = triage(inp.candidate, catalogue)
    return ok(result)
