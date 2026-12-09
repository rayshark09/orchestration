import uuid
from decimal import Decimal

from django.conf import settings
from django.core.validators import MinValueValidator
from django.db import models
from django.db.models import F, Q


"""
    Le but derrière ces modèles est la génération de données de test pour le mvp.
    De ce fait, tous les modèles ci dessous sont minimalistes l'objectif premier de ce mvp est de 
    démontrer l'orchestration
"""

"""
    Dans ce petit mvp on ne vas gerer ni l'authentification ni les permissions des agents,
    on se contente des données nécessaire pour l'orchestration. Pour notre workflow 
    (création automatique de commande) on va gérer les autorisations au niveau de 
    l'agent AI orchestrateur
"""

"""
    Dans le cadre de notre simulation, les jeux de données est un jeu de données synthétiques,
    ainsi ne pouvant pas assuré la cohérence des id via UUID certaines tables surchargeront 
    le modèle UUIDModel pour s'aligner aux données synthétiques(cela n'est valable que pour notre test).
"""

class UUIDModel(models.Model):
    id = models.UUIDField(primary_key=True, default=uuid.uuid4, editable=False)

    class Meta:
        abstract = True


# -------------------------------------------------------------------------------------------
# VisiteurEngagée = toute personne(non authentifiée) qui se rend sur le site et 
# commence une conversation
# -------------------------------------------------------------------------------------------
class EngagedVisitor(UUIDModel):
    """Visiteur anonyme du site, identifié uniquement par sa session de chat.
    Encore une fois le modèle est minimaliste on pourrait ajouter l'adresse IP ou tout autre 
    information pertinente pour retracer les ces passages"""

    id = models.CharField(max_length=50, primary_key=True) # nous surchargeons l'UUID pour s'aligner aux données synthétiques
    session_id = models.CharField(max_length=128, unique=True)
    first_seen_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"EngagedVisitor {self.session_id}"



# -------------------------------------------------------------------------------------------
# Customer = utilisateur enregistré du SI
# -------------------------------------------------------------------------------------------
class Customer(UUIDModel):

    id = models.CharField(max_length=50, primary_key=True) # nous surchargeons l'UUID pour s'aligner aux données synthétiques
    nom = models.CharField(max_length=100)
    prenom = models.CharField(max_length=100)
    email = models.EmailField(blank=True)
    phone = models.CharField(max_length=30, blank=True)

    def __str__(self):
        return f"{self.prenom} {self.nom}"

# -------------------------------------------------------------------------------------------
# Employee = représente un agent du service client
# -------------------------------------------------------------------------------------------
class Employee(UUIDModel):
    id = models.CharField(max_length=50, primary_key=True) # nous surchargeons l'UUID pour s'aligner aux données synthétiques
    username = models.CharField(max_length=150, unique=True)
    nom = models.CharField(max_length=100)
    prenom = models.CharField(max_length=100)

    def __str__(self):
        return self.username


# ------------------------------------------------- Messagerie -------------------------------------------

# ---------------------------------------------------------------------------
# Conversation = représente une conversation entre un agent et un client
# ---------------------------------------------------------------------------
class Conversation(UUIDModel):
    id = models.CharField(max_length=50, primary_key=True) # nous surchargeons l'UUID pour s'aligner aux données synthétiques
    employee = models.ForeignKey(Employee, on_delete=models.PROTECT, related_name="conversations")
    engagedVisitor = models.ForeignKey(
        EngagedVisitor, null=True, blank=True, on_delete=models.PROTECT, related_name="conversations"
    )
    customer = models.ForeignKey(
        Customer, null=True, blank=True, on_delete=models.PROTECT, related_name="conversations"
    )
    # Curseur d'idempotence : dernier message déjà pris en charge par le workflow.
    last_processed_message = models.ForeignKey(
        "Message", null=True, blank=True, on_delete=models.SET_NULL, related_name="+"
    )
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]
        indexes = [models.Index(fields=["employee", "-created_at"])]
        constraints = [
            models.CheckConstraint(
                name="conversation_has_one_identity",
                condition=(
                    Q(engagedVisitor__isnull=False, customer__isnull=True)
                    | Q(engagedVisitor__isnull=True, customer__isnull=False)
                ),
            ),
        ]

    def __str__(self):
        return f"Conversation {self.id}"


# ---------------------------------------------------------------------------
# Message = représente un message dans une conversation
# ---------------------------------------------------------------------------
class Message(UUIDModel):
    id = models.CharField(max_length=50, primary_key=True) # nous surchargeons l'UUID pour s'aligner aux données synthétiques
    conversation = models.ForeignKey(Conversation, on_delete=models.CASCADE, related_name="messages")
    sender = models.ForeignKey(
        "SenderIdentity", on_delete=models.PROTECT, related_name="sent_messages"
    )
    content = models.TextField()
    sent_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["sent_at"]
        indexes = [models.Index(fields=["conversation", "sent_at"])]

    def __str__(self):
        return f"{self.sender.sender_type}@{self.sent_at:%Y-%m-%d %H:%M}"


# ---------------------------------------------------------------------------------
# sender = l'identité de l'expéditeur du message (visiteur, client ou employé)
# ---------------------------------------------------------------------------------

class SenderIdentity(models.Model):
    class SenderType(models.TextChoices):
        ENGAGED_VISITOR = "visitor", "Visiteur"
        CUSTOMER = "customer", "Client"
        EMPLOYEE = "employee", "Employé"

    id = models.CharField(max_length=50, primary_key=True) # nous surchargeons l'UUID pour s'aligner aux données synthétiques
    sender_type = models.CharField(max_length=10, choices=SenderType.choices)
    engaged_visitor = models.OneToOneField(
        EngagedVisitor, null=True, blank=True, on_delete=models.PROTECT, related_name="msg_identity"
    )
    customer = models.OneToOneField(
        Customer, null=True, blank=True, on_delete=models.PROTECT, related_name="msg_identity"
    )
    employee = models.OneToOneField(
        Employee, null=True, blank=True, on_delete=models.PROTECT, related_name="msg_identity"
    )

    class Meta:
        constraints = [
            models.CheckConstraint(
                name="sender_identity_exactly_one_type",
                condition=(
                    Q(engaged_visitor__isnull=False, customer__isnull=True, employee__isnull=True, sender_type="visitor")
                    | Q(engaged_visitor__isnull=True, customer__isnull=False, employee__isnull=True, sender_type="customer")
                    | Q(engaged_visitor__isnull=True, customer__isnull=True, employee__isnull=False, sender_type="employee")
                ),
            ),
        ]


# ----------------------------------------- Catalogue -----------------------------------------------


# --------------------------------------------------------------------------------------------
# Produit = les produits disponible dans le catalogue proposé par la boite
# --------------------------------------------------------------------------------------------
class Product(UUIDModel):
    id = models.CharField(max_length=50, primary_key=True) # nous surchargeons l'UUID pour s'aligner aux données synthétiques
    title = models.CharField(max_length=200)
    sku = models.CharField(max_length=64, unique=True)
    price = models.DecimalField(max_digits=12, decimal_places=2, validators=[MinValueValidator(0)])
    category = models.CharField(max_length=100, blank=True)
    description = models.TextField(blank=True)
    is_active = models.BooleanField(default=True)

    def __str__(self):
        return f"{self.title} ({self.sku})"


# ---------------------------------------------------------------------------
# Commandes = les commandes clients (uniquement des commandes valides)
# ---------------------------------------------------------------------------
class Order(UUIDModel):
    class Status(models.TextChoices):
        IN_PROGRESS = "in_progress", "En cours"
        PROCESSED = "processed", "Traitée"
        CANCELLED = "cancelled", "Annulée"

    class PaymentStatus(models.TextChoices):
        NONE = "none", "Aucun"
        PARTIAL = "partial", "Partiel"
        COMPLETE = "complete", "Complet"

    conversation = models.ForeignKey(Conversation, on_delete=models.PROTECT, related_name="orders")
    customer = models.ForeignKey(
        Customer, null=True, blank=True, on_delete=models.PROTECT, related_name="orders"
    )

    # Identité déclarée dans la conversation, figée à la commande = identifiant du client
    # si il est connu (rien dans la conversation), sinon nom/prénom/téléphone/email 
    # déclarés dans la conversation.
    customer_nom = models.CharField(max_length=100)
    customer_prenom = models.CharField(max_length=100)
    customer_phone = models.CharField(max_length=30, blank=True)
    customer_email = models.EmailField(blank=True)
    customer_address = models.TextField(blank=True)

    status = models.CharField(max_length=15, choices=Status.choices, default=Status.IN_PROGRESS)
    payment_status = models.CharField(
        max_length=10, choices=PaymentStatus.choices, default=PaymentStatus.NONE
    )
    amount_paid = models.DecimalField(max_digits=12, decimal_places=2, default=Decimal("0"))
    total_amount = models.DecimalField(max_digits=12, decimal_places=2, default=Decimal("0"))
    cancel_reason = models.TextField(blank=True)
    discount = models.DecimalField(max_digits=12, decimal_places=2, default=Decimal("0"))
    
    created_at = models.DateTimeField(auto_now_add=True)
    # Ex. f"{conversation_id}:{conversation.last_processed_message_id}" : empêche le double traitement.
    idempotency_key = models.CharField(max_length=200, unique=True)

    class Meta:
        ordering = ["-created_at"]
        constraints = [
            models.CheckConstraint(
                name="order_amounts_non_negative",
                condition=Q(amount_paid__gte=0, total_amount__gte=0),
            ),
            models.CheckConstraint(
                name="order_amount_paid_not_exceed_total",
                condition=Q(amount_paid__lte=F("total_amount")),
            ),
            models.CheckConstraint(
                name="order_cancel_reason_required_if_cancelled",
                condition=~Q(status="cancelled") | ~Q(cancel_reason=""),
            ),
            models.CheckConstraint(
                name="order_has_contact_or_customer",
                condition=Q(customer__isnull=False) | ~Q(customer_phone="") | ~Q(customer_email=""),
            ),
        ]


    def __str__(self):
        return f"Order {self.id} ({self.status})"

# ---------------------------------------------------------------------------
# OrderItem = les produits qui constitue la commande
# ---------------------------------------------------------------------------
class OrderItem(UUIDModel):
    order = models.ForeignKey(Order, on_delete=models.CASCADE, related_name="items")
    product = models.ForeignKey(Product, on_delete=models.PROTECT, related_name="order_items")
    quantity = models.PositiveIntegerField(validators=[MinValueValidator(1)])
    unit_price = models.DecimalField(max_digits=12, decimal_places=2)
    """ Ce module n'utilise pas de discount en pratique, on pourrait ajouter une table offre 
    de quantité ou de promotion pour gérer les remises sur les produits. """

    class Meta:
        constraints = [
            models.CheckConstraint(name="orderitem_quantity_positive", condition=Q(quantity__gte=1)),
            models.CheckConstraint(name="orderitem_unit_price_non_negative", condition=Q(unit_price__gte=0)),
            models.UniqueConstraint(fields=["order", "product"], name="orderitem_unique_product"),
        ]

    def __str__(self):
        return f"{self.quantity} x {self.product.sku}"


# ---------------------------------------------------------------------------
# Retour humain (tolérant : JSON partiel produit par l'extracteur)
# ---------------------------------------------------------------------------
class OrderWarning(UUIDModel):
    class State(models.TextChoices):
        UNPROCESSED = "unprocessed", "Non traité"
        PROCESSED = "processed", "Traité"

    conversation = models.ForeignKey(Conversation, on_delete=models.CASCADE, related_name="order_warnings")
    partial_payload = models.JSONField(default=dict) # TriageResult.payload ou OrderCandidate
    missing_fields = models.JSONField(default=list) # les champs manquants ou incorrects dans la commande extraite
    state = models.CharField(max_length=15, choices=State.choices, default=State.UNPROCESSED)
    resolved_order = models.ForeignKey(
        Order, null=True, blank=True, on_delete=models.SET_NULL, related_name="source_warnings"
    )
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]
        indexes = [models.Index(fields=["state", "-created_at"])]


    def __str__(self):
        return f"Warning {self.id} ({self.state})"


# ---------------------------------------------------------------------------
# Observabilité de l'orchestration
# ---------------------------------------------------------------------------
class WorkflowRun(UUIDModel):
    class Step(models.TextChoices):
        EXTRACTION = "extraction", "Extraction"
        TRIAGE = "triage", "Tri"
        WRITE = "write", "Écriture"

    class Outcome(models.TextChoices):
        SUCCESS = "success", "Succès"
        INCOMPLETE = "incomplete", "Incomplet"
        ERROR = "error", "Erreur"

    conversation = models.ForeignKey(Conversation, on_delete=models.CASCADE, related_name="workflow_runs")
    step = models.CharField(max_length=12, choices=Step.choices)
    outcome = models.CharField(max_length=12, choices=Outcome.choices)
    duration_ms = models.PositiveIntegerField(default=0)
    model = models.CharField(max_length=100, blank=True)
    error = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]
        indexes = [models.Index(fields=["step", "outcome"])]

    def __str__(self):
        return f"{self.step}:{self.outcome}"


# ---------------------------------------------------------------------------
# Notifications front
# ---------------------------------------------------------------------------
class Notification(UUIDModel):

    content = models.OneToOneField(
        "NotificationContent", on_delete=models.CASCADE, related_name="notification"
    )
    conversation = models.ForeignKey(Conversation, on_delete=models.CASCADE, related_name="notifications")
    read = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]
        indexes = [models.Index(fields=["read", "-created_at"])]

    def __str__(self):
        return f"{self.content.type} notification for conversation {self.conversation.id}"
    
# ---------------------------------------------------------------------------
# content = le contenu de la notification (commande ou warning)
# ---------------------------------------------------------------------------    
class NotificationContent(UUIDModel):
    class Type(models.TextChoices):
        ORDER_CREATED = "order_created", "Commande créée"
        ORDER_WARNING = "order_warning", "Commande à valider"

    type = models.CharField(max_length=20, choices=Type.choices)
    order = models.ForeignKey(Order, null=True, blank=True, on_delete=models.CASCADE, related_name="notification_contents")
    order_warning = models.ForeignKey(OrderWarning, null=True, blank=True, on_delete=models.CASCADE, related_name="notification_contents")
    conversation = models.ForeignKey(Conversation, on_delete=models.CASCADE, related_name="notification_contents")
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]
        indexes = [models.Index(fields=["type", "-created_at"])]
        constraints = [
            models.CheckConstraint(
                name="notification_content_order_or_warning",
                condition=(
                    Q(order__isnull=False, order_warning__isnull=True, type="order_created")
                    | Q(order__isnull=True, order_warning__isnull=False, type="order_warning")
                ),
            ),
        ]