from django.db import models
from agent.models import Conversation
# Create your models here.


class ConversationGroundTruthModel(models.Model):
    """Persistance en base des données de vérité terrain d'une conversation simulée."""

    conversation = models.ForeignKey(
        Conversation, on_delete=models.CASCADE, related_name="ground_truth"
    )
    outcome = models.CharField(
        max_length=64,
        db_index=True,
        help_text="Résultat attendu (ex: complete_order, incomplete_order, ask_info).",
    )
    scenario = models.TextField(
        help_text="Scénario de simulation de la conversation."
    )
    message_count = models.IntegerField(null=False)

    customer_nom = models.CharField(max_length=150, null=True, blank=True)
    customer_prenom = models.CharField(max_length=150, null=True, blank=True)
    customer_phone = models.CharField(max_length=50, null=True, blank=True)
    customer_email = models.EmailField(null=True, blank=True)
    customer_address = models.TextField(null=True, blank=True)
    total_amount = models.DecimalField(
        max_digits=12,
        decimal_places=2,
        null=True,
        blank=True,
    )

    # Payload complet sérialisé (inclut notamment `items` et toute la structure validée)
    order_ground_truth = models.JSONField(
        default=dict,
        help_text="Représentation JSON complète de OrderGroundTruth.",
    )

    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        verbose_name = "Conversation Ground Truth"
        verbose_name_plural = "Conversation Ground Truths"
        ordering = ["-created_at"]

    def __str__(self) -> str:
        return f"{self.conversation_id} ({self.outcome})"