from django.contrib import admin 
from .models import ConversationGroundTruthModel

@admin.register(ConversationGroundTruthModel)
class ConversationGroundTruthAdmin(admin.ModelAdmin): 
    list_display = ( "id", "conversation", "outcome", 
                    "customer_nom", "customer_prenom", 
                    "customer_email", "total_amount", "created_at", )

    list_filter = (
        "outcome",
        "created_at",
        "updated_at",
    )

    search_fields = (
        "conversation__id",
        "customer_nom",
        "customer_prenom",
        "customer_email",
        "customer_phone",
        "outcome",
    )

    readonly_fields = (
        "created_at",
        "updated_at",
    )

    ordering = ("-created_at",)