from typing import TypedDict, Literal, Any
from data_generator.schema.process import (ConversationGroundTruth)

class ConversationGraphState(TypedDict, total=False):
    # Identifiants & contexte de la conversation courante
    conversation_id: str
    employee_sender_id: str
    counterpart_sender_id: str
    counterpart_role: str

    # Configuration d'exécution
    seed: int=99
    max_llm_retries: int

    # Artefacts & état de validation
    ground_truth: ConversationGroundTruth | None
    ground_truth_valid: bool=False
    llm_retry_count: int=0
    validated_response: dict[str, Any] | None
    messages_valid: bool=False
    saved_message_ids: list[str]
    status: Literal["success", "failed"] = "success"
    error_step: str | None
    error_message: str | None