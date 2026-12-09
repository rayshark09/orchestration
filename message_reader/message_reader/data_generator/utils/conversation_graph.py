from __future__ import annotations
import os
import django
from data_generator.schema.process import LLMConversationMessagesResponse, RunRegistry

os.environ.setdefault(
    "DJANGO_SETTINGS_MODULE",
    "message_reader.settings"
)

django.setup()



import logging
import threading
from dotenv import load_dotenv
from pathlib import Path
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from openai import OpenAI

from django.shortcuts import get_object_or_404
from django.http import Http404

from data_generator.schema.conversation_graph import ConversationGraphState
from data_generator.utils.process_function import (build_message_ids, build_messages_generation_prompt,
        build_and_save_messages, generate_conversation_ground_truth, message_validate, 
        build_conversation_ground_truth_model)
from agent.models import (Conversation, Product)
from data_generator.models import ConversationGroundTruthModel


load_dotenv(Path(__file__).parent.parent.parent / ".env")

logger = logging.getLogger(__name__)



class ConversationGraphNode:
    """
    Construit le graphe LangGraph unitaire pour une conversation.
    Les fonctions métier (`ground_truth_fn`, `prompt_builder_fn`, `validator_fn`,
    `save_messages_fn`) et le schéma Pydantic (`schema_model`) sont injectés.
    """

    def __init__(self,    llmclient: OpenAI,
                model: str,
                schema_model: Any,
                registry: RunRegistry,
                products: list[Product] | None = None,
                db_lock: threading.Lock | None = None,
                ):
        self.llmclient=llmclient
        self.model=model
        self.schema_model = schema_model
        self.products=products
        self.db_lock = db_lock
        self.registry=registry

    def node_generate_ground_truth(self, state: ConversationGraphState) -> dict[str, Any]:
        conv_id = state["conversation_id"]
        try:
            # Récupération de l'objet Conversation si nécessaire côté appelant ou via état léger
            conversation = get_object_or_404(
                Conversation,
                pk=state.get("conversation_id")
            )

            gt = generate_conversation_ground_truth(
                conversation=conversation,
                products=self.products,
                seed=state.get("seed"),
                fallback_index=state.get("fallback_index", 1),
            )
            msg_count = int(gt.message_count or 0)
            if msg_count <= 0:
                raise ValueError("message_count doit être supérieur à 0.")

            return {
                "ground_truth": gt,
                "ground_truth_valid": True,
                "llm_retry_count": 0,
                "error_step": None,
                "error_message": None,
            }
        except Http404:
            raise Http404("Conversation introuvable.")
        except Exception as exc:
            logger.exception("Échec génération ground truth pour %s", conv_id)
            return {
                "ground_truth_valid": False,
                "status": "failed",
                "error_step": "generate_ground_truth",
                "error_message": str(exc),
            }

    def node_llm_generate_messages(self, state: ConversationGraphState) -> dict[str, Any]:
        gt = state["ground_truth"] or {}
        msg_count = gt.message_count
        message_ids = build_message_ids(state["conversation_id"], msg_count)

        prompt = build_messages_generation_prompt(
            ground_truth=gt,
            employee_sender_id=state["employee_sender_id"],
            counterpart_sender_id=state["counterpart_sender_id"],
            counterpart_role=state["counterpart_role"],
            message_ids=message_ids,
        )

        retry_count = int(state.get("llm_retry_count", 0))

        try:
            response = self.llmclient.responses.parse(
                model=self.model,
                input=prompt,
                text_format=self.schema_model,
            )
            parsed_obj = response.output_parsed
            if parsed_obj is None:
                raise ValueError("Réponse structurée vide (output_parsed est None).")

            payload = parsed_obj.model_dump() if hasattr(parsed_obj, "model_dump") else dict(parsed_obj)
            payload = LLMConversationMessagesResponse.model_validate(payload)
            return {
                "validated_response": payload,
                "llm_retry_count": retry_count + 1,
                "error_step": None,
                "error_message": None,
            }
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Erreur appel LLM sur %s (essai %d) : %s",
                state["conversation_id"],
                retry_count + 1,
                exc,
            )
            return {
                "validated_response": None,
                "llm_retry_count": retry_count + 1,
                "error_step": "llm_generate_messages",
                "error_message": str(exc),
            }

    def node_validate_messages(self, state: ConversationGraphState) -> dict[str, Any]:
        gt = state.get("ground_truth") or {}
        msg_count = int(gt.message_count or 0)
        expected_ids = build_message_ids(state["conversation_id"], msg_count)
        allowed_senders = [
            state["employee_sender_id"],
            state["counterpart_sender_id"],
        ]

        payload = state.get("validated_response")
        if payload is None:
            return {"messages_valid": False}

        try:
            checked = message_validate(
                payload=payload,
                expected_message_ids=expected_ids,
                allowed_sender_ids=allowed_senders,
                expected_conversation_id=state["conversation_id"],
            )
            # checked_dict = checked.model_dump() if hasattr(checked, "model_dump") else dict(checked)
            return {
                "validated_response": checked,
                "messages_valid": True,
                "error_step": None,
                "error_message": None,
            }
        except Exception as exc:  # noqa: BLE001
            print(exc)
            logger.warning("Validation messages échouée pour %s : %s", state["conversation_id"], exc)
            return {
                "status": "failed",
                "messages_valid": False,
                "error_step": "validate_messages",
                "error_message": str(exc),
            }

    def node_save_messages(self, state: ConversationGraphState) -> dict[str, Any]:
        conv_id = state["conversation_id"]
        validated = state.get("validated_response") or {}
        conversation = get_object_or_404(
            Conversation,
            pk=state.get("conversation_id")
        )

        try:
            if self.db_lock is not None:
                with self.db_lock:
                    instances, _ = build_and_save_messages(
                        validated_response=validated,
                        gt=state.get("ground_truth"),
                        conversation= conversation,
                        registry=self.registry,
                        employee_sender_id=state["employee_sender_id"],
                        counterpart_sender_id=state["counterpart_sender_id"]
                    )
            else:
                instances, _ = build_and_save_messages(
                    validated_response=validated,
                    gt=state.get("ground_truth"),
                    conversation=conversation,
                    employee_sender_id=state["employee_sender_id"],
                    counterpart_sender_id=state["counterpart_sender_id"]
                )

            saved_ids = [str(getattr(m, "id", m)) for m in instances]
            return {
                "saved_message_ids": saved_ids,
                "status": "success",
                "error_step": None,
                "error_message": None,
            }
        except Http404:
            raise Http404("Conversation introuvable.")
        except Exception as exc:  # noqa: BLE001
            logger.exception("Échec sauvegarde messages pour %s", conv_id)
            return {
                "status": "failed",
                "error_step": "save_messages",
                "error_message": str(exc),
            }

    def route_after_ground_truth(self, state: ConversationGraphState) -> Literal["llm_generate_messages", "__end__"]:
        return "llm_generate_messages" if state.get("ground_truth_valid") else END

    def route_after_validation(self,
        state: ConversationGraphState,
    ) -> Literal["save_messages", "llm_generate_messages", "__end__"]:
        if state.get("messages_valid"):
            return "save_messages"
        retry_count = int(state.get("llm_retry_count", 0))
        max_retries = int(state.get("max_llm_retries", 3))
        if retry_count < max_retries:
            return "llm_generate_messages"
        return END



def build_conversation_graph(llmclient: OpenAI,
                model: str,
                schema_model: Any,
                registry:RunRegistry,
                products: list[Product] | None = None,
                db_lock: threading.Lock | None = None,
                ):
    node = ConversationGraphNode(llmclient=llmclient, model=model, schema_model=schema_model,
                    registry=registry, products=products, db_lock=db_lock)
    
    builder = StateGraph(ConversationGraphState)
    builder.add_node("generate_ground_truth", node.node_generate_ground_truth)
    builder.add_node("llm_generate_messages", node.node_llm_generate_messages)
    builder.add_node("validate_messages", node.node_validate_messages)
    builder.add_node("save_messages", node.node_save_messages)

    builder.add_edge(START, "generate_ground_truth")
    builder.add_conditional_edges("generate_ground_truth", node.route_after_ground_truth)
    builder.add_edge("llm_generate_messages", "validate_messages")
    builder.add_conditional_edges("validate_messages", node.route_after_validation)
    builder.add_edge("save_messages", END)

    return builder.compile()







# if __name__ == '__main__':

#     graph = build_conversation_graph(
#         llmclient={"id":2},
#         products=[1, 2, 3],
#         schema_model={"id": "x", "age": 24}
#     )

#     image_bytes = graph.get_graph(xray=True).draw_mermaid_png()

#     with open("conversation_graph.png", "wb") as f:
#         f.write(image_bytes)