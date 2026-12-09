from __future__ import annotations

import os
import django

os.environ.setdefault(
    "DJANGO_SETTINGS_MODULE",
    "message_reader.settings"
)
django.setup()

import logging
from pathlib import Path
import threading
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from openai import OpenAI

from data_generator.utils.conversation_graph import build_conversation_graph
from data_generator.utils.process_function import (orchestrate, cleanup_created_objects,
    export_models_to_csv, generate_and_save_actors, generate_and_save_products, 
    generate_and_save_sender_identities, generate_and_save_conversations)
from data_generator.schema.process import RunRegistry, LLMConversationMessagesResponse
from data_generator.schema.conversation_graph import ConversationGraphState
from data_generator.schema.all_process_graph import GlobalPipelineState


logger = logging.getLogger(__name__)





class GlobalGraphNode:
    """
    Construit le graphe LangGraph global :
    acteurs -> identités -> catalogue & conversations -> messages (concurrents)
    -> export CSV (ou cleanup_db en cas d'erreur).
    """
    def __init__(self, schema_model: LLMConversationMessagesResponse,
    model: str,
    llmclient: OpenAI,
    add_data:bool,
    add_product:bool,
    registry: RunRegistry | None = None,
    db_lock: threading.Lock | None = None,):
        self.schema_model=schema_model
        self.model=model
        self.llmclient=llmclient
        self.add_data=add_data
        self.add_product=add_product
        self.run_registry = registry or RunRegistry()
        self.lock = db_lock or threading.Lock()

        # Contexte partagé rempli au fil des nœuds d'initialisation
        self.shared_context: dict[str, Any] = {
            "employees":[],
            "customers":[],
            "visitors":[],
            "identities": [],
            "products": [],
            "conversations": [],
            "conversation_jobs": [],
        }

    def node_create_actors(self, state: GlobalPipelineState) -> dict[str, Any]:
        try:
            if self.add_data:
                (visitors, employees, customers), _ = generate_and_save_actors(
                    nb_engaged_visitors=state.get("nb_visitors", 5),
                    nb_employees=state.get("nb_employees", 2),
                    nb_customers=state.get("nb_customers", 5),
                    registry=self.run_registry,
                    add=self.add_data,
                )
                self.shared_context["customers"]=customers
                self.shared_context["employees"]=employees
                self.shared_context["visitors"]=visitors
            else:
                (_, _, _), _ = generate_and_save_actors(
                    nb_engaged_visitors=state.get("nb_visitors", 5),
                    nb_employees=state.get("nb_employees", 2),
                    nb_customers=state.get("nb_customers", 5),
                    registry=self.run_registry,
                )
            return {"actors_ok": True, "error_step": None, "error_message": None}
        except Exception as exc:  # noqa: BLE001
            logger.exception("Erreur lors de la création des acteurs")
            return {
                "actors_ok": False,
                "error_step": "create_actors",
                "error_message": str(exc),
            }

    def node_create_identities(self, state: GlobalPipelineState) -> dict[str, Any]:
        try:
            if self.add_data:
                identities, _  = generate_and_save_sender_identities(registry=self.run_registry,
                            add=self.add_data, employees=self.shared_context["employees"],
                            visitors=self.shared_context["visitors"],
                            customers=self.shared_context["customers"])

                self.shared_context["identities"]=identities
            else:
                identities, _  = generate_and_save_sender_identities(registry=self.run_registry)

            return {"identities_ok": True, "error_step": None, "error_message": None}
        except Exception as exc:  # noqa: BLE001
            logger.exception("Erreur lors de la création des SenderIdentity")
            return {
                "identities_ok": False,
                "error_step": "create_identities",
                "error_message": str(exc),
            }

    def node_create_catalog(self, state: GlobalPipelineState) -> dict[str, Any]:
        try:
            if self.add_product:
                products, _ = generate_and_save_products(state.get("nb_products"),
                                         self.run_registry, add=self.add_product)
                self.shared_context["products"] = products
            else:
                _, _ = generate_and_save_products(state.get("nb_products"), self.run_registry)

            return {"catalog_ok": True, "error_step": None, "error_message": None}
        
        except Exception as exc:
            logger.exception("Erreur lors de la génération catalogue")
            return {
                "catalog_ok": False,
                "error_step": "create_catalog",
                "error_message": str(exc),
            }
    def node_create_conversations(self, state: GlobalPipelineState) -> dict[str, Any]:
        try:
            conversations = None
            if self.add_data:
                conversations, _ = generate_and_save_conversations(state.get("nb_conversations"),
                                                                    self.run_registry,
                            add=self.add_data, employees=self.shared_context["employees"],
                            visitors=self.shared_context["visitors"],
                            customers=self.shared_context["customers"])
            else:
                conversations, _ = generate_and_save_conversations(state.get("nb_conversations"),
                                                                    self.run_registry)
            
            self.shared_context["conversations"] = conversations

            # Prépare l'état initial unitaire pour chaque conversation
            jobs: list[ConversationGraphState] = []
            for idx, conv in enumerate(conversations, start=1):
                visitor = conv.engagedVisitor
                customer = conv.customer
                counterpart_role = "customer" if conv.customer else "visitor"
                counterpart_sender_id = (customer.msg_identity.id if customer 
                                         else visitor.msg_identity.id)
                jobs.append(
                    ConversationGraphState(
                        conversation_id= str(conv.id),
                        employee_sender_id= conv.employee.msg_identity.id,
                        counterpart_sender_id= counterpart_sender_id,
                        counterpart_role= counterpart_role,
                        max_llm_retries= state.get("max_llm_retries", 3),
                        seed= (state["seed"] + idx) if state.get("seed") is not None else None,
                    )
                )
            self.shared_context["conversation_jobs"] = jobs

            return {
                "conversations_ok": True,
                "error_step": None,
                "error_message": None,
            }
        except Exception as exc:
            logger.exception("Erreur lors de la génération des conversations")
            return {
                "conversations_ok": False,
                "error_step": "create_catalog_and_conversations",
                "error_message": str(exc),
            }

    def node_generate_messages_concurrent(self, state: GlobalPipelineState) -> dict[str, Any]:
        try:
            conv_graph = build_conversation_graph(
                llmclient=self.llmclient,
                schema_model=self.schema_model,
                registry=self.run_registry,
                model=self.model,
                db_lock=self.lock
            )

            outcome = orchestrate(
                conversation_jobs=self.shared_context["conversation_jobs"],
                compiled_graph=conv_graph,
                registry=self.run_registry,
                output_dir=state.get("output_dir", "./exports"),
                max_workers=state.get("max_workers", 1),
                db_lock=self.lock,
            )

            status = outcome.get("status")
            if status == "rolled_back":
                return {
                    "messages_ok": False,
                    "error_step": "generate_messages_concurrent",
                    "error_message": (
                        "Toute la procédure a été annulé"
                    ),
                }

            failed_conversation = outcome.get("failed_conversations")
            return {
                "messages_ok": True,
                "error_step": None,
                "error_message": (
                    f"{len(failed_conversation)} conversation(s) en échec "
                ),
            }
        except Exception as exc:  # noqa: BLE001
            logger.exception("Erreur lors de la génération catalogue / conversations")
            return {
                "messages_ok": False,
                "error_step": "generate_messages_concurrent",
                "error_message": (
                    "Toute la procédure a été annulé"
                ),
            }

    def node_cleanup_db(self, state: GlobalPipelineState) -> dict[str, Any]:
        deleted = cleanup_created_objects(self.run_registry, db_lock=self.lock, nb_conversation=0, nb_failed_conversation=0)
        return {"deleted_counts": deleted}

    def node_export_csv(self, state: GlobalPipelineState) -> dict[str, Any]:
        out_dir = Path(state.get("output_dir", "./exports"))
        with self.lock:
            exports = export_models_to_csv(
                self.run_registry,
                output_dir=out_dir,
                export_only_run_ids=True,
            )
        return {"csv_exports": exports}

    def _route_or_cleanup(self,
        state: GlobalPipelineState,
        ok_key: str,
        next_node: str,
    ) -> str:
        if state.get(ok_key):
            return next_node
        else:
            return "cleanup_db"

    def route_after_actors(self, state: GlobalPipelineState) -> Literal["create_identities", "cleanup_db"]:
        return self._route_or_cleanup(state, "actors_ok", "create_identities") 

    def route_after_identities(self, state: GlobalPipelineState) -> Literal["create_catalog", "cleanup_db"]:
        return self._route_or_cleanup(state, "identities_ok", "create_catalog") 

    def route_after_catalog(self, 
        state: GlobalPipelineState,
    ) -> Literal["create_conversations", "cleanup_db"]:
        return self._route_or_cleanup(state, "catalog_ok", "create_conversations")

    def route_after_conversation(self,
        state: GlobalPipelineState,
    ) -> Literal["generate_messages_concurrent", "cleanup_db"]:
        return self._route_or_cleanup(state, "conversations_ok", "generate_messages_concurrent")

    def route_after_messages(self, 
        state: GlobalPipelineState,
    ) -> Literal["export_csv", "__end__"]:
        if state.get("messages_ok"):
            return "export_csv"
        else:
            return END




def build_global_graph(
    model: str,
    llmclient: OpenAI,
    add_data:bool,
    add_product:bool,
    registry: RunRegistry | None = None,
    db_lock: threading.Lock | None = None,
    schema_model: type[LLMConversationMessagesResponse]=LLMConversationMessagesResponse,
    ):

    node = GlobalGraphNode(schema_model=schema_model, model=model, 
                           llmclient=llmclient,
                           add_data=add_data, add_product=add_product,
                           registry=registry, db_lock=db_lock)

    graph = StateGraph(GlobalPipelineState)
    graph.add_node("create_actors", node.node_create_actors)
    graph.add_node("create_identities", node.node_create_identities)
    graph.add_node("create_catalog", node.node_create_catalog)
    graph.add_node("create_conversations", node.node_create_conversations)
    graph.add_node("generate_messages_concurrent", node.node_generate_messages_concurrent)
    graph.add_node("cleanup_db", node.node_cleanup_db)
    graph.add_node("export_csv", node.node_export_csv)

    graph.add_edge(START, "create_actors")
    graph.add_conditional_edges("create_actors", node.route_after_actors)
    graph.add_conditional_edges("create_identities", node.route_after_identities)
    graph.add_conditional_edges("create_catalog", node.route_after_catalog)
    graph.add_conditional_edges("create_conversations", node.route_after_conversation)
    graph.add_conditional_edges("generate_messages_concurrent", node.route_after_messages)

    graph.add_edge("cleanup_db", END)
    graph.add_edge("export_csv", END)

    return graph.compile()





# if __name__ == '__main__':

#     graph = build_global_graph(
#         llmclient={"id":2},
#         model="gtp-4o-mini",
#         schema_model={"id": "x", "age": 24},
#         registry={"id": "x", "age": 24},
#         add_data=False,
#         add_product=False,
#         db_lock=threading.Lock(),
#     )

#     image_bytes = graph.get_graph(xray=True).draw_mermaid_png()

#     with open("all_graph.png", "wb") as f:
#         f.write(image_bytes)
