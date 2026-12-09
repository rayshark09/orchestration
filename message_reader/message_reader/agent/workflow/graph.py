from uuid import UUID

from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
from typing import Any, Callable, Iterable
from agent.schema.graph import (WorkflowInput, WorkflowOutput)
from agent.schema.graph import WorkflowState
from agent.tools.nodes import Nodes, _stop_or, _after_triage, _after_write_order

from langgraph.graph import StateGraph, START, END

logger = logging.getLogger(__name__)

def build_graph():
    n = Nodes()
    # Les noms des paramètres input_schema / output_schema varient selon la version de LangGraph.
    g = StateGraph(WorkflowState, input_schema=WorkflowInput, output_schema=WorkflowOutput)

    g.add_node("load_conversation", n.load_conversation)
    g.add_node("load_catalogue", n.load_catalogue)
    g.add_node("extract", n.extract)
    g.add_node("resolve", n.resolve)
    g.add_node("triage", n.triage)
    g.add_node("write_order", n.write_order)
    g.add_node("write_warning", n.write_warning)
    g.add_node("finalize", n.finalize)

    g.add_edge(START, "load_conversation")
    g.add_conditional_edges("load_conversation", _stop_or("load_catalogue"), ["load_catalogue", "finalize"])
    g.add_conditional_edges("load_catalogue", _stop_or("extract"), ["extract", "finalize"])
    g.add_conditional_edges("extract", _stop_or("resolve"), ["resolve", "finalize"])
    g.add_conditional_edges("resolve", _stop_or("triage"), ["triage", "finalize"])
    g.add_conditional_edges("triage", _after_triage, ["write_order", "write_warning", "finalize"])
    g.add_conditional_edges("write_order", _after_write_order, ["write_warning", "finalize"])
    g.add_edge("write_warning", "finalize")
    g.add_edge("finalize", END)
    return g.compile()

LLM_CLIENT_KEYS = ("extractor_llm_client", "resolver_llm_client")

def run_graph_batch(
    graph: Any,
    input: list[dict], # list of {"conversation_id": UUID | str, "last_processed_message_id": UUID | str | None
    # "resolver_llmclient:OpenAI, extractor_llmclient:OpenAI, resolver_model:str , extractor_model:str"}
    max_workers: int = 1,
    fail_fast: bool = False,
) -> list[dict[str, Any]]:
    
    item_list = input
    if not item_list:
        return []

    results: list[Any] = [None] * len(item_list)

    def _invoke_single(item: dict) -> Any:
        state = {k: v for k, v in item.items() if k not in LLM_CLIENT_KEYS}
        clients = {k: item[k] for k in LLM_CLIENT_KEYS if k in item}
        thread_id = f"{state['conversation_id']}-{state.get('last_processed_message_id') or ''}"
        return graph.invoke(state, config={"configurable": {"thread_id": thread_id, **clients}})

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_index = {
            executor.submit(_invoke_single,item): idx for idx, item in enumerate(item_list)
        }

        for future in as_completed(future_to_index):
            idx = future_to_index[future]
            try:
                output = future.result()
                results[idx] = output
            except Exception:
                logger.exception("Échec de graph.invoke pour l'élément à l'index %d", idx)
                if fail_fast:
                    # Annule les tâches non démarrées avant de propager
                    for f in future_to_index:
                        f.cancel()
                    raise

    return results






# graph.invoke(
#     {"conversation_id": cid, "last_processed_message_id": last,
#      "extractor_model": "...", "resolver_model": "..."},
#     config={"configurable": {"extractor_llm_client": client, "resolver_llm_client": client}},
# )