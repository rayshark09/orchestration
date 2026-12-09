from typing import TypedDict

class GlobalPipelineState(TypedDict, total=False):
    # Paramètres du run
    nb_visitors: int
    nb_customers: int
    nb_employees: int
    nb_products: int
    nb_conversations: int
    max_llm_retries: int
    max_workers: int
    output_dir: str
    llm_model: str
    seed: int | None

    # État d'avancement & validation par étape
    actors_ok: bool | None
    identities_ok: bool | None
    catalog_ok: bool | None
    conversations_ok: bool | None
    messages_ok: bool | None
    csv_exports: dict[str, str] | None
    deleted_counts: dict[str, int] | None
    error_step: str | None
    error_message: str | None