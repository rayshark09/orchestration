import os
from pathlib import Path
import pytest
from dotenv import load_dotenv

from data_generator.utils.all_process_graph import build_global_graph
from data_generator.schema.process import LLMConversationMessagesResponse

from openai import OpenAI
env_path = Path(__file__).parent.parent.parent.parent / ".env"
load_dotenv(dotenv_path=env_path)


KEY = os.environ["XAI_API_KEY1"]
URL = os.environ.get("BASE_URL")
MODEL = os.environ.get("MODEL")

@pytest.mark.django_db(transaction=True)
def test_global_graph_integration_single_item(tmp_path: Path):
    output_dir = tmp_path / "exports"
    client = OpenAI(api_key=KEY, base_url=URL)

    app = build_global_graph(
        schema_model=LLMConversationMessagesResponse,
        model=MODEL,
        llmclient=client,
        add_data=True,
        add_product=True,
    )

    final_state = app.invoke(
        {
            "nb_customers": 1,
            "nb_employees": 1,
            "nb_visitors": 1,
            "nb_conversations": 1,
            "nb_products": 1,
            "max_llm_retries": 1,
            "max_workers": 1,
            "output_dir": str(output_dir),
            "seed": 42,
        }
    )

    print(final_state)
    assert final_state.get("actors_ok") is True
    assert final_state.get("identities_ok") is True
    assert final_state.get("catalog_ok") is True
    assert final_state.get("conversations_ok") is True
    assert final_state.get("messages_ok") is True
    assert final_state.get("error_step") is None
    assert output_dir.exists()
    assert any(output_dir.rglob("*.csv"))