from decimal import Decimal
import pytest

from data_generator.utils.process_function import export_models_to_csv
from agent.models import (
    Conversation,
    Customer,
    Employee,
    EngagedVisitor,
    Message,
    Product,
    SenderIdentity,
)
from data_generator.schema.process import RunRegistry


def _seed_all_models():
    v = EngagedVisitor.objects.create(id="V00001", session_id="s1")
    c = Customer.objects.create(
        id="C00001", nom="Diop", prenom="Amina", email="a@ex.com", phone="123"
    )
    e = Employee.objects.create(id="E00001", nom="Fall", prenom="Moussa", username="mfall")
    s = SenderIdentity.objects.create(id="S00001", sender_type="customer", customer=c)
    p = Product.objects.create(
        id="P00001", sku="SKU-1", title="Prod 1", price=Decimal("100.00"), category="tech"
    )
    conv = Conversation.objects.create(id="CONV1", engagedVisitor=v, employee=e)
    m = Message.objects.create(id="M00001", conversation=conv, sender=s, content="Bonjour")
    return v, c, e, s, p, conv, m


@pytest.mark.django_db
def test_export_models_to_csv_minimal(tmp_path):
    v, c, e, s, p, conv, m = _seed_all_models()
    registry = RunRegistry(
        visitor_ids=[v.pk],
        customer_ids=[c.pk],
        employee_ids=[e.pk],
        sender_identity_ids=[s.pk],
        product_ids=[p.pk],
        conversation_ids=[conv.pk],
        message_ids=[m.pk],
        ground_truths=[{"conversation_id": conv.pk}],
    )

    exported = export_models_to_csv(registry=registry, output_dir=tmp_path, export_only_run_ids=True)

    assert "ground_truths" in exported
    assert (tmp_path / "ground_truths.json").exists()
    assert (tmp_path / "messages.csv").exists()
    assert "Bonjour" in (tmp_path / "messages.csv").read_text(encoding="utf-8")


@pytest.mark.django_db
def test_export_models_to_csv_skips_empty_models(tmp_path):
    registry = RunRegistry(ground_truths=[])

    exported = export_models_to_csv(registry=registry, output_dir=tmp_path)

    assert list(exported.keys()) == ["ground_truths"]
    assert (tmp_path / "ground_truths.json").exists()