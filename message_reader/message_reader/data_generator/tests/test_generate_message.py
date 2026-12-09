from unittest.mock import patch
import pytest
from types import SimpleNamespace

from data_generator.utils.process_function import build_and_save_messages
from agent.models import Conversation, Message, SenderIdentity, Employee, Customer
from data_generator.models import ConversationGroundTruthModel
from data_generator.schema.process import RunRegistry, LLMConversationMessagesResponse


@pytest.mark.django_db
def test_build_and_save_messages_minimal():
    employee = Employee.objects.create(
        id="E00001", prenom="John", nom="Doe", username="emp_user_1"
    )
    customer = Customer.objects.create(
        id="C00001",
        prenom="Jane",
        nom="Smith",
        email="jane@example.com",
        phone="+221770000002",
    )
    conv = Conversation.objects.create(
        id="CONV-00009",
        employee=employee,
        customer=customer,
    )
    emp_sender = SenderIdentity.objects.create(id="SI-E00077",
                                               sender_type="employee", employee=employee,)
    cust_sender = SenderIdentity.objects.create(id="SI-C00077",
                                                sender_type="customer", customer=customer)
    registry = RunRegistry()

    validated_response = LLMConversationMessagesResponse(
        conversation_id=conv.id,
        messages= [
            {"id": "msg_1", "sender_id": emp_sender.id, "content": "Bonjour"},
            {"id": "msg_2", "sender_id": cust_sender.id, "content": "Salut"},
        ]
    )

    with patch(
        "data_generator.utils.process_function.build_conversation_ground_truth_model",
        return_value=ConversationGroundTruthModel(conversation=conv, 
            outcome="complete_order", scenario="Test scenario", message_count=2),
    ):
        instances, counts = build_and_save_messages(
            validated_response=validated_response,
            gt=object(),
            conversation=conv,
            registry=registry,
            employee_sender_id=emp_sender.id,
            counterpart_sender_id=cust_sender.id,
        )

    assert len(instances) == 2
    assert counts == {"created_messages": 2, "created_ground_truth": 1}
    assert Message.objects.count() == 2


@pytest.mark.django_db
def test_build_and_save_messages_unknown_sender():
    employee = Employee.objects.create(
        id="E00001", prenom="John", nom="Doe", username="emp_user_1"
    )
    customer = Customer.objects.create(
        id="C00001",
        prenom="Jane",
        nom="Smith",
        email="jane@example.com",
        phone="+221770000002",
    )
    conv = Conversation.objects.create(
        id="CONV-00009",
        employee=employee,
        customer=customer,
    )
    emp_sender = SenderIdentity.objects.create(id="SI-E00077",
                                               sender_type="employee", employee=employee,)
    cust_sender = SenderIdentity.objects.create(id="SI-C00077",
                                                sender_type="customer", customer=customer)
    registry = RunRegistry()

    bad_payload = LLMConversationMessagesResponse(
        conversation_id=conv.id,
        messages= [{"id": "msg_1", "sender_id": "inconnu", "content": "Test"}]
    )

    with pytest.raises(ValueError):
        build_and_save_messages(
            validated_response=bad_payload,
            gt=object(),
            conversation=conv,
            registry=registry,
            employee_sender_id=emp_sender.id,
            counterpart_sender_id=cust_sender.id,
        )

    assert Message.objects.count() == 0