from decimal import Decimal
from django.test import TestCase

from agent.models import (
    Conversation,
    Customer,
    Employee,
    Message,
    Product,
    SenderIdentity,
)
from agent.schema.tools import ErrorCode, GetConversationInput
from agent.tools.read_db_functions import fetch_conversation, fetch_products  # adapte le module


class ReadDbFunctionsMinimalTests(TestCase):
    def setUp(self):
        self.customer = Customer.objects.create(id="1", nom="Diop", prenom="Awa")
        self.other_customer = Customer.objects.create(id="2", nom="Fall", prenom="Moussa")
        self.employee = Employee.objects.create(id="1", nom="Sow", prenom="Fatou", username="emp_OA")
        self.conv = Conversation.objects.create(id="1", customer=self.customer, employee=self.employee)
        self.identity1 = SenderIdentity.objects.create(
            id="1", sender_type="employee", employee=self.employee,
        )
        self.identity2 = SenderIdentity.objects.create(
            id="2", sender_type="customer", customer=self.customer,
        )
        self.msg1 = Message.objects.create(
            id="1", conversation=self.conv, sender=self.identity1, content="msg 1"
        )
        self.msg2 = Message.objects.create(
            id="2", conversation=self.conv, sender=self.identity2, content="msg 2"
        )
        self.prod_active = Product.objects.create(
            id="1", sku="SKU-1", price=Decimal("1000.00"), is_active=True
        )
        self.prod_inactive = Product.objects.create(
            id="2", sku="SKU-OFF", price=Decimal("500.00"), is_active=False
        )

    def test_fetch_conversation_ok_and_noop_when_up_to_date(self):
        res = fetch_conversation(GetConversationInput(conversation_id=self.conv.id))
        self.assertEqual(res.status, "ok")
        self.assertEqual(res.data.conversation_id, self.conv.id)
        self.assertEqual([m.role for m in res.data.messages], ["employee", "client"])

        # Déjà à jour -> noop
        self.conv.last_processed_message_id = self.msg2.id
        self.conv.save(update_fields=["last_processed_message_id"])
        res_noop = fetch_conversation(GetConversationInput(conversation_id=self.conv.id))
        self.assertEqual(res_noop.status, "noop")

    def test_fetch_conversation_not_found_and_invalid_after_message(self):
        not_found = fetch_conversation(GetConversationInput(conversation_id="999"))
        self.assertEqual(not_found.status, "error")
        self.assertEqual(not_found.error.code, ErrorCode.NOT_FOUND)

        other_conv = Conversation.objects.create(id="2", customer=self.other_customer, employee=self.employee)
        other_id = SenderIdentity.objects.create(
            id="3", sender_type="customer", customer=self.other_customer,
        )
        foreign_msg = Message.objects.create(
            id="3", conversation=other_conv, sender=other_id, content="hors conv"
        )
        bad_after = fetch_conversation(
            GetConversationInput(conversation_id=self.conv.id, after_message_id=foreign_msg.id)
        )
        self.assertEqual(bad_after.status, "error")
        self.assertEqual(bad_after.error.code, ErrorCode.INVALID_INPUT)

    def test_fetch_products_returns_active_and_inactive_and_handles_empty(self):
        res = fetch_products()
        self.assertEqual(res.status, "ok")
        skus = {p.sku for p in res.data.products}
        self.assertEqual(skus, {"SKU-1", "SKU-OFF"})

        Product.objects.all().delete()
        empty_res = fetch_products()
        self.assertEqual(empty_res.status, "error")
        self.assertEqual(empty_res.error.code, ErrorCode.NOT_FOUND)