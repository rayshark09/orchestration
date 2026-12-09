from decimal import Decimal
from unittest.mock import patch
from types import SimpleNamespace

from django.db import IntegrityError
from django.test import TestCase

from agent.models import ( Conversation, Employee, SenderIdentity, Customer, 
                          Message, Notification, Order, OrderItem, 
                          OrderWarning, Product, WorkflowRun)
from agent.schema.tools import ErrorCode, CreateOrderWarningInput
from agent.schema.validation import ValidOrder, ValidOrderItem
from agent.tools.write_db_functions import (
    MAX_PAYLOAD_BYTES,
    insert_order,
    insert_order_warning,
)


class WriteDbFunctionsMinimalTests(TestCase):
    def setUp(self):
        self.customer = Customer.objects.create(id="1",nom="Diop", prenom="Awa")
        self.other_customer = Customer.objects.create(id="2",nom="Fall", prenom="Moussa")
        self.employee = Employee.objects.create(id="1",nom="Sow", prenom="Fatou", username="emp_OA")
        self.conv = Conversation.objects.create(id="1",customer=self.customer, employee=self.employee)
        self.identity1 = SenderIdentity.objects.create(
            id="1",sender_type="employee", employee=self.employee,
        )
        self.identity2 = SenderIdentity.objects.create(
            id="2",sender_type="customer", customer=self.customer,
        )
        self.msg1 = Message.objects.create(id="1",
            conversation=self.conv, sender=self.identity1,content="msg 1")
        self.msg2 = Message.objects.create(id="2",
            conversation=self.conv, sender=self.identity2,content="msg 2")
        self.prod_active = Product.objects.create(
            id="1", sku="SKU-1", price=Decimal("1000.00"), is_active=True
        )
        self.prod_inactive = Product.objects.create(
            id="2", sku="SKU-OFF", price=Decimal("500.00"), is_active=False
        )

    def _make_order_input(self, *,discount=Decimal("200.00"), sku="SKU-1", qty=2):
        vo = ValidOrder(
            conversation_id=self.conv.id,
            customer_id=self.conv.customer.id if self.conv.customer.id else None,
            customer_nom="Diop",
            customer_prenom="Awa",
            customer_phone="221775437281",
            customer_email="example@gmail.com",
            customer_address="",
            status="in_progress",
            discount=discount,
            cancel_reason="",
            items=[ValidOrderItem(product_sku=sku, quantity=qty)],
        )
        return vo

    def test_insert_order_creates_order_items_cursor_notification_and_run(self):
        inp = self._make_order_input() # subtotal=2000, discount=200 -> total=1800
        res = insert_order(inp, last_processed_message_id=self.msg1.id, model="gpt-test")

        self.assertTrue(res.status == "ok")
        self.assertFalse(res.data.already_existed)
        self.assertEqual(res.data.total_amount, Decimal("1800.00"))

        order = Order.objects.get(pk=res.data.order_id)
        self.assertEqual(OrderItem.objects.filter(order=order).count(), 1)
        self.assertEqual(OrderItem.objects.get(order=order).unit_price, Decimal("1000.00"))

        self.conv.refresh_from_db()
        self.assertEqual(self.conv.last_processed_message_id, self.msg1.id)
        self.assertEqual(Notification.objects.filter(conversation=self.conv).count(), 1)
        self.assertEqual(WorkflowRun.objects.filter(conversation=self.conv).count(), 1)

    def test_insert_order_is_idempotent_without_side_effects(self):
        inp = self._make_order_input()
        first = insert_order(inp, last_processed_message_id=self.msg1.id, model="gpt-test")
        second = insert_order(inp, last_processed_message_id=self.msg2.id, model="gpt-test")

        self.assertTrue(first.status=="ok" and second.status=="ok")
        self.assertFalse(second.data.already_existed)
        self.assertFalse(first.data.already_existed)
        self.assertEqual(Order.objects.count(), 2)
        self.assertEqual(Notification.objects.count(), 2)
        self.assertEqual(WorkflowRun.objects.count(), 2)

    def test_insert_order_rejects_inactive_product_and_excess_discount(self):
        bad_prod = insert_order(
            self._make_order_input(sku="SKU-OFF"),
            last_processed_message_id=self.msg1.id,
            model="gpt-test",
        )
        self.assertFalse(bad_prod.status=="ok")
        self.assertEqual(bad_prod.error.code, ErrorCode.VALIDATION_FAILED)

        bad_discount = insert_order(
            self._make_order_input(qty=1, discount=Decimal("5000.00")),
            last_processed_message_id=self.msg1.id,
            model="gpt-test",
        )
        self.assertFalse(bad_discount.status=="ok")
        self.assertEqual(bad_discount.error.code, ErrorCode.VALIDATION_FAILED)
        self.assertEqual(Order.objects.count(), 0)

    def test_insert_order_integrity_error_returns_existing_if_won_race(self):
        inp = self._make_order_input()
        existing_order = Order.objects.create(
            conversation=self.conv,
            customer=self.customer,
            customer_nom="Diop",
            customer_prenom="Awa",
            status="in_progress",
            total_amount=Decimal("1000.00"),
            discount=Decimal("0.00"),
        )

        with patch("agent.tools.write_db_functions._insert_order", side_effect=IntegrityError):
            # Simule qu'un autre workflow a inséré la commande pendant la course
            with patch.object(Order.objects, "filter") as mock_filter:
                mock_filter.return_value.first.side_effect = [None, existing_order]
                res = insert_order(inp, last_processed_message_id=self.msg1.id, model="gpt-test")

        self.assertTrue(res.status=="ok")
        self.assertTrue(res.data.already_existed)
        self.assertEqual(res.data.order_id, str(existing_order.id))

    def test_insert_order_warning_creates_dedups_fields_and_blocks_oversize(self):
        oversize = CreateOrderWarningInput(
            conversation_id=self.conv.id,
            partial_payload={"blob": "x" * (MAX_PAYLOAD_BYTES + 10)},
            missing_fields=["address"],
        )
        too_big = insert_order_warning(oversize, last_processed_message_id=self.msg1.id,
                                       model="gemini")
        self.assertFalse(too_big.status=="ok")
        self.assertEqual(too_big.error.code, ErrorCode.INVALID_INPUT)

        valid_warn = CreateOrderWarningInput(
            conversation_id=self.conv.id,
            partial_payload={"nom": "Diop"},
            missing_fields=["phone", "phone", "address"],
        )
        w1 = insert_order_warning(valid_warn, last_processed_message_id=self.msg1.id, model="gpt-4o")
        w2 = insert_order_warning(valid_warn, last_processed_message_id=self.msg2.id, model="gpt-4o")

        self.assertTrue(w1.status=="ok")
        self.assertTrue(w2.status=="ok")
        self.assertFalse(w1.data.already_existed)
        warning = OrderWarning.objects.get(pk=w1.data.warning_id)
        self.assertEqual(warning.missing_fields, '["phone", "address"]')