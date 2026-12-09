from decimal import Decimal
from unittest import TestCase
from unittest.mock import patch

from agent.schema.extraction import OrderStatusHint
from agent.schema.resolution import (MatchStatus, OrderCandidate, ResolvedItem, 
        ExtractedIdentity, TriageOutcome)
from agent.schema.tools import ErrorCode, ProductView, TriageOrderInput
from agent.tools.triage import run_triage_tool, triage


class TriageMinimalTests(TestCase):
    def setUp(self):
        self.catalogue = [
            ProductView(sku="SKU-1", title="Prod 1", price=Decimal("1000.00"), is_active=True),
            ProductView(sku="SKU-OFF", title="Prod Off", price=Decimal("500.00"), is_active=False),
        ]

    def _candidate(self, **overrides) -> OrderCandidate:
        base = dict(
            conversation_id="1",
            customer_id="238",
            identity= ExtractedIdentity(customer_nom="Diop", customer_prenom="Awa",
                    customer_address="Dakar", customer_email="example@gmail.com",
                    customer_phone="221775380192"),
            items=[
                ResolvedItem(
                    product_sku="SKU-1",
                    match_status=MatchStatus.MATCHED,
                    quantity=2,
                )
            ],
            discount=Decimal("200.00"),
            status=None,
            cancel_reason=None,
            ambiguities=[],
        )
        base.update(overrides)
        return OrderCandidate(**base)

    def test_no_order_when_candidate_is_empty(self):
        empty = OrderCandidate(conversation_id="23", customer_id="008",
                               identity=ExtractedIdentity(), items=[])
        res = triage(candidate=empty, catalog=self.catalogue)
        self.assertEqual(res.outcome, TriageOutcome.NO_ORDER)

    def test_complete_triage_builds_valid_order_and_ignores_empty_rows(self):
        cand = self._candidate(
            items=[
                ResolvedItem(),
                ResolvedItem(product_sku="SKU-1", match_status=MatchStatus.MATCHED, quantity=2),
            ]
        )
        res = triage(candidate=cand, catalog=self.catalogue)
        self.assertEqual(res.outcome, TriageOutcome.COMPLETE)
        self.assertIsNotNone(res.valid_order)
        self.assertEqual(res.valid_order.customer_phone, "221775380192")
        self.assertEqual(len(res.valid_order.items), 1)
        self.assertEqual(res.valid_order.items[0].quantity, 2)

    def test_sku_duplicate_and_inactive(self):
        cand = self._candidate(
            items=[
                ResolvedItem(product_sku="SKU-1", match_status=MatchStatus.MATCHED, quantity=1),
                ResolvedItem(product_sku="SKU-1", match_status=MatchStatus.MATCHED, quantity=1),
                ResolvedItem(product_sku="SKU-OFF", match_status=MatchStatus.MATCHED, quantity=1),
            ],
            discount=Decimal("5000.00"),
            ambiguities=["livraison à confirmer"],
        )
        res = triage(candidate=cand, catalog=self.catalogue)
        self.assertEqual(res.outcome, TriageOutcome.INCOMPLETE)
        reasons = {(i["field"], i["reason"]) for i in res.partial_payload["issues"]}
        self.assertIn(("items[1].product_sku", "duplicate"), reasons)
        self.assertIn(("items[2].product_sku", "inactive"), reasons)


    def test_discount_and_ambiguities(self):
        cand = self._candidate(
            items=[
                ResolvedItem(product_sku="SKU-1", match_status=MatchStatus.MATCHED, quantity=1),
            ],
            discount=Decimal("5000.00"),
            ambiguities=["livraison à confirmer"],
        )
        res = triage(candidate=cand, catalog=self.catalogue)
        self.assertEqual(res.outcome, TriageOutcome.INCOMPLETE)
        reasons = {(i["field"], i["reason"]) for i in res.partial_payload["issues"]}

        self.assertIn(("discount", "exceeds_subtotal"), reasons)
        self.assertIn(("ambiguities", "flagged_by_extractor"), reasons)



    def test_incomplete_when_cancelled_without_reason(self):
        cand = self._candidate(status=OrderStatusHint.CANCELLED, cancel_reason="   ")
        res = triage(candidate=cand, catalog=self.catalogue)
        self.assertEqual(res.outcome, TriageOutcome.INCOMPLETE)
        self.assertIn("cancel_reason", res.missing_fields)

    def test_run_triage_tool_fails_when_catalogue_missing(self):
        inp = TriageOrderInput(candidate=self._candidate())
        with patch("agent.tools.triage.triage") as mock_triage:
            res = run_triage_tool(inp, catalogue=[])
        mock_triage.assert_not_called()
        self.assertEqual(res.status, "error")
        self.assertEqual(res.error.code, ErrorCode.NOT_FOUND)