import pytest

from data_generator.utils.process_function import message_validate
from data_generator.schema.process import LLMConversationMessagesResponse


def _valid_payload(conv_id: str = "conv-1") -> dict:
    return LLMConversationMessagesResponse(
        conversation_id= conv_id,
        messages= [
            {"id":"m1", "sender_id": "s1", "content": "  Bonjour  "},
            {"id":"m2", "sender_id": "s2", "content": "Salut"},
        ],
    )


def test_message_validate_valid():
    res = message_validate(
        payload=_valid_payload("conv-1"),
        expected_message_ids=["m1", "m2"],
        allowed_sender_ids={"s1", "s2"},
        expected_conversation_id="conv-1",
    )

    assert res.conversation_id == "conv-1"
    assert len(res.messages) == 2
    assert res.messages[0].id == "m1"
    assert res.messages[0].content == "Bonjour"


@pytest.mark.parametrize(
    ("payload", "expected_ids", "allowed", "expected_conv"),
    [
        ("not-a-dict", ["m1"], {"s1"}, None),
        (_valid_payload("wrong"), ["m1", "m2"], {"s1", "s2"}, "conv-1"),
        (_valid_payload("conv-1"), ["m1"], {"s1", "s2"}, None),  # mauvais nombre de messages
        (
            {"conversation_id": "conv-1", "messages": [{"sender_id": "unknown", "content": "Hi"}]},
            ["m1"],
            {"s1"},
            None,
        ),
        (
            {"conversation_id": "conv-1", "messages": [{"sender_id": "s1", "content": "   "}]},
            ["m1"],
            {"s1"},
            None,
        ),
    ],
)
def test_message_validate_invalid(payload, expected_ids, allowed, expected_conv):
    with pytest.raises(ValueError):
        message_validate(
            payload=payload,
            expected_message_ids=expected_ids,
            allowed_sender_ids=allowed,
            expected_conversation_id=expected_conv,
        )