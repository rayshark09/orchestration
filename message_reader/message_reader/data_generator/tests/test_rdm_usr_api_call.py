from unittest.mock import MagicMock, patch
import pytest


from data_generator.utils.process_function import _fetch_random_users
from data_generator.utils import process_function

def _fake_api_response(count: int, start: int = 1) -> MagicMock:
    resp = MagicMock()
    resp.raise_for_status.return_value = None
    resp.json.return_value = {
        "results": [
            {
                "name": {"first": f"First{i}", "last": f"Last{i}"},
                "email": f"u{i}@example.com",
                "phone": f"01 02 03 04 {i:02d}",
                "login": {"username": f"user{i}"},
            }
            for i in range(start, start + count)
        ]
    }
    return resp


def test_fetch_random_users_batches_and_formats(monkeypatch):
    monkeypatch.setattr(process_function, "MAX_RESULTS_PER_REQUEST", 2)

    with patch("data_generator.utils.process_function.requests.get") as mock_get:
        mock_get.side_effect = [_fake_api_response(2, 1), _fake_api_response(1, 3)]
        profiles = _fetch_random_users(3, "client")

    assert len(profiles) == 3
    assert mock_get.call_count == 2
    assert profiles[0]["username"] == "user1_00001"
    assert profiles[2]["prenom"] == "First3"


def test_fetch_random_users_fallback_on_error(monkeypatch):
    monkeypatch.setattr(process_function, "MAX_RESULTS_PER_REQUEST", 5)

    with patch("data_generator.utils.process_function.requests.get") as mock_get:
        mock_get.side_effect = ValueError("API KO")
        profiles = _fetch_random_users(2, "staff")

    assert len(profiles) == 2
    assert all(p["prenom"].startswith("Prenom") for p in profiles)


@pytest.mark.parametrize("n", [0, -3])
def test_fetch_random_users_non_positive(n):
    with patch("data_generator.utils.process_function.requests.get") as mock_get:
        assert _fetch_random_users(n, "client") == []
        mock_get.assert_not_called()