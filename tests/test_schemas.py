import pytest
from pydantic import ValidationError

from src.config import PCA_COLS
from src.serving.schemas import MAX_BATCH, BatchRequest, Transaction


def test_valid_payload(valid_payload):
    t = Transaction(**valid_payload)
    assert t.Amount == 25.5


def test_pca_fields_optional(valid_payload):
    for c in PCA_COLS:
        valid_payload.pop(c)
    t = Transaction(**valid_payload)
    assert t.model_dump()["V1"] is None


@pytest.mark.parametrize("field,value", [
    ("Amount", -1.0),
    ("Amount", "abc"),
    ("Time", -10.0),
    ("V14", 1e6),
    ("V3", float("nan")),
    ("V4", float("inf")),
    ("transaction_id", ""),
    ("transaction_id", "bad id;"),
])
def test_invalid_values_rejected(valid_payload, field, value):
    valid_payload[field] = value
    with pytest.raises(ValidationError):
        Transaction(**valid_payload)


def test_extra_fields_forbidden(valid_payload):
    with pytest.raises(ValidationError):
        Transaction(**valid_payload, card_number="4111")


def test_required_fields(valid_payload):
    valid_payload.pop("Amount")
    with pytest.raises(ValidationError):
        Transaction(**valid_payload)


def test_batch_limits(valid_payload):
    with pytest.raises(ValidationError):
        BatchRequest(transactions=[])
    with pytest.raises(ValidationError):
        BatchRequest(transactions=[valid_payload] * (MAX_BATCH + 1))
    assert len(BatchRequest(transactions=[valid_payload] * 3).transactions) == 3
