"""Generation settings are strict, immutable, and separate from backend setup."""

import pytest
from pydantic import ValidationError

from forgerl.sdk import GenerationConfig


def test_generation_config_preserves_explicit_token_limit() -> None:
    config = GenerationConfig(max_new_tokens=128)
    assert config.max_new_tokens == 128
    assert config.model_dump() == {"max_new_tokens": 128}


@pytest.mark.parametrize("limit", [0, -1, True, False, 1.0, "128", None])
def test_generation_config_rejects_invalid_limit_without_coercion(limit: object) -> None:
    with pytest.raises(ValidationError, match="max_new_tokens"):
        GenerationConfig(max_new_tokens=limit)  # type: ignore[arg-type]


def test_generation_config_requires_a_limit() -> None:
    with pytest.raises(ValidationError, match="max_new_tokens"):
        GenerationConfig()  # type: ignore[call-arg]


@pytest.mark.parametrize(
    "field,value",
    [
        ("temperature", 0.8),
        ("top_k", 50),
        ("top_p", 0.9),
        ("max_attempts", 3),
        ("expected_policy_version", 0),
        ("model_name_or_path", "tiny"),
        ("schema_version", "1.0"),
    ],
)
def test_generation_config_rejects_unsupported_or_misplaced_settings(
    field: str, value: object
) -> None:
    with pytest.raises(ValidationError) as caught:
        GenerationConfig.model_validate({"max_new_tokens": 16, field: value})
    assert any(
        error["loc"] == (field,) and error["type"] == "extra_forbidden"
        for error in caught.value.errors()
    )


def test_generation_config_is_frozen_for_reuse_across_attempts() -> None:
    config = GenerationConfig(max_new_tokens=16)
    with pytest.raises(ValidationError, match="frozen"):
        config.max_new_tokens = 32  # type: ignore[misc]
    assert config.max_new_tokens == 16


def test_generation_config_round_trips_json_with_strict_scalar_validation() -> None:
    config = GenerationConfig(max_new_tokens=1)
    assert GenerationConfig.model_validate_json(config.model_dump_json()) == config
    with pytest.raises(ValidationError, match="max_new_tokens"):
        GenerationConfig.model_validate_json('{"max_new_tokens": "1"}')
