import io
import logging

import pytest

from agent_guardrails import GuardrailBackendError
from agent_guardrails.policies.adapters._nemo_runtime import (
    private_nemo_logging,
    strict_self_check_parser,
)


@pytest.mark.parametrize(
    ("answer", "safe"), [("No.", True), ("Yes.", False), ("  nO.\n", True), ("yes", False)]
)
def test_single_word_verdicts_can_have_a_final_period(answer: str, safe: bool) -> None:
    assert strict_self_check_parser(answer) == [safe]


@pytest.mark.parametrize("answer", ["No..", "Yes .", "Yes!", "No. Additional text", "Yes\nNo"])
def test_verdict_parser_rejects_other_punctuation_and_extra_text(answer: str) -> None:
    with pytest.raises(GuardrailBackendError) as exc:
        strict_self_check_parser(answer)
    assert exc.value.failure_class == "invalid_response"


def test_fallback_logging_is_protected_for_new_provider_loggers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream = io.StringIO()
    monkeypatch.setattr(logging, "lastResort", logging.StreamHandler(stream))
    with private_nemo_logging():
        # A new logger with no handlers sends records to logging.lastResort.
        logger = logging.Logger("anthropic.new_client", level=logging.WARNING)
        logger.warning("private model diagnostic")
    logger.warning("provider diagnostic outside the guardrail")
    assert stream.getvalue() == "provider diagnostic outside the guardrail\n"


def test_log_filter_matches_provider_namespaces_and_windows_paths(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING), private_nemo_logging():
        logging.getLogger("httpxproxy").warning("ordinary application diagnostic")
        record = logging.LogRecord(
            "root",
            logging.WARNING,
            r"C:\sdk\nemoguardrails\rails\llm\llmrails.py",
            1,
            "private Windows diagnostic",
            (),
            None,
        )
        logging.getLogger().handle(record)

    assert "ordinary application diagnostic" in caplog.text
    assert "private Windows diagnostic" not in caplog.text
