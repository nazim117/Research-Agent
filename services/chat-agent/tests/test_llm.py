"""Unit tests for llm.py — deploy-time-only LLM dispatcher.

Provider and model are fixed by env vars (LLM_PROVIDER, OPENAI_*, OLLAMA_*).
End-user requests cannot override them.  All HTTP calls are intercepted with
unittest.mock — no real network needed.
"""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException

import llm as llm_module
from llm import (
    LLMResult,
    TokenUsage,
    agent_reply,
    chat,
    chat_with_usage,
    validate_llm_config,
)

MESSAGES = [{"role": "user", "content": "hello"}]


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _mock_response(status: int, body: dict) -> MagicMock:
    r = MagicMock()
    r.status_code = status
    r.json.return_value = body
    r.text = json.dumps(body)
    return r


def _ollama_ok(content: str) -> MagicMock:
    return _mock_response(200, {"message": {"role": "assistant", "content": content}})


def _openai_ok(content: str) -> MagicMock:
    return _mock_response(
        200, {"choices": [{"message": {"role": "assistant", "content": content}}]}
    )


# ─── Ollama backend ───────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_ollama_returns_content():
    mock_client = AsyncMock()
    mock_client.__aenter__.return_value.post = AsyncMock(return_value=_ollama_ok("hi from ollama"))
    with patch("llm.httpx.AsyncClient", return_value=mock_client), patch("llm.settings") as s:
        s.llm_provider = "ollama"
        s.ollama_base_url = "http://localhost:11434"
        s.ollama_chat_model = "llama3"
        s.llm_timeout_s = 120.0
        result = await chat(MESSAGES)
    assert result == "hi from ollama"


@pytest.mark.asyncio
async def test_ollama_502_on_non_200():
    mock_client = AsyncMock()
    mock_client.__aenter__.return_value.post = AsyncMock(
        return_value=_mock_response(500, {"error": "internal"})
    )
    with patch("llm.httpx.AsyncClient", return_value=mock_client), patch("llm.settings") as s:
        s.ollama_base_url = "http://localhost:11434"
        s.ollama_chat_model = "llama3"
        s.llm_timeout_s = 120.0
        with pytest.raises(HTTPException) as exc:
            await llm_module._chat_ollama(MESSAGES)
    assert exc.value.status_code == 502


async def _ask_ollama(response: MagicMock) -> tuple:
    """(what _chat_ollama returned, the request it sent)"""
    with patch("llm.httpx.AsyncClient") as client_cls, patch.object(llm_module.settings, "ollama_num_ctx", 16384):
        post = client_cls.return_value.__aenter__.return_value.post = AsyncMock(return_value=response)
        result = await llm_module._chat_ollama(MESSAGES)
    return result, post.call_args.kwargs["json"]


async def test_ollama_never_drops_messages_silently():
    _, sent = await _ask_ollama(_ollama_ok("hi"))
    assert sent["options"] == {"num_ctx": 16384}
    assert sent["truncate"] is False and sent["shift"] is False


async def test_ollama_says_when_the_prompt_is_too_long():
    with pytest.raises(HTTPException, match="OLLAMA_NUM_CTX"):
        await _ask_ollama(_mock_response(400, {"error": "the prompt is longer than the context length"}))


async def test_ollama_reports_a_cut_off_reply():
    cut = {"message": {"content": "half an ans"}, "done_reason": "length"}
    result, _ = await _ask_ollama(_mock_response(200, cut))
    assert (result.text, result.truncated) == ("half an ans", True)
    with pytest.raises(HTTPException, match="OLLAMA_NUM_CTX"):
        await _ask_ollama(_mock_response(200, {**cut, "message": {"content": ""}}))


@pytest.mark.asyncio
async def test_ollama_uses_configured_timeout():
    with patch("llm.httpx.AsyncClient") as client_cls, patch("llm.settings") as s:
        s.ollama_base_url = "http://localhost:11434"
        s.ollama_chat_model = "llama3"
        s.llm_timeout_s = 600.0
        client_cls.return_value.__aenter__.return_value.post = AsyncMock(return_value=_ollama_ok("hi"))
        await llm_module._chat_ollama(MESSAGES)
    assert client_cls.call_args.kwargs["timeout"] == 600.0


# ─── OpenAI-compatible backend ────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_openai_compatible_returns_content():
    mock_client = AsyncMock()
    mock_client.__aenter__.return_value.post = AsyncMock(
        return_value=_openai_ok("hi from openai-compatible")
    )
    with patch("llm.httpx.AsyncClient", return_value=mock_client), patch("llm.settings") as s:
        s.openai_base_url = "https://models.github.ai/inference"
        s.openai_api_key = "ghp_test"
        s.openai_model = "openai/gpt-4o-mini"
        s.openai_provider_label = "GitHub Models"
        s.llm_max_tokens = 8192
        s.llm_timeout_s = 120.0
        result = await llm_module._chat_openai_compatible(MESSAGES)
    assert result.text == "hi from openai-compatible"
    assert result.truncated is False


@pytest.mark.asyncio
async def test_openai_compatible_502_on_non_200():
    mock_client = AsyncMock()
    mock_client.__aenter__.return_value.post = AsyncMock(
        return_value=_mock_response(401, {"error": "unauthorized"})
    )
    with patch("llm.httpx.AsyncClient", return_value=mock_client), patch("llm.settings") as s:
        s.openai_base_url = "https://models.github.ai/inference"
        s.openai_api_key = "bad-key"
        s.openai_model = "openai/gpt-4o-mini"
        s.openai_provider_label = "GitHub Models"
        s.llm_max_tokens = 8192
        s.llm_timeout_s = 120.0
        with pytest.raises(HTTPException) as exc:
            await llm_module._chat_openai_compatible(MESSAGES)
    assert exc.value.status_code == 502


# ─── Output-token cap and timeout (LLM_MAX_TOKENS / LLM_TIMEOUT_S) ────────────

def _openai_settings(s, max_tokens=8192, timeout=120.0):
    s.llm_provider = "openai_compatible"
    s.openai_base_url = "https://api.deepseek.com/v1"
    s.openai_api_key = "sk-test"
    s.openai_model = "deepseek-chat"
    s.openai_provider_label = "DeepSeek"
    s.llm_max_tokens = max_tokens
    s.llm_timeout_s = timeout


def _choice_response(content, finish_reason="stop", reasoning=None) -> MagicMock:
    message = {"role": "assistant", "content": content}
    if reasoning is not None:
        message["reasoning_content"] = reasoning
    return _mock_response(200, {
        "choices": [{"message": message, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 50, "total_tokens": 60},
    })


async def _call_openai(response, **settings_kw):
    """Run _chat_openai_compatible against one canned response; return
    (result, the JSON payload sent, the kwargs AsyncClient was built with)."""
    with patch("llm.httpx.AsyncClient") as client_cls, patch("llm.settings") as s:
        _openai_settings(s, **settings_kw)
        post = AsyncMock(return_value=response)
        client_cls.return_value.__aenter__.return_value.post = post
        result = await llm_module._chat_openai_compatible(MESSAGES)
    return result, post.call_args.kwargs["json"], client_cls.call_args.kwargs


@pytest.mark.asyncio
async def test_openai_sends_configured_max_tokens():
    _, payload, _ = await _call_openai(_choice_response("ok"), max_tokens=4000)
    assert payload["max_tokens"] == 4000


@pytest.mark.asyncio
async def test_openai_max_tokens_zero_sends_no_cap():
    _, payload, _ = await _call_openai(_choice_response("ok"), max_tokens=0)
    assert "max_tokens" not in payload


@pytest.mark.asyncio
async def test_openai_uses_configured_timeout():
    _, _, client_kwargs = await _call_openai(_choice_response("ok"), timeout=300.0)
    assert client_kwargs["timeout"] == 300.0


@pytest.mark.asyncio
async def test_openai_timeout_raises_504_naming_the_setting():
    import httpx
    with patch("llm.httpx.AsyncClient") as client_cls, patch("llm.settings") as s:
        _openai_settings(s, timeout=5.0)
        client_cls.return_value.__aenter__.return_value.post = AsyncMock(
            side_effect=httpx.ReadTimeout("slow")
        )
        with pytest.raises(HTTPException) as exc:
            await llm_module._chat_openai_compatible(MESSAGES)
    assert exc.value.status_code == 504
    assert "LLM_TIMEOUT_S" in exc.value.detail


@pytest.mark.asyncio
async def test_openai_reasoning_ate_whole_budget_raises_clear_error():
    """The original bug: all tokens spent on reasoning, content null."""
    resp = _choice_response(None, finish_reason="length", reasoning="Let me think... " * 100)
    with pytest.raises(HTTPException) as exc:
        await _call_openai(resp, max_tokens=1024)
    assert exc.value.status_code == 502
    assert "LLM_MAX_TOKENS" in exc.value.detail


@pytest.mark.asyncio
async def test_openai_cut_off_reply_is_returned_and_flagged():
    result, _, _ = await _call_openai(
        _choice_response("The answer is part", finish_reason="length")
    )
    assert result.text == "The answer is part"
    assert result.truncated is True


@pytest.mark.asyncio
async def test_openai_reasoning_content_is_not_part_of_reply():
    result, _, _ = await _call_openai(
        _choice_response("42", reasoning="6 times 7 is 42")
    )
    assert (result.text, result.thinking) == ("42", "6 times 7 is 42")
    assert result.truncated is False
    assert result.usage.completion_tokens == 50


@pytest.mark.parametrize("message, expected", [
    ({"content": "Yes", "thinking": "Hm.\n"}, ("Yes", "Hm.")),                  # Ollama
    ({"content": "Yes", "reasoning_content": "Hm."}, ("Yes", "Hm.")),           # DeepSeek
    ({"content": "Yes", "reasoning": "Hm."}, ("Yes", "Hm.")),                   # Groq, OpenRouter
    ({"content": "<think>\nHm.\n</think>\n\nYes"}, ("Yes", "Hm.")),             # left in the text
    ({"content": "[THINK]Hm.[/THINK]Yes"}, ("Yes", "Hm.")),                     # Mistral
    ({"content": "<think>cut off while thin"}, ("", "cut off while thin")),
    ({"content": "Yes"}, ("Yes", "")),                                          # doesn't think
    ({"content": "Yes", "reasoning_content": None}, ("Yes", "")),
    ({"content": "Write <think> first."}, ("Write <think> first.", "")),
])
def test_thinking_is_kept_apart_from_the_reply(message, expected):
    assert llm_module._split_thinking(message) == expected


@pytest.mark.asyncio
async def test_chat_with_usage_carries_truncated_flag():
    with (
        patch("llm._chat_openai_compatible", new_callable=AsyncMock, return_value=LLMResult("cut", truncated=True)),
        patch("llm.settings") as s,
    ):
        s.llm_provider = "openai_compatible"
        result = await chat_with_usage(MESSAGES)
    assert result.truncated is True


# ─── Dispatcher ───────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_dispatcher_routes_ollama():
    with patch("llm._chat_ollama", new_callable=AsyncMock, return_value=LLMResult("ollama-reply")) as mock_fn, patch("llm.settings") as s:
        s.llm_provider = "ollama"
        result = await chat(MESSAGES)
    mock_fn.assert_called_once_with(MESSAGES)
    assert result == "ollama-reply"


@pytest.mark.asyncio
async def test_dispatcher_routes_openai_compatible():
    with patch("llm._chat_openai_compatible", new_callable=AsyncMock, return_value=LLMResult("cloud-reply")) as mock_fn, patch("llm.settings") as s:
        s.llm_provider = "openai_compatible"
        result = await chat(MESSAGES)
    mock_fn.assert_called_once_with(MESSAGES)
    assert result == "cloud-reply"


@pytest.mark.asyncio
async def test_dispatcher_unknown_provider_raises_500():
    with patch("llm.settings") as s:
        s.llm_provider = "unknown-provider"
        with pytest.raises(HTTPException) as exc:
            await chat(MESSAGES)
    assert exc.value.status_code == 500
    assert "unknown-provider" in exc.value.detail


# ─── Agent replies on Ollama ──────────────────────────────────────────────────

SCHEMA = {"type": "object"}


async def _agent_call(*bodies, schema=SCHEMA, cap=2000, inside=True):
    """chat_with_usage with Ollama answering `bodies` in order: (result, payloads sent)."""
    post = AsyncMock(side_effect=[_mock_response(200, b) for b in bodies])
    with patch("llm.httpx.AsyncClient") as client_cls, patch("llm.settings") as s:
        client_cls.return_value.__aenter__.return_value.post = post
        s.llm_provider, s.ollama_chat_model = "ollama", "qwen3"
        s.ollama_base_url, s.llm_timeout_s = "http://ollama", 120.0
        s.ollama_num_ctx, s.ollama_agent_max_tokens = 8192, cap
        try:
            if inside:
                with agent_reply(schema):
                    result = await chat_with_usage(MESSAGES)
            else:
                result = await chat_with_usage(MESSAGES)
        except HTTPException as exc:
            result = exc
    return result, [c.kwargs["json"] for c in post.await_args_list]


def _body(content, done="stop", tokens=3):
    return {"message": {"content": content}, "done_reason": done, "prompt_eval_count": 7, "eval_count": tokens}


async def test_agent_replies_are_limited_in_form_and_length():
    result, [sent] = await _agent_call(_body("{}"))
    assert result.text == "{}"
    assert sent["format"] == SCHEMA and sent["options"] == {"num_ctx": 8192, "num_predict": 2000}
    assert sent["truncate"] is False and sent["shift"] is False
    assert "think" not in sent, "a model that thinks still may"


async def test_other_ollama_calls_are_not_limited():
    # Transcripts, flashcards, the report, the judge: long and in other formats.
    result, [sent] = await _agent_call(_body("long text", "length"), inside=False)
    assert result.text == "long text" and result.truncated
    assert "format" not in sent and sent["options"] == {"num_ctx": 8192}


async def test_a_plain_text_agent_reply_has_a_cap_but_no_format():
    _, [sent] = await _agent_call(_body("ok"), schema=None)
    assert "format" not in sent and sent["options"]["num_predict"] == 2000


async def test_a_reply_that_never_ends_is_tried_once_more_without_thinking():
    # Seen with qwen3:8b: it thought until its context was full, then timed out.
    result, sent = await _agent_call(_body("", "length", 2000), _body("{}", tokens=50))
    assert result == LLMResult("{}", TokenUsage(14, 2050, 2064)), "both tries count"
    assert sent[1]["think"] is False and sent[1]["options"] == {"num_ctx": 8192, "num_predict": 4000}
    assert sent[1]["format"] == SCHEMA


@pytest.mark.parametrize("tokens, setting", [
    (4000, "OLLAMA_AGENT_MAX_TOKENS"),
    (900, "OLLAMA_NUM_CTX"),         # stopped before the cap: the context was full
])
async def test_a_reply_cut_off_twice_is_an_error(tokens, setting):
    error, sent = await _agent_call(_body("", "length", 2000), _body('{"answer": "It', "length", tokens))
    assert len(sent) == 2
    assert error.status_code == 502 and setting in error.detail


async def test_no_cap_when_it_is_zero():
    result, [sent] = await _agent_call(_body("{}", "length"), cap=0)
    assert result.text == "{}" and "num_predict" not in sent["options"] and sent["format"] == SCHEMA


async def test_the_cloud_backend_is_sent_no_schema():
    with agent_reply(SCHEMA):
        _, payload, _ = await _call_openai(
            _mock_response(200, {"choices": [{"message": {"content": "hi"}}]})
        )
    assert "format" not in payload


# ─── chat_with_usage ──────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_chat_with_usage_returns_text_and_usage_ollama():
    usage = {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17}
    with (
        patch("llm._chat_ollama", new_callable=AsyncMock, return_value=LLMResult("hi", TokenUsage.from_dict(usage))),
        patch("llm.settings") as s,
    ):
        s.llm_provider = "ollama"
        result = await chat_with_usage(MESSAGES)
    assert result == LLMResult(text="hi", usage=TokenUsage(12, 5, 17))


@pytest.mark.asyncio
async def test_chat_with_usage_returns_text_and_usage_openai_compatible():
    usage = {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120}
    with (
        patch("llm._chat_openai_compatible", new_callable=AsyncMock, return_value=LLMResult("yo", TokenUsage.from_dict(usage))),
        patch("llm.settings") as s,
    ):
        s.llm_provider = "openai_compatible"
        result = await chat_with_usage(MESSAGES)
    assert result.text == "yo"
    assert result.usage == TokenUsage(prompt_tokens=100, completion_tokens=20, total_tokens=120)


@pytest.mark.asyncio
async def test_chat_with_usage_tolerates_missing_usage_fields():
    with (
        patch("llm._chat_ollama", new_callable=AsyncMock, return_value=LLMResult("hi")),
        patch("llm.settings") as s,
    ):
        s.llm_provider = "ollama"
        result = await chat_with_usage(MESSAGES)
    assert result.usage == TokenUsage(0, 0, 0)


@pytest.mark.asyncio
async def test_chat_with_usage_ollama_backend_end_to_end():
    """Real _chat_ollama parsing: Ollama's eval counts become TokenUsage."""
    resp = _mock_response(200, {
        "message": {"role": "assistant", "content": "hello back"},
        "prompt_eval_count": 7,
        "eval_count": 3,
    })
    with patch("llm.httpx.AsyncClient") as client_cls:
        client_cls.return_value.__aenter__.return_value.post = AsyncMock(return_value=resp)
        with patch("llm.settings") as s:
            s.llm_provider = "ollama"
            s.ollama_chat_model = "llama3"
            s.llm_timeout_s = 120.0
            s.ollama_base_url = "http://ollama"
            result = await chat_with_usage(MESSAGES)
    assert result == LLMResult(text="hello back", usage=TokenUsage(7, 3, 10))


@pytest.mark.asyncio
async def test_chat_with_usage_unknown_provider_raises_500():
    with patch("llm.settings") as s:
        s.llm_provider = "nope"
        with pytest.raises(HTTPException) as exc:
            await chat_with_usage(MESSAGES)
    assert exc.value.status_code == 500


# ─── Startup validation ────────────────────────────────────────────────────────

def test_validate_ollama_ok():
    with patch("llm.settings") as s:
        s.llm_provider = "ollama"
        s.ollama_chat_model = "llama3"
        validate_llm_config()  # must not raise


def test_validate_ollama_empty_model_raises():
    with patch("llm.settings") as s:
        s.llm_provider = "ollama"
        s.ollama_chat_model = ""
        with pytest.raises(RuntimeError, match="OLLAMA_CHAT_MODEL"):
            validate_llm_config()


def test_validate_openai_compatible_ok():
    with patch("llm.settings") as s:
        s.llm_provider = "openai_compatible"
        s.openai_base_url = "https://models.github.ai/inference"
        s.openai_api_key = "ghp_test"
        s.openai_model = "openai/gpt-4o-mini"
        validate_llm_config()  # must not raise


@pytest.mark.parametrize("missing_field", [
    "openai_base_url",
    "openai_api_key",
    "openai_model",
])
def test_validate_openai_missing_field_raises(missing_field):
    with patch("llm.settings") as s:
        s.llm_provider = "openai_compatible"
        s.openai_base_url = "https://models.github.ai/inference"
        s.openai_api_key = "ghp_test"
        s.openai_model = "openai/gpt-4o-mini"
        setattr(s, missing_field, "")
        with pytest.raises(RuntimeError, match=missing_field.upper()):
            validate_llm_config()


def test_validate_unknown_provider_raises():
    with patch("llm.settings") as s:
        s.llm_provider = "bad-provider"
        with pytest.raises(RuntimeError, match="bad-provider"):
            validate_llm_config()
