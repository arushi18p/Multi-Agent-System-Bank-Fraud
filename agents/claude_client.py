"""Shared Claude settings, usage limits and error handling."""
import json
import os
import threading
from datetime import date

import anthropic
from dotenv import load_dotenv
from pydantic import ValidationError

load_dotenv()

MODEL = "claude-opus-5-6"
MAX_TOKENS = 16000
MAX_TURNS = 8
# If a safety classifier declines a request, the API retries it on another model.
FALLBACK = {"betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}

# Claude-backed runs allowed per day, across all visitors. Resets on restart.
DAILY_LIMIT = int(os.getenv("CLAUDE_DAILY_LIMIT", "100"))
_usage_lock = threading.Lock()
_usage = {"day": None, "count": 0}

# $ per token for MODEL; used for the estimates in evals.
INPUT_PRICE = 4 / 1_000_000
OUTPUT_PRICE = 20 / 1_000_000


class ClaudeUnavailable(Exception):
    """Claude could not give a usable answer. The message is safe to show users."""


def reserve_daily_run() -> None:
    today = date.today()
    with _usage_lock:
        if _usage["day"] != today:
            _usage.update(day=today, count=0)
        if _usage["count"] >= DAILY_LIMIT:
            raise ClaudeUnavailable("The daily AI limit for this demo has been reached.")
        _usage["count"] += 1


def _call(fn):
    """Run fn(client), turning SDK errors into messages that expose no details."""
    try:
        return fn(anthropic.Anthropic(timeout=120.0))
    except TypeError as e:
        # The SDK raises a plain TypeError when it finds no credentials.
        if "authentication method" not in str(e):
            raise
        raise ClaudeUnavailable("No Claude API key is configured (ANTHROPIC_API_KEY).") from e
    except anthropic.AuthenticationError as e:
        raise ClaudeUnavailable("The Claude API key was rejected.") from e
    except anthropic.RateLimitError as e:
        raise ClaudeUnavailable("Claude is rate limited. Try again shortly.") from e
    except anthropic.APIConnectionError as e:
        raise ClaudeUnavailable("Could not reach Claude.") from e
    except anthropic.APIStatusError as e:
        raise ClaudeUnavailable(f"Claude returned an error ({e.status_code}).") from e
    except (ValidationError, json.JSONDecodeError) as e:
        raise ClaudeUnavailable("Claude's answer was not in the expected format.") from e


def _cost(message) -> float:
    u = message.usage
    return u.input_tokens * INPUT_PRICE + u.output_tokens * OUTPUT_PRICE


def run_with_tools(system, messages, tools, output_format=None):
    """Let Claude call tools until it answers. Returns (final_message, cost)."""
    def go(client):
        extra = {"output_format": output_format} if output_format else {}
        runner = client.beta.messages.tool_runner(
            model=MODEL, max_tokens=MAX_TOKENS, max_iterations=MAX_TURNS,
            output_config={"effort": "medium"}, thread=False,
            system=system, messages=messages, tools=tools, **FALLBACK, **extra,
        )
        final, cost = None, 0.0
        for final in runner:
            cost += _cost(final)
        return final, cost

    final, cost = _call(go)
    if final is None or final.stop_reason != "end_turn":
        raise ClaudeUnavailable("Claude stopped before finishing its answer.")
    return final, cost


def ask_structured(system, prompt, output_format):
    """One request with a fixed answer format. Returns (parsed_answer, cost)."""
    message = _call(lambda client: client.beta.messages.parse(
        model=MODEL, max_tokens=MAX_TOKENS, output_config={"effort": "medium"},
        system=system, messages=[{"role": "user", "content": prompt}],
        output_format=output_format, **FALLBACK,
    ))
    if message.stop_reason != "end_turn" or message.parsed_output is None:
        raise ClaudeUnavailable("Claude stopped before finishing its answer.")
    return message.parsed_output, _cost(message)
