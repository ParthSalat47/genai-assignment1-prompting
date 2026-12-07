"""Thin wrappers around the LLM back ends.

Each back end exposes generate(system, user, schema) -> (raw_text, meta).
Add a new back end by writing one more class with that method and
registering it in BACKENDS.
"""

import json
import os


class XAIBackend:
    """Grok through xAI's OpenAI-compatible API (default back end).

    The key is read from the XAI_API_KEY environment variable (or from a
    .env file next to this code, see run_experiments.py). Never hard-code it.
    Uses strict JSON-schema structured outputs, so every answer is valid JSON
    that matches the strategy's schema.
    """

    default_model = "grok-4.7"
    base_url = "https://api.x.ai/v1"

    def __init__(self, model=None, **_):
        from openai import OpenAI

        key = os.environ.get("XAI_API_KEY")
        if not key:
            raise SystemExit("XAI_API_KEY is not set. Put it in .env or export it.")
        self.client = OpenAI(api_key=key, base_url=self.base_url, timeout=300)
        self.model = model or self.default_model

    def generate(self, system, user, schema):
        import openai

        kwargs = dict(
            model=self.model,
            temperature=0,
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "conflict_analysis", "schema": schema, "strict": True},
            },
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        try:
            response = self.client.chat.completions.create(**kwargs)
        except openai.BadRequestError as e:
            # Some reasoning models reject temperature; retry without it.
            if "temperature" not in str(e).lower():
                raise
            kwargs.pop("temperature")
            response = self.client.chat.completions.create(**kwargs)
        choice = response.choices[0]
        meta = {
            "model": response.model,
            "stop_reason": choice.finish_reason,
            "input_tokens": getattr(response.usage, "prompt_tokens", None),
            "output_tokens": getattr(response.usage, "completion_tokens", None),
        }
        return choice.message.content or "", meta


class AnthropicBackend:
    """Claude through the official Anthropic SDK.

    Uses structured outputs so the answer is guaranteed to be valid JSON that
    matches the strategy's schema. Credentials: ANTHROPIC_API_KEY, or a
    profile created with `ant auth login`.
    """

    default_model = "claude-opus-5-5"

    def __init__(self, model=None, effort="medium", use_fallback=True):
        import anthropic

        self.client = anthropic.Anthropic()
        self.model = model or self.default_model
        self.effort = effort
        self.use_fallback = use_fallback

    def generate(self, system, user, schema):
        kwargs = dict(
            model=self.model,
            max_tokens=16000,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={
                "effort": self.effort,
                "format": {"type": "json_schema", "schema": schema},
            },
        )
        if self.use_fallback:
            # If a safety classifier declines, the API retries on a fallback
            # model inside the same call.
            response = self.client.beta.messages.create(
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                **kwargs,
            )
        else:
            response = self.client.messages.create(**kwargs)

        meta = {
            "model": response.model,
            "stop_reason": response.stop_reason,
            "input_tokens": response.usage.input_tokens,
            "output_tokens": response.usage.output_tokens,
        }
        if response.stop_reason == "refusal":
            return "", meta
        text = "".join(b.text for b in response.content if b.type == "text")
        return text, meta


class OpenAICompatibleBackend:
    """Any OpenAI-compatible chat endpoint (OpenAI, a university server,
    Ollama, vLLM, ...). Set OPENAI_API_KEY and, for non-OpenAI servers,
    OPENAI_BASE_URL (for Ollama: http://localhost:11434/v1).
    """

    default_model = "gpt-4o-mini"

    def __init__(self, model=None, **_):
        from openai import OpenAI

        self.client = OpenAI(
            api_key=os.environ.get("OPENAI_API_KEY", "not-needed"),
            base_url=os.environ.get("OPENAI_BASE_URL"),
        )
        self.model = model or self.default_model

    def generate(self, system, user, schema):
        # JSON mode is widely supported; the schema itself is spelled out in
        # the prompt, and the answer is validated afterwards.
        response = self.client.chat.completions.create(
            model=self.model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        choice = response.choices[0]
        meta = {
            "model": response.model,
            "stop_reason": choice.finish_reason,
            "input_tokens": getattr(response.usage, "prompt_tokens", None),
            "output_tokens": getattr(response.usage, "completion_tokens", None),
        }
        return choice.message.content or "", meta


class MockBackend:
    """Offline back end for testing the pipeline without an API key.
    Returns a schema-shaped placeholder answer."""

    default_model = "mock"

    def __init__(self, model=None, **_):
        self.model = model or self.default_model

    def generate(self, system, user, schema):
        answer = {}
        for key, spec in schema["properties"].items():
            answer[key] = spec["enum"][0] if "enum" in spec else f"Mock {key}. Second sentence."
        return json.dumps(answer), {"model": self.model, "stop_reason": "mock"}


BACKENDS = {
    "xai": XAIBackend,
    "anthropic": AnthropicBackend,
    "openai": OpenAICompatibleBackend,
    "mock": MockBackend,
}
