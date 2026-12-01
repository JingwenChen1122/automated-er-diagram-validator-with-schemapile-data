from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any

from src.core.constants import (
    ERROR_TYPES,
    METHOD_LLM_BASED,
)
from src.core.io import (
    load_method_inputs,
    write_predictions,
)
from src.core.models import (
    Prediction,
    PredictionError,
)
from src.core.validator_interface import BaseValidator

PROMPT_PATH = Path(__file__).with_name("prompt.txt")

DEFAULT_MODEL = "gpt-4o-mini"
DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_RETRIES = 4
DEFAULT_SEED = 811

# Only these fields are shown to the LLM. case_id, description and
# metadata are withheld: they carry answer-bearing or provenance data.
PROMPT_FIELDS = (
    "domain",
    "entities",
    "relationships",
    "requirements",
)


def build_case_payload(case: dict[str, Any]) -> dict[str, Any]:
    """Return the leakage-free view of a case that the LLM sees."""
    return {key: case[key] for key in PROMPT_FIELDS}


def load_prompt_template(path: Path = PROMPT_PATH) -> str:
    return path.read_text(encoding="utf-8")


def render_prompt(template: str, case: dict[str, Any]) -> str:
    case_json = json.dumps(
        build_case_payload(case),
        indent=1,
        ensure_ascii=False,
    )
    return template.replace("{case_json}", case_json)


def extract_json_object(text: str) -> dict[str, Any]:
    """Parse the first JSON object in an LLM reply."""
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("No JSON object in LLM reply.")
        data = json.loads(text[start : end + 1])
    if not isinstance(data, dict):
        raise ValueError("LLM reply is not a JSON object.")
    return data


def _optional_str(value: Any) -> str | None:
    if value is None:
        return None
    value = str(value).strip()
    if not value or value.lower() in {"null", "none"}:
        return None
    return value


def parse_llm_reply(reply: dict[str, Any]) -> list[PredictionError]:
    """Convert a parsed reply into taxonomy-restricted errors."""
    if reply.get("valid") is True:
        return []

    errors: list[PredictionError] = []
    seen: set[tuple] = set()

    for item in reply.get("errors") or []:
        if not isinstance(item, dict):
            continue
        error_type = str(item.get("error_type", "")).strip().upper()
        if error_type not in ERROR_TYPES:
            continue  # unsupported labels are dropped
        error = PredictionError(
            error_type=error_type,
            entity=_optional_str(item.get("entity")),
            attribute=_optional_str(item.get("attribute")),
            relationship=_optional_str(item.get("relationship")),
            message=str(item.get("message") or "").strip()
            or f"LLM reported {error_type}.",
        )
        key = (
            error.error_type,
            error.entity,
            error.attribute,
            error.relationship,
        )
        if key not in seen:
            seen.add(key)
            errors.append(error)

    return errors


class LLMValidator(BaseValidator):
    """
    LLM-based ER validator using any OpenAI-compatible chat API.

    Configuration (environment or constructor):
      LLM_MODEL     model name            (default gpt-4o-mini)
      LLM_BASE_URL  OpenAI-compatible endpoint (default: OpenAI)
      LLM_API_KEY   API key (falls back to OPENAI_API_KEY, GITHUB_TOKEN)
    """

    method_name = METHOD_LLM_BASED

    def __init__(
        self,
        model: str | None = None,
        base_url: str | None = None,
        api_key: str | None = None,
        temperature: float = DEFAULT_TEMPERATURE,
        max_retries: int = DEFAULT_MAX_RETRIES,
        seed: int = DEFAULT_SEED,
        client: Any | None = None,
        prompt_template: str | None = None,
        raw_log_path: str | Path | None = None,
        retry_sleep: float = 2.0,
    ) -> None:
        super().__init__()
        self.model = model or os.getenv("LLM_MODEL", DEFAULT_MODEL)
        self.temperature = temperature
        self.max_retries = max_retries
        self.seed = seed
        self.retry_sleep = retry_sleep
        self.prompt_template = prompt_template or load_prompt_template()
        self.raw_log_path = Path(raw_log_path) if raw_log_path else None
        self.failures = 0
        self.token_usage = {"prompt": 0, "completion": 0}

        if client is None:
            client = self._make_client(base_url, api_key)
        self.client = client

    @staticmethod
    def _make_client(base_url: str | None, api_key: str | None) -> Any:
        from openai import OpenAI

        api_key = (
            api_key
            or os.getenv("LLM_API_KEY")
            or os.getenv("OPENAI_API_KEY")
            or os.getenv("GITHUB_TOKEN")
        )
        if not api_key:
            raise RuntimeError(
                "No API key found. Set LLM_API_KEY or OPENAI_API_KEY "
                "in .env (see .env.example)."
            )
        return OpenAI(
            api_key=api_key,
            base_url=base_url or os.getenv("LLM_BASE_URL") or None,
        )

    def _call_model(self, prompt: str) -> str:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [{"role": "user", "content": prompt}],
            "response_format": {"type": "json_object"},
            "seed": self.seed,
        }
        try:
            response = self.client.chat.completions.create(**kwargs)
        except Exception as exc:
            # Some OpenAI-compatible servers reject seed/response_format.
            if "response_format" in str(exc) or "seed" in str(exc):
                kwargs.pop("response_format", None)
                kwargs.pop("seed", None)
                response = self.client.chat.completions.create(**kwargs)
            else:
                raise
        usage = getattr(response, "usage", None)
        if usage is not None:
            self.token_usage["prompt"] += getattr(usage, "prompt_tokens", 0) or 0
            self.token_usage["completion"] += (
                getattr(usage, "completion_tokens", 0) or 0
            )
        return response.choices[0].message.content or ""

    def _query_with_retries(
        self, prompt: str
    ) -> tuple[dict[str, Any] | None, str, str | None]:
        raw = ""
        last_error: str | None = None
        for attempt in range(self.max_retries + 1):
            try:
                raw = self._call_model(prompt)
                return extract_json_object(raw), raw, None
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                if attempt < self.max_retries:
                    time.sleep(self.retry_sleep * (2**attempt))
        return None, raw, last_error

    def _log_raw(self, record: dict[str, Any]) -> None:
        if self.raw_log_path is None:
            return
        self.raw_log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.raw_log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _validate_case(self, case: dict[str, Any]) -> Prediction:
        prompt = render_prompt(self.prompt_template, case)
        reply, raw, error = self._query_with_retries(prompt)

        self._log_raw(
            {
                "case_id": case["case_id"],
                "model": self.model,
                "raw_response": raw,
                "parse_error": error,
            }
        )

        errors: list[PredictionError] = []
        if reply is None:
            # Unusable reply: counted as a failure and predicted valid
            # (no evidence of an error), so every case gets a prediction.
            self.failures += 1
        else:
            errors = parse_llm_reply(reply)

        return Prediction(
            case_id=case["case_id"],
            method=self.method_name,
            predicted_valid=not errors,
            errors=errors,
            runtime_ms=0.0,
        )


def load_env_file() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description="LLM-based ER validator")
    parser.add_argument("--input", required=True)
    parser.add_argument(
        "--output", default="outputs/llm_based/predictions.jsonl"
    )
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip cases already present in the raw log and reuse them.",
    )
    args = parser.parse_args()

    load_env_file()

    output = Path(args.output)
    raw_log = output.with_name("raw_responses.jsonl")

    cases = load_method_inputs(args.input)
    if args.limit:
        cases = cases[: args.limit]

    validator = LLMValidator(
        model=args.model,
        base_url=args.base_url,
        raw_log_path=raw_log,
    )

    done: dict[str, dict[str, Any]] = {}
    if args.resume and output.exists():
        for line in output.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                done[record["case_id"]] = record
    elif raw_log.exists():
        raw_log.unlink()

    from src.core.io import prediction_to_dict

    records: list[dict[str, Any]] = []
    for index, case in enumerate(cases, start=1):
        if case["case_id"] in done:
            records.append(done[case["case_id"]])
            continue
        prediction = validator.validate(case)
        records.append(prediction_to_dict(prediction))
        if index % 10 == 0 or index == len(cases):
            write_predictions(records, output)
            print(f"[{index}/{len(cases)}] failures={validator.failures}")

    write_predictions(records, output)
    print(
        f"Wrote {len(records)} predictions to {output} "
        f"(model={validator.model}, failures={validator.failures}, "
        f"tokens={validator.token_usage})"
    )


if __name__ == "__main__":
    main()
