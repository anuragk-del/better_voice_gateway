"""List Gemini models that support the Live (bidiGenerateContent) API.

Run this with the same GOOGLE_API_KEY your agents use to find which model
identifiers are valid for Gemini Live speech-to-speech. Set the chosen value
as ``GEMINI_LIVE_MODEL`` (or the agent's ``model_name``).

Usage:
    python agents/scripts/list_gemini_live_models.py
"""

import os
import sys

from google import genai


def main() -> int:
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key:
        print("ERROR: GOOGLE_API_KEY is not set in the environment.", file=sys.stderr)
        return 1

    # Native-audio models are only listed under v1alpha; half-cascade live
    # models appear under v1beta. Query both so nothing is missed.
    found = {}
    for api_version in ("v1beta", "v1alpha"):
        try:
            client = genai.Client(
                api_key=api_key,
                http_options={"api_version": api_version},
            )
            for model in client.models.list():
                actions = list(getattr(model, "supported_actions", None) or [])
                if "bidiGenerateContent" in actions:
                    found.setdefault(model.name, set()).add(api_version)
        except Exception as exc:  # pragma: no cover - diagnostic helper
            print(f"WARN: listing models on {api_version} failed: {exc}", file=sys.stderr)

    if not found:
        print(
            "No Live-capable (bidiGenerateContent) models found for this API key.\n"
            "Your key/project may not have access to the Gemini Live API."
        )
        return 2

    print("Gemini Live-capable models for this API key:\n")
    for name in sorted(found):
        versions = ", ".join(sorted(found[name]))
        print(f"  {name}    (api_version: {versions})")
    print(
        "\nSet GEMINI_LIVE_MODEL to one of the names above. If it only lists under "
        "v1alpha, also set GEMINI_LIVE_API_VERSION=v1alpha."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
