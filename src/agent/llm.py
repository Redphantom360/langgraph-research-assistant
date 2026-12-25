"""Multi-provider LLM factory with Gemini default, OpenAI/Groq fallbacks, and zero-key demo mode."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")
load_dotenv()


@dataclass(frozen=True)
class ProviderInfo:
    provider: str  # "gemini" | "openai" | "groq" | "demo"
    model: str
    is_live: bool
    reason: str


def resolve_provider(requested: str | None = None) -> ProviderInfo:
    """Resolve which LLM backend to use based on CLI arg / env configuration."""
    pref = (requested or os.getenv("LLM_PROVIDER", "auto")).strip().lower()

    gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    openai_key = os.getenv("OPENAI_API_KEY")
    groq_key = os.getenv("GROQ_API_KEY")

    gemini_model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    openai_model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    groq_model = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

    if pref == "demo":
        return ProviderInfo(
            provider="demo",
            model="deterministic-offline-demo",
            is_live=False,
            reason="Explicitly running in zero-API-key demo mode.",
        )

    if pref == "gemini":
        if gemini_key:
            return ProviderInfo("gemini", gemini_model, True, "Using Google Gemini API.")
        return ProviderInfo(
            "demo",
            "deterministic-offline-demo",
            False,
            "GEMINI_API_KEY not found; fell back gracefully to demo mode.",
        )

    if pref == "openai":
        if openai_key:
            return ProviderInfo("openai", openai_model, True, "Using OpenAI API.")
        return ProviderInfo(
            "demo",
            "deterministic-offline-demo",
            False,
            "OPENAI_API_KEY not found; fell back gracefully to demo mode.",
        )

    if pref == "groq":
        if groq_key:
            return ProviderInfo("groq", groq_model, True, "Using Groq API.")
        return ProviderInfo(
            "demo",
            "deterministic-offline-demo",
            False,
            "GROQ_API_KEY not found; fell back gracefully to demo mode.",
        )

    # Auto-detection priority: Gemini -> OpenAI -> Groq -> Demo
    if gemini_key:
        return ProviderInfo("gemini", gemini_model, True, "Auto-selected Google Gemini API.")
    if openai_key:
        return ProviderInfo("openai", openai_model, True, "Auto-selected OpenAI API.")
    if groq_key:
        return ProviderInfo("groq", groq_model, True, "Auto-selected Groq API.")

    return ProviderInfo(
        provider="demo",
        model="deterministic-offline-demo",
        is_live=False,
        reason="No LLM API key configured; running in zero-key deterministic demo mode.",
    )


def create_chat_model(provider_info: ProviderInfo, temperature: float = 0.2) -> Any | None:
    """Instantiate a LangChain BaseChatModel for the resolved provider (or None in demo mode)."""
    if not provider_info.is_live:
        return None

    if provider_info.provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        return ChatGoogleGenerativeAI(
            model=provider_info.model,
            google_api_key=api_key,
            temperature=temperature,
            max_retries=1,
        )

    if provider_info.provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=provider_info.model,
            api_key=os.getenv("OPENAI_API_KEY"),
            temperature=temperature,
            max_retries=1,
        )

    if provider_info.provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=provider_info.model,
            api_key=os.getenv("GROQ_API_KEY"),
            temperature=temperature,
            max_retries=1,
        )

    return None
