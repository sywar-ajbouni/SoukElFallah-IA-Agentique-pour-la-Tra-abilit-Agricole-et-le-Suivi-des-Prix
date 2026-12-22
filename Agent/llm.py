"""LLM provider factory (Groq free API or local Ollama). There is no rule-based fallback:
the agent needs a real model, so a missing key is a configuration error, not a silent downgrade."""
import os

from dotenv import load_dotenv

load_dotenv()

DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"


class LLMConfigurationError(RuntimeError):
    pass


def get_llm(temperature: float = 0.0):
    provider = os.getenv("LLM_PROVIDER", "groq").strip().lower()
    if provider == "groq":
        api_key = os.getenv("GROQ_API_KEY", "").strip()
        if not api_key or api_key.startswith("gsk_your"):
            raise LLMConfigurationError(
                "GROQ_API_KEY is missing in .env (create a free key at console.groq.com)."
            )
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL),
            api_key=api_key,
            temperature=temperature,
            max_retries=2,
        )
    if provider == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=os.getenv("OLLAMA_MODEL", "llama3.1"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            temperature=temperature,
        )
    raise LLMConfigurationError("LLM_PROVIDER must be 'groq' or 'ollama'.")


def transcribe_audio(filename: str, content: bytes) -> str:
    """Groq Whisper speech-to-text for Tunisian Darja voice notes."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise LLMConfigurationError("GROQ_API_KEY is required for Whisper transcription.")
    from groq import Groq

    result = Groq(api_key=api_key).audio.transcriptions.create(
        file=(filename, content),
        model=os.getenv("GROQ_WHISPER_MODEL", "whisper-large-v3"),
        language="ar",
        response_format="text",
    )
    return result if isinstance(result, str) else result.text
