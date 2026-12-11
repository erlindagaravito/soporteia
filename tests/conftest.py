import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.factory import construir_sistema  # noqa: E402
from src.llm import LLMClient  # noqa: E402


@pytest.fixture(scope="session")
def sistema():
    """Sistema completo en modo local (sin LLM)."""
    return construir_sistema(LLMClient(api_key=""))
