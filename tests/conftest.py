from __future__ import annotations

from pathlib import Path

import pytest

from ara.config import Settings
from ara.container import Container, build_container
from ara.domain import Principal
from ara.ingest import load_directory
from ara.ports import ReasoningModel, WebSearch

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "data" / "sample"

ALICE = Principal(user_id="alice", groups=frozenset({"employees", "engineering"}))
BOB = Principal(user_id="bob", groups=frozenset({"employees"}))
CAROL = Principal(user_id="carol", groups=frozenset({"employees", "exec"}))


def make_settings(**overrides: object) -> Settings:
    base: dict[str, object] = {
        "env": "test",
        "llm_provider": "fake",
        "web_provider": "fake",
        "embedding_provider": "hashing",
        "vector_backend": "memory",
        "reranker": "none",
        "web_blocked_domains": "spam-seo.example",
        "api_keys": "key-alice:alice:employees|engineering|kb-admins,key-bob:bob:employees",
    }
    base.update(overrides)
    return Settings(**base)  # type: ignore[arg-type]


@pytest.fixture(autouse=True)
def _no_real_anthropic_client(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests must never reach the real API: constructing a real client fails loudly."""
    import anthropic

    def _forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("tests must not construct a real Anthropic client")

    monkeypatch.setattr(anthropic, "AsyncAnthropic", _forbidden)
    monkeypatch.setattr(anthropic, "Anthropic", _forbidden)


@pytest.fixture
def settings() -> Settings:
    return make_settings()


async def ready_container(
    settings: Settings, model: ReasoningModel | None = None, web: WebSearch | None = None
) -> Container:
    c = build_container(settings, model=model, web=web)
    await c.start()
    await c.ingestion.ingest(load_directory(SAMPLES))
    return c


@pytest.fixture
async def container(settings: Settings) -> Container:
    return await ready_container(settings)
