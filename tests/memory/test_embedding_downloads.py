"""Loading the embedding model draws nothing on the terminal.

On a first run sentence-transformers downloads the model through
huggingface_hub, whose progress bars go straight to stderr whenever it is a
terminal: in the CLI, over its prompt. The load turns them off, and says in
one warning that it downloads; ``embed_text`` draws no "Batches" bar, which
sentence-transformers shows by default when its logger is at info.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from agentic_cli.memory import EmbeddingService
from agentic_cli.memory._core import embeddings as embeddings_module
from tests.memory.kb_extra import require_kb_module
from tests.memory.kb_storage import LogRecorder

MINILM = "sentence-transformers/all-MiniLM-L6-v2"


def _fake_sentence_transformers(
    monkeypatch, on_load=lambda: None, encode_calls=None
) -> None:
    """A ``sentence_transformers`` module whose model loads by calling ``on_load``."""

    class SentenceTransformer:
        def __init__(self, name, device=None):
            on_load()

        def get_sentence_embedding_dimension(self):
            return 3

        def encode(self, texts, **kwargs):
            import numpy as np

            if encode_calls is not None:
                encode_calls.append(kwargs)
            return np.zeros(3, dtype="float32")

    module = types.SimpleNamespace(SentenceTransformer=SentenceTransformer)
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)


@pytest.fixture
def hub_bars():
    """huggingface_hub's progress-bar switch, on at the start and after the test."""
    utils = require_kb_module("huggingface_hub.utils")
    utils.enable_progress_bars()
    yield utils
    utils.enable_progress_bars()


@pytest.fixture
def empty_cache(monkeypatch, tmp_path) -> Path:
    """The cache sentence-transformers reads, empty: every model downloads."""
    require_kb_module("huggingface_hub")
    cache = tmp_path / "st-cache"
    cache.mkdir()
    monkeypatch.setenv("SENTENCE_TRANSFORMERS_HOME", str(cache))
    return cache


def _cache_model(cache: Path, repo: str, files: tuple[str, ...]) -> None:
    """``files`` of ``repo`` in a Hugging Face cache, as a download leaves them."""
    folder = cache / ("models--" + repo.replace("/", "--"))
    (folder / "refs").mkdir(parents=True)
    (folder / "refs" / "main").write_text("abc123")
    snapshot = folder / "snapshots" / "abc123"
    snapshot.mkdir(parents=True)
    for name in files:
        (snapshot / name).write_text("{}")


class TestProgressBars:
    def test_hugging_face_progress_bars_are_off_while_the_model_loads(
        self, monkeypatch, hub_bars
    ):
        seen: list[bool] = []
        _fake_sentence_transformers(
            monkeypatch,
            on_load=lambda: seen.append(hub_bars.are_progress_bars_disabled()),
        )

        assert EmbeddingService(model_name="fake", device="cpu").embedding_dim == 3

        assert seen == [True]
        assert not hub_bars.are_progress_bars_disabled()

    def test_a_load_that_fails_turns_the_bars_back_on(self, monkeypatch, hub_bars):
        def fail():
            raise OSError("no network")

        _fake_sentence_transformers(monkeypatch, on_load=fail)

        with pytest.raises(OSError, match="no network"):
            EmbeddingService(model_name="fake", device="cpu").embedding_dim

        assert not hub_bars.are_progress_bars_disabled()

    def test_bars_the_application_turned_off_stay_off(self, monkeypatch, hub_bars):
        _fake_sentence_transformers(monkeypatch)
        hub_bars.disable_progress_bars()

        EmbeddingService(model_name="fake", device="cpu").embedding_dim

        assert hub_bars.are_progress_bars_disabled()

    def test_embed_text_draws_no_progress_bar(self, monkeypatch):
        calls: list[dict] = []
        _fake_sentence_transformers(monkeypatch, encode_calls=calls)
        service = EmbeddingService(model_name="fake", device="cpu")

        service.embed_text("hello")

        assert [call.get("show_progress_bar") for call in calls] == [False]


class TestTheDownloadNotice:
    def test_a_model_not_in_the_cache_is_said_before_it_loads(
        self, monkeypatch, empty_cache
    ):
        log = LogRecorder().install(monkeypatch, embeddings_module)
        said_at_load: list[int] = []

        def on_load() -> None:
            said_at_load.append(len(log.warnings("embedding_model_downloading")))

        _fake_sentence_transformers(monkeypatch, on_load=on_load)

        EmbeddingService(model_name="all-MiniLM-L6-v2", device="cpu").embedding_dim

        [notice] = log.warnings("embedding_model_downloading")
        assert notice["model"] == "all-MiniLM-L6-v2"
        assert said_at_load == [1]

    def test_a_cached_model_loads_without_a_notice(self, monkeypatch, empty_cache):
        _cache_model(empty_cache, MINILM, ("config.json", "model.safetensors"))
        log = LogRecorder().install(monkeypatch, embeddings_module)
        _fake_sentence_transformers(monkeypatch)

        EmbeddingService(model_name="all-MiniLM-L6-v2", device="cpu").embedding_dim

        assert log.records == []

    def test_a_download_stopped_before_the_weights_is_said_again(
        self, monkeypatch, empty_cache
    ):
        _cache_model(empty_cache, MINILM, ("modules.json", "config.json"))
        log = LogRecorder().install(monkeypatch, embeddings_module)
        _fake_sentence_transformers(monkeypatch)

        EmbeddingService(model_name="all-MiniLM-L6-v2", device="cpu").embedding_dim

        assert len(log.warnings("embedding_model_downloading")) == 1

    def test_a_name_with_its_organization_is_looked_up_as_given(
        self, monkeypatch, empty_cache
    ):
        bge = "BAAI/bge-small-en-v1.5"
        _cache_model(empty_cache, bge, ("config.json", "model.safetensors"))
        log = LogRecorder().install(monkeypatch, embeddings_module)
        _fake_sentence_transformers(monkeypatch)

        EmbeddingService(model_name=bge, device="cpu").embedding_dim

        assert log.records == []

    def test_a_model_in_a_local_folder_loads_without_a_notice(
        self, monkeypatch, empty_cache, tmp_path
    ):
        folder = tmp_path / "my-model"
        folder.mkdir()
        log = LogRecorder().install(monkeypatch, embeddings_module)
        _fake_sentence_transformers(monkeypatch)

        EmbeddingService(model_name=str(folder), device="cpu").embedding_dim

        assert log.records == []
