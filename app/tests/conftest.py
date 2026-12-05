"""Shared test setup."""
import pytest


@pytest.fixture(autouse=True)
def _fresh_graph_name_indexes():
    """recall caches the graph-name index per process by versioned collection, which a published graph never
    changes; tests reuse collection names with other data, so every test starts without cached indexes."""
    from kb_pipeline.graph import recall

    recall.clear_name_indexes()
    yield
