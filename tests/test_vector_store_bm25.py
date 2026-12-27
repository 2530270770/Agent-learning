"""Unit tests for Milvus BM25 sparse search and schema."""
import sys
from types import SimpleNamespace

from app.rag.vector_store import MilvusVectorStore


class FakeClient:
    def __init__(self): self.last_search=None
    def has_collection(self, name): return True
    def load_collection(self, collection_name): pass
    def search(self, **kwargs):
        self.last_search=kwargs
        return [[{"id":"c1","distance":3.7,"entity":{
            "chunk_id":"c1","content":"Milvus BM25","source":"guide.md",
            "metadata":{"team":"infra"}}}]]
    def close(self): pass

def test_bm25_parameters_are_validated_before_connecting():
    import pytest

    with pytest.raises(ValueError, match="bm25_k1"):
        MilvusVectorStore(client=FakeClient(), dimension=3, enable_bm25=True,
                          bm25_k1=1.0)
    with pytest.raises(ValueError, match="bm25_b"):
        MilvusVectorStore(client=FakeClient(), dimension=3, enable_bm25=True,
                          bm25_b=1.1)


def test_sparse_search_uses_raw_text_bm25_and_filter():
    client=FakeClient()
    store=MilvusVectorStore(client=client, dimension=3, enable_bm25=True,
                            collection_name="knowledge_chunks_sparse")
    hits=store.search_sparse("Milvus BM25",top_k=4,filters={"source":"guide.md","team":"infra"})
    assert client.last_search["data"] == ["Milvus BM25"]
    assert client.last_search["anns_field"] == "sparse_embedding"
    assert client.last_search["search_params"] == {"metric_type":"BM25","params":{}}
    assert client.last_search["filter"] == 'source == "guide.md" and metadata["team"] == "infra"'
    assert hits[0].score_metric == "BM25"
    assert hits[0].payload["team"] == "infra"

def test_bm25_schema_creates_analyzer_function_and_sparse_index(monkeypatch):
    class Schema:
        def __init__(self):
            self.fields = []
            self.functions = []

        def add_field(self, **kwargs):
            self.fields.append(kwargs)

        def add_function(self, fn):
            self.functions.append(fn)

    class Indexes:
        def __init__(self):
            self.items = []

        def add_index(self, **kwargs):
            self.items.append(kwargs)

    class Client(FakeClient):
        def has_collection(self, name):
            return False

        def create_schema(self, **kwargs):
            self.schema = Schema()
            return self.schema

        def prepare_index_params(self):
            self.indexes = Indexes()
            return self.indexes

        def create_collection(self, **kwargs):
            self.created = kwargs
    class Fn:
        def __init__(self,**kwargs): self.kwargs=kwargs
    monkeypatch.setitem(sys.modules,"pymilvus",SimpleNamespace(
        DataType=SimpleNamespace(VARCHAR="VARCHAR",INT64="INT64",JSON="JSON",
          FLOAT_VECTOR="FLOAT_VECTOR",SPARSE_FLOAT_VECTOR="SPARSE_FLOAT_VECTOR"),
        Function=Fn,FunctionType=SimpleNamespace(BM25="BM25")))
    c=Client()
    MilvusVectorStore(client=c,dimension=3,enable_bm25=True)
    content=next(x for x in c.schema.fields if x["field_name"]=="content")
    assert content["enable_analyzer"] is True
    assert content["analyzer_params"] == {"type":"chinese"}
    assert any(x["field_name"]=="sparse_embedding" for x in c.schema.fields)
    assert c.schema.functions[0].kwargs["function_type"] == "BM25"
    assert "params" not in c.schema.functions[0].kwargs
    sparse_index = next(
        x for x in c.indexes.items if x["field_name"] == "sparse_embedding"
    )
    assert sparse_index["metric_type"] == "BM25"
    assert sparse_index["params"] == {
        "inverted_index_algo": "DAAT_MAXSCORE",
        "bm25_k1": 1.2,
        "bm25_b": 0.75,
    }
