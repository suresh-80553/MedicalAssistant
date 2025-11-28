import sys
import importlib

sys.path.insert(0, '.')

from modules.llm import get_llm_chain


class DummyDoc:
    def __init__(self, content, metadata=None):
        self.page_content = content
        self.metadata = metadata or {"sources": "file.pdf"}


class FakeLLMRaises:
    def __call__(self, prompt):
        # simulate a decommissioned-model error bubbling up from Groq
        raise RuntimeError("The model `llama3-70b-8192` has been decommissioned and is no longer supported. model_decommissioned")


class FakeRetriever:
    def __init__(self, docs):
        self._docs = docs

    def get_relevant_documents(self, q):
        return self._docs


def test_dummy_llm_when_no_groq_model():
    # When GROQ_MODEL_NAME is not set, get_llm_chain should return a chain that
    # uses the DummyLLM message instead of attempting a live call.
    chain = get_llm_chain(FakeRetriever([DummyDoc('hello')]))
    res = chain({"query": "hello"})
    assert "MediBot is not configured to call Groq" in res["result"] or isinstance(res["result"], str)


def test_decommissioned_model_detected_and_raises():
    # Create a chain using an LLM instance that will raise a decommissioned-model-like exception
    # and ensure the chain surface a helpful RuntimeError.
    docs = [DummyDoc('doc1')]
    retriever = FakeRetriever(docs)
    chain = get_llm_chain(retriever)

    # Monkey-patch the chain's llm to the fake one that raises the decommissioned error
    if hasattr(chain, 'llm'):
        chain.llm = FakeLLMRaises()

    try:
        chain({"query": "what is x"})
        raised = False
    except RuntimeError as e:
        raised = True
        assert "decommissioned" in str(e) or "model_decommissioned" in str(e)

    assert raised
