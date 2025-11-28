# Import PromptTemplate (try langchain then langchain_core)
try:
    from langchain.prompts import PromptTemplate
except ModuleNotFoundError:
    try:
        from langchain_core.prompts import PromptTemplate
    except ModuleNotFoundError as e:
        raise ImportError(
            "Could not import PromptTemplate. Please install 'langchain' or 'langchain-core'."
        ) from e

# Import RetrievalQA if available. Some langchain versions (and the
# refactor to langchain-core / runnables) don't provide RetrievalQA at
# langchain.chains or langchain_core.chains. We detect this and show a
# helpful error if it's missing so the user can either install a
# compatible langchain version or update the code to the newer API.
RetrievalQA = None
try:
    from langchain.chains import RetrievalQA
except ModuleNotFoundError:
    try:
        from langchain_core.chains import RetrievalQA
    except ModuleNotFoundError:
        RetrievalQA = None



from langchain_groq import ChatGroq
import os
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
# Allow configuring which Groq model to use via environment variable. This
# avoids hard-coding a model that might be decommissioned — set
# GROQ_MODEL_NAME in your .env to a supported model (see Groq console docs).
GROQ_MODEL_NAME = os.getenv("GROQ_MODEL_NAME")

def get_llm_chain(retriever):
    # Safer default behaviour: if the operator hasn't set a GROQ_MODEL_NAME
    # in the environment, do NOT attempt to call a (possibly decommissioned)
    # default model. Instead we use a small DummyLLM that returns a helpful
    # operator-facing message; this prevents opaque runtime 500s for
    # decommissioned models and makes the system safer for development.
    model_name = GROQ_MODEL_NAME
    if not model_name:
        class DummyLLM:
            def __call__(self, prompt_text):
                return (
                    "MediBot is not configured to call Groq — GROQ_MODEL_NAME is not set. "
                    "Set GROQ_MODEL_NAME in your server .env to a supported model and add GROQ_API_KEY. "
                    "Requests will be routed to a properly configured model when set."
                )

        llm = DummyLLM()
    else:
        llm = ChatGroq(groq_api_key=GROQ_API_KEY, model_name=model_name)

    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template="""
You are **MediBot**, an AI-powered assistant trained to help users understand medical documents and health-related questions.

Your job is to provide clear, accurate, and helpful responses based **only on the provided context**.

---

🔍 **Context**:
{context}

🙋‍♂️ **User Question**:
{question}

---

💬 **Answer**:
- Respond in a calm, factual, and respectful tone.
- Use simple explanations when needed.
- If the context does not contain the answer, say: "I'm sorry, but I couldn't find relevant information in the provided documents."
- Do NOT make up facts.
- Do NOT give medical advice or diagnoses.
"""
    )

    if RetrievalQA is not None:
        return RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=retriever,
            chain_type_kwargs={"prompt": prompt},
            return_source_documents=True,
        )

    # Provide a small, compatible fallback so the rest of the project can
    # continue to work even if RetrievalQA isn't present in the installed
    # LangChain package. This implements the minimal protocol used in
    # `modules/query_handlers.py` (callable that accepts {'query': ...} and
    # returns {'result': ..., 'source_documents': [...]}).
    class SimpleRetrievalChain:
        def __init__(self, llm, retriever, prompt):
            self.llm = llm
            self.retriever = retriever
            self.prompt = prompt

        def _get_documents(self, query):
            # support multiple retriever method names
            try:
                if hasattr(self.retriever, "get_relevant_documents"):
                    return self.retriever.get_relevant_documents(query)
                if hasattr(self.retriever, "_get_relevant_documents"):
                    return self.retriever._get_relevant_documents(query)
            except Exception:
                # Some retrievers might be simple callables or prepopulated lists
                pass
            # If retriever is itself an iterable of documents, return those
            try:
                if isinstance(self.retriever, (list, tuple)):
                    return list(self.retriever)
            except Exception:
                pass
            return []

        def _format_prompt(self, context, question):
            # PromptTemplate has a .format method in langchain_core/langchain
            if hasattr(self.prompt, "format"):
                try:
                    return self.prompt.format(context=context, question=question)
                except Exception:
                    # If format fails fall back to simple string interpolation
                    pass

            # If prompt is a string (or formatting fails), construct a basic prompt
            return f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"

        def _call_llm(self, prompt_text):
            # Try several invocation styles to support different LLMs. We try
            # __call__ first, then invoke, then generate. If an invocation
            # fails, detect decommissioned-model errors and raise clear
            # instructions to the operator so they can change GROQ_MODEL_NAME.
            try:
                # Prefer the simplest callable interface first
                if callable(self.llm):
                    try:
                        return self.llm(prompt_text)
                    except Exception as exc:
                        # If the callable raised a model-decommissioned error,
                        # detect it and provide an actionable message.
                        msg = str(exc)
                        if "decommissioned" in msg or "model_decommissioned" in msg:
                            raise RuntimeError(
                                "The configured Groq model appears to have been decommissioned. "
                                "Set the GROQ_MODEL_NAME environment variable to a supported model and restart the server. "
                                "See https://console.groq.com/docs/deprecations for guidance and choose a currently supported model."
                            ) from exc
                        # Fall through and try other invocation styles
                        pass

                if hasattr(self.llm, "invoke"):
                    try:
                        return self.llm.invoke(prompt_text)
                    except Exception as exc:
                        msg = str(exc)
                        if "decommissioned" in msg or "model_decommissioned" in msg:
                            # Give a clear, actionable message for decommissioned Groq models
                            raise RuntimeError(
                                "The configured Groq model appears to have been decommissioned. "
                                "Set the GROQ_MODEL_NAME environment variable to a supported model and restart the server. "
                                "See https://console.groq.com/docs/deprecations for guidance and choose a currently supported model."
                            ) from exc
                        # re-raise to be turned into a helpful RuntimeError below
                        raise

                if hasattr(self.llm, "generate"):
                    # some generate implementations expect a list of prompts
                    gen = self.llm.generate([prompt_text])
                    return gen
            except Exception as e:
                # re-raise with helpful context
                raise RuntimeError(f"LLM invocation failed: {e}") from e

            raise RuntimeError("The configured LLM does not support invocation via __call__, invoke or generate")

        def _extract_text(self, llm_output):
            # Handle a few commonly returned shapes from LLM wrappers
            if llm_output is None:
                return ""
            # Plain string
            if isinstance(llm_output, str):
                return llm_output
            # LangChain-style Generation objects
            if hasattr(llm_output, "generations"):
                try:
                    gens = llm_output.generations
                    # take first generation from first prompt
                    return str(gens[0][0].text) if gens and gens[0] else str(gens)
                except Exception:
                    pass
            # Sometimes LLM returns a dict
            if isinstance(llm_output, dict):
                for key in ("text", "result", "output"):
                    if key in llm_output:
                        return str(llm_output[key])
            # Last resort
            return str(llm_output)

        def __call__(self, inputs: dict):
            query = inputs.get("query") or inputs.get("question")
            if not query:
                raise ValueError("No query provided to the chain")

            docs = self._get_documents(query)
            # build context from documents
            pieces = []
            for d in docs:
                # allow different doc shapes (langchain Document or simple dict)
                try:
                    content = getattr(d, "page_content", None)
                    if content is None and isinstance(d, dict):
                        content = d.get("page_content") or d.get("text") or d.get("content")
                    if content:
                        pieces.append(content)
                except Exception:
                    pass

            context = "\n\n".join(pieces)

            prompt_text = self._format_prompt(context=context, question=query)

            llm_out = self._call_llm(prompt_text)
            result_text = self._extract_text(llm_out)

            # Return a structure that matches RetrievalQA.from_chain_type behaviour
            return {"result": result_text, "source_documents": docs}

    return SimpleRetrievalChain(llm, retriever, prompt)