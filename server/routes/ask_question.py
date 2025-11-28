from fastapi import APIRouter, Form
from fastapi.responses import JSONResponse
from modules.llm import get_llm_chain
from modules.query_handlers import query_chain
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_google_genai._common import GoogleGenerativeAIError
from google.api_core.exceptions import ResourceExhausted
from modules.load_vectorstore import get_index_dimension
from pinecone import Pinecone
from pydantic import Field
from typing import List, Optional
from logger import logger
import os

router = APIRouter()

@router.post("/ask/")
async def ask_question(question: str = Form(...)):
    try:
        logger.info(f"user query: {question}")

        # Pinecone setup
        pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
        index = pc.Index(os.environ["PINECONE_INDEX_NAME"])

        # Embeddings
        embed_model = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
        try:
            embedded_query = embed_model.embed_query(question)
        except (GoogleGenerativeAIError, ResourceExhausted) as e:
            logger.warning("Google embedding failed for query, trying local fallback: %s", str(e))
            # Try local fallback using sentence-transformers and pick a model that
            # matches the index dimension when possible.
            try:
                from sentence_transformers import SentenceTransformer

                idx_dim = get_index_dimension()
                if idx_dim == 384:
                    model_name = "all-MiniLM-L6-v2"
                elif idx_dim == 768:
                    model_name = "all-mpnet-base-v2"
                else:
                    model_name = "all-MiniLM-L6-v2"

                logger.info(f"Falling back to local encoder '{model_name}' for query embeddings (idx_dim={idx_dim})")
                st = SentenceTransformer(model_name)
                vec = st.encode(question, convert_to_numpy=True)
                embedded_query = vec.tolist()
                # sanity check vector dimension vs index
                if idx_dim is not None and len(embedded_query) != idx_dim:
                    raise RuntimeError(
                        f"Local query embedding size {len(embedded_query)} does not match index dimension {idx_dim}."
                    )
            except Exception as fallback_err:
                logger.exception("Query embedding failed and fallback not available")
                return JSONResponse(
                    status_code=429,
                    content={
                        "error": "Query embedding failed due to Google quota limits and local fallback failed or not installed. Install 'sentence-transformers' or enable Google quota/billing.",
                        "details": str(fallback_err),
                    },
                )

        # Query Pinecone
        res = index.query(vector=embedded_query, top_k=3, include_metadata=True)

        docs = [
            Document(
                page_content=match["metadata"].get("text", ""),
                metadata=match["metadata"]
            ) for match in res["matches"]
        ]

        class SimpleRetriever(BaseRetriever):
            tags: Optional[List[str]] = Field(default_factory=list)
            metadata: Optional[dict] = Field(default_factory=dict)

            def __init__(self, documents: List[Document]):
                super().__init__()
                self._docs = documents

            def _get_relevant_documents(self, query: str) -> List[Document]:
                return self._docs

        retriever = SimpleRetriever(docs)
        chain = get_llm_chain(retriever)
        result = query_chain(chain, question)

        logger.info("query successful")
        return result

    except Exception as e:
        # If the LLM model is decommissioned the runtime message will
        # contain 'decommissioned' or 'model_decommissioned' — return a
        # clearer message so the operator knows to set GROQ_MODEL_NAME.
        msg = str(e)
        if "decommissioned" in msg or "model_decommissioned" in msg:
            logger.exception("LLM model decommissioned error while processing question")
            return JSONResponse(
                status_code=500,
                content={
                    "error": "The configured Groq model appears to be decommissioned. Set GROQ_MODEL_NAME in your .env to a currently supported model and restart the server.",
                    "details": msg,
                    "help": "See https://console.groq.com/docs/deprecations for guidance on supported models."
                },
            )

        logger.exception("Error processing question")
        return JSONResponse(status_code=500, content={"error": msg})