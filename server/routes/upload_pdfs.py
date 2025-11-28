from fastapi import APIRouter, UploadFile, File
from typing import List
from modules.load_vectorstore import load_vectorstore
from langchain_google_genai._common import GoogleGenerativeAIError
from google.api_core.exceptions import ResourceExhausted
from pinecone.exceptions import PineconeApiException
from fastapi.responses import JSONResponse
from logger import logger


router=APIRouter()

@router.post("/upload_pdfs/")
async def upload_pdfs(files:List[UploadFile] = File(...)):
    try:
        logger.info("Recieved uploaded files")
        load_vectorstore(files)
        logger.info("Document added to vectorstore")
        return {"messages":"Files processed and vectorstore updated"}
    except (GoogleGenerativeAIError, ResourceExhausted) as e:
        # Explicitly handle Google quota / rate limit errors and return 429
        logger.exception("Google embedding quota or rate-limit error during PDF upload")
        return JSONResponse(
            status_code=429,
            content={
                "error": "Embedding quota exceeded for Google Generative API. Please check your Google Cloud billing/quota or enable a local fallback by installing 'sentence-transformers'.",
                "details": str(e),
            },
        )
    except RuntimeError as e:
        # Our load_vectorstore raises informative RuntimeError when both remote and local fallback fail
        logger.exception("Embedding failed and fallback unavailable during PDF upload")
        return JSONResponse(status_code=429, content={"error": str(e)})
    except PineconeApiException as e:
        # Detect common dimension mismatch and return helpful guidance
        msg = str(e)
        if "Vector dimension" in msg or "dimension" in msg:
            logger.exception("Pinecone dimension mismatch during upsert")
            return JSONResponse(
                status_code=400,
                content={
                    "error": "Embedding dimension mismatch with Pinecone index. Recreate index with the correct dimension or use a model that matches the index (e.g. 384 -> 'all-MiniLM-L6-v2', 768 -> 'all-mpnet-base-v2').",
                    "details": msg,
                },
            )
        # otherwise treat it as generic server error
        logger.exception("Pinecone API error during PDF upload")
        return JSONResponse(status_code=500, content={"error": msg})
    except Exception as e:
        logger.exception("Error during PDF upload")
        return JSONResponse(status_code=500, content={"error": str(e)})