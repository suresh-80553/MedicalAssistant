import os
import time
from pathlib import Path
from dotenv import load_dotenv
from tqdm.auto import tqdm
from pinecone import Pinecone, ServerlessSpec
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter 
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_google_genai._common import GoogleGenerativeAIError
from google.api_core.exceptions import ResourceExhausted


load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_ENV = os.getenv("PINECONE_ENV", "us-east-1")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "medicalindex")

# Do not create a Pinecone client or index at import time — create lazily so
# the module can be imported without PINECONE env vars set (e.g., in tests or
# when only parts of the app are used).
os.environ.setdefault("GOOGLE_API_KEY", GOOGLE_API_KEY or "")

UPLOAD_DIR="./uploaded_docs"
os.makedirs(UPLOAD_DIR,exist_ok=True)


# Pinecone client and index are created lazily inside _init_pinecone_client
index = None


def _init_pinecone_client():
    """Initialize a Pinecone client and return (pc, index).

    This helper does not run at import time and will raise a clear RuntimeError
    if PINECONE_API_KEY is not provided.
    """
    api_key = PINECONE_API_KEY or os.getenv("PINECONE_API_KEY")
    index_name = PINECONE_INDEX_NAME or os.getenv("PINECONE_INDEX_NAME")
    if not api_key:
        raise RuntimeError(
            "PINECONE_API_KEY is not set. Set the PINECONE_API_KEY env var or provide it to the Pinecone client."
        )

    pc_local = Pinecone(api_key=api_key)
    spec = ServerlessSpec(cloud="aws", region=PINECONE_ENV)
    existing_indexes = [i["name"] for i in pc_local.list_indexes()]
    if index_name not in existing_indexes:
        # create a default index with 768 dims (you can change this value)
        pc_local.create_index(name=index_name, dimension=768, metric="dotproduct", spec=spec)
        while not pc_local.describe_index(index_name).status["ready"]:
            time.sleep(1)

    return pc_local, pc_local.Index(index_name)


def get_index_dimension():
    """Return the Pinecone index's configured dimension (if available).

    Attempts to initialize a Pinecone client if needed. Returns an int (e.g. 384, 768)
    or the default 768 if detection fails.
    """
    # Allow explicitly setting index dimension via environment (useful in dev)
    env_dim = os.getenv("PINECONE_INDEX_DIMENSION")
    if env_dim:
        try:
            return int(env_dim)
        except Exception:
            pass

    try:
        pc_local, idx = _init_pinecone_client()
        desc = pc_local.describe_index(PINECONE_INDEX_NAME)
        # try a few shapes of the response
        if hasattr(desc, "dimension") and isinstance(desc.dimension, int):
            return int(desc.dimension)
        if isinstance(desc, dict) and "dimension" in desc:
            return int(desc["dimension"])
        for key in ("index_config", "config", "indexConfig"):
            val = getattr(desc, key, None) if not isinstance(desc, dict) else desc.get(key)
            if isinstance(val, dict) and "dimension" in val:
                return int(val["dimension"])
    except Exception:
        pass
    return 768

# load,split,embed and upsert pdf docs content

def load_vectorstore(uploaded_files):
    # initialize / obtain Pinecone client and index lazily
    pc_local, idx = _init_pinecone_client()
    embed_model = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    file_paths = []

    for file in uploaded_files:
        save_path = Path(UPLOAD_DIR) / file.filename
        with open(save_path, "wb") as f:
            f.write(file.file.read())
        file_paths.append(str(save_path))

    for file_path in file_paths:
        loader = PyPDFLoader(file_path)
        documents = loader.load()

        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks = splitter.split_documents(documents)

        texts = [chunk.page_content for chunk in chunks]
        metadatas = [chunk.metadata for chunk in chunks]
        ids = [f"{Path(file_path).stem}-{i}" for i in range(len(chunks))]

        print(f"🔍 Embedding {len(texts)} chunks...")
        try:
            embeddings = embed_model.embed_documents(texts)
        except (GoogleGenerativeAIError, ResourceExhausted) as e:
            # Google quotas / 429s — try to fall back to a local embedder
            print("⚠️ Google embedding failed with quota error or ResourceExhausted:", str(e))
            try:
                # Try local embedding fallback — requires sentence-transformers
                # Choose a local model that matches our index dimension whenever possible.
                from sentence_transformers import SentenceTransformer

                idx_dim = get_index_dimension()
                if idx_dim == 384:
                    model_name = "all-MiniLM-L6-v2"  # 384 dims
                elif idx_dim == 768:
                    model_name = "all-mpnet-base-v2"  # 768 dims
                else:
                    # Choose an all-MiniLM default if we don't recognize index dims
                    model_name = "all-MiniLM-L6-v2"

                print(f"➡️ Falling back to local SentenceTransformer '{model_name}' for embeddings (index_dim={idx_dim})")
                model = SentenceTransformer(model_name)
                vectors = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
                # Convert to list of floats for Pinecone
                embeddings = [v.tolist() for v in vectors]

                # Validate dimensions match index expectation
                if len(embeddings) > 0 and idx_dim is not None:
                    emb_dim = len(embeddings[0])
                    if emb_dim != idx_dim:
                        raise RuntimeError(
                            f"Local fallback produced vectors of dimension {emb_dim} which does not match Pinecone index dimension {idx_dim}. "
                            "You can recreate the index with matching dimension, choose a different local model, or use a remote embedder whose vector size matches the index."
                        )
            except Exception as fallback_err:
                # Re-raise a more informative error so the API layer can return a 429 to callers
                raise RuntimeError(
                    "Embedding failed due to Google quota limits and local fallback unavailable/failed. "
                    "Install 'sentence-transformers' to enable a local fallback or increase your Google quota/billing plan. "
                    f"Original error: {e}; fallback error: {fallback_err}"
                ) from e

        print("📤 Uploading to Pinecone...")
        with tqdm(total=len(embeddings), desc="Upserting to Pinecone") as progress:
            idx.upsert(vectors=zip(ids, embeddings, metadatas))
            progress.update(len(embeddings))

        print(f"✅ Upload complete for {file_path}")

        