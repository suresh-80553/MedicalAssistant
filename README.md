MedicalAssistant — quick notes

Troubleshooting: Google Generative Embeddings quota errors

- If you see errors like "Quota exceeded for metric: generativelanguage.googleapis.com/embed_content_free_tier_requests":
	- This means the Google Gemini / Generative API embedding quota in your project is exhausted or not enabled (free tier may be zero).
	- Solution A — enable billing / increase quota in Google Cloud: https://console.cloud.google.com/ (see https://ai.google.dev/gemini-api/docs/rate-limits)
	- Solution B — use a local fallback embedder by installing sentence-transformers (recommended for development):

		pip install -r server/requirements.txt

		Or explicitly:

		pip install sentence-transformers

- The server now attempts to fall back to a local SentenceTransformers model (all-MiniLM-L6-v2) if the Google embeddings call fails due to quota.
- If the local fallback cannot be used (model not installed or fails to load) the API route will return HTTP 429 with an explanatory message.

 
 Pinecone index vector-dimension mismatch
 
 - If you get an error like "Vector dimension 384 does not match the dimension of the index 768":
	 - This means your embedding vectors' size doesn't match the Pinecone index's configured dimension.
	 - Matching options:
		 - Recreate the Pinecone index with the correct dimension for your chosen embedder (e.g., 384 for MiniLM, 768 for MPNet).
		 - Choose a local fallback model that produces vectors matching the index dimension. The code now selects models by index dimension when falling back:
			 - 384 → `all-MiniLM-L6-v2`
			 - 768 → `all-mpnet-base-v2`
		 - Alternatively, switch remote embedding providers so their embedding dimensionality matches the Pinecone index.

	Query endpoint (ask/) fallback behavior

	- The `POST /ask/` endpoint uses Google Generative embeddings by default for queries.
	- If the Google embedding call fails (quota or 429), the server will attempt a local fallback using `sentence-transformers` with a model chosen to match your Pinecone index dimension. If the fallback isn't available or also fails, the API will return a 429 with an explanatory message.

	To enable the local query embedding fallback, install the server requirements:

	```powershell
	pip install -r server/requirements.txt
	```

	This will install `sentence-transformers` and allow both the upload and query routes to use local embeddings when Google quota is exhausted.

	Important: lazy Pinecone initialization

	- Pinecone client and index creation no longer run at import time. The library now initializes Pinecone on-demand when upload or other operations need the index. This prevents server startup/import crashes when `PINECONE_API_KEY` is not set, and provides clearer runtime errors when API keys are missing.

	Tip: If you do not want the app to attempt to connect to Pinecone in development (or you don't have `PINECONE_API_KEY` set) but still want correct fallback behavior for embedding dimensions, set `PINECONE_INDEX_DIMENSION` to the index's vector size (e.g. 384 or 768). This avoids requiring Pinecone access during development.

	Safer default for Groq LLM (development-friendly)

	- If `GROQ_MODEL_NAME` is not set in your environment the server will not attempt to call a default Groq model. Instead it uses a harmless local DummyLLM that returns a helpful message telling you to configure `GROQ_MODEL_NAME` and `GROQ_API_KEY`.
	- This prevents broken behaviour when a hard-coded default model has been decommissioned and keeps the `/ask/` endpoint responsive for debugging.

	Recommended Groq models and detecting decommissioned models

	- If you use Groq, pick a currently supported model per Groq's deprecation docs: https://console.groq.com/docs/deprecations
	- To avoid runtime surprises in CI or dev, set `GROQ_MODEL_NAME` explicitly in your `.env` and add `GROQ_API_KEY`.
	- Tests have been added to help detect decommissioned-model behavior early (`server/tests/test_llm_fallback.py`). Run them with pytest from the `server/` folder.

	Run tests (server folder):

	```powershell
	cd server
	pytest -q
	```

	Admin endpoints

	- Added admin helper endpoints to inspect and recreate the Pinecone index. These are useful when you want to change the index dimension or reset it.

	- Endpoints:
		- GET /admin/pinecone_info/ → returns index name and detected dimension (if the API key is present and index exists).
		- POST /admin/pinecone_recreate/ → JSON body: {"dimension": 768, "drop_if_exists": true}. This will delete and recreate the index with the requested dimension.

	- Safety: the POST requires either drop_if_exists=true or the header `admin-secret` to equal the `ADMIN_SECRET` env var to reduce accidental destructive operations.

Feel free to ask me to pin a compatible LangChain version instead or to migrate the codebase fully to langchain-core / the modern runnables API.

