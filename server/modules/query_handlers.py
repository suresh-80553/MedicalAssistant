from logger import logger

def query_chain(chain,user_input:str):
    try:
        logger.debug(f"Running chain for input: {user_input}")
        result=chain({"query":user_input})
        # Build a cleaned list of sources. Many Document metadata shapes
        # are possible (keys like 'sources', 'source', 'id', etc.). We
        # prefer non-empty values and filter out falsy entries so the API
        # returns a meaningful 'sources' array (not ['']).
        sources = []
        for doc in result.get("source_documents", []):
            meta = {}
            if isinstance(doc, dict):
                meta = doc.get("metadata", {}) or {}
            else:
                meta = getattr(doc, "metadata", {}) or {}

            # try common keys
            candidate = (
                meta.get("sources")
                or meta.get("source")
                or meta.get("id")
                or meta.get("source_id")
                or meta.get("file")
                or ""
            )

            if candidate:
                sources.append(candidate)

        response = {"response": result["result"], "sources": sources}
        logger.debug(f"Chain response:{response}")
        return response
    except Exception as e:
        logger.exception("Error on query chain")
        raise    