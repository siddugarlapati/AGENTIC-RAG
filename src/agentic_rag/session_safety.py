"""Small, dependency-free upload/session safety helpers."""
import hashlib

MAX_PDF_BYTES = 10 * 1024 * 1024
MAX_QUERY_LENGTH = 2000

def pdf_identity(data: bytes) -> str:
    if not data or len(data) > MAX_PDF_BYTES:
        raise ValueError("Choose a PDF up to 10 MiB.")
    if not data.startswith(b"%PDF-"):
        raise ValueError("File does not have a PDF header.")
    return hashlib.sha256(data).hexdigest()

def synchronize_document(state, identity, consent):
    """Discard stale retrieval, conversation, and crew on changes or revocation."""
    if state.get("pdf_identity") != identity or not consent:
        state["pdf_identity"] = identity
        state["pdf_tool"] = None
        state["crew"] = None
        state["messages"] = []

def validate_query(query):
    query = query.strip()
    if not query or len(query) > MAX_QUERY_LENGTH:
        raise ValueError("Enter a question between 1 and 2000 characters.")
    return query

def build_index(data, consent, index_factory):
    """Only explicitly approved, validated bytes reach the external indexer."""
    if not consent:
        raise ValueError("External indexing requires consent.")
    pdf_identity(data)
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "document.pdf"
        path.write_bytes(data)
        return index_factory(file_path=str(path))
