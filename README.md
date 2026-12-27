# Agentic RAG with DeepSeek-R1

Experimental CrewAI/Streamlit document question-answering tutorial, not a deployed or production-validated service. The legacy notebook and CrewAI CLI are retained for reference; their environment-specific paths and dependency compatibility are not verified.

## Architecture

The Streamlit entry point uses a retriever agent and response synthesizer with the configured local Ollama DeepSeek-R1 7B model. GroundX indexes and searches uploaded PDF data; optional Serper handles external web searches. Responses are model-generated and may not be correct or grounded. No measured latency, guaranteed citations, or benchmark results are available.

## Privacy and consent

- Uploading to the Streamlit app transfers the document to its host. Run locally with synthetic or otherwise non-sensitive content only.
- Indexing requires an explicit confirmation and button press: **GroundX receives the document and may retain it**. Temporary local files are removed but remote records are not. Removing consent or switching files clears the local active index and chat, not provider-side data.
- Serper can receive generated search queries only after the separate web-search opt-in. A changed document must be indexed again before chat is available.
- No hosted deployment is supported or tested. Provider retention/cleanup, usage budgets, secure secret storage, tenant isolation, prompt-injection safeguards and answer-quality evaluation are prerequisites before any multi-user deployment.

## Local entry point (experimental)

Existing `requirements.txt` contains historical pins. Its dependency resolution and compatibility with current CrewAI, CrewAI Tools, GroundX SDK and Ollama have **not** been established. Set up a clean Python 3.11 environment and resolve these integrations before trying the optional external-provider flow. The app also needs a separately installed GroundX SDK (not in the legacy requirements), valid environment variables for the selected providers, and an already-running Ollama model. Never commit keys.

When dependencies are compatible, use:

```sh
streamlit run app_deep_seek.py --server.address 127.0.0.1 --server.maxUploadSize 10
```

Select a non-sensitive PDF (maximum 10 MiB), read the GroundX notice and explicitly click Index document. Wait for provider processing before querying. Only enable Serper if you intend to transmit search queries. No automatic indexing happens when selecting a PDF; index submission does not establish indexing completion. Do not run the historic CLI or notebook without reviewing external calls and hard-coded machine paths.

## Offline regression tests

```sh
python -m unittest discover -s tests -v
python -m compileall -q app_deep_seek.py src/agentic_rag/session_safety.py
```

Tests cover PDF header/size checks (not malware detection), content-based identity, local state invalidation, consent gating, fixed temporary filename and bounded questions. Indexing is mocked, and no model or external provider is invoked by CI. Streamlit browser interaction, API compatibility, PDF parsing/indexing, model inference, remote retention and billing have not been verified.

## Structure

- `app_deep_seek.py`: Streamlit prototype
- `src/agentic_rag/session_safety.py`: dependency-free state and input checks
- `src/agentic_rag/tools/custom_tool.py`: historic GroundX connector
- `src/agentic_rag/crew.py`, `main.py`, notebook: historic experiments
- `tests/`: offline checks

## References and acknowledgments

[DeepSeek-R1](https://arxiv.org/abs/2501.12948), [CrewAI](https://www.crewai.com/), [GroundX](https://www.groundx.ai/), [Serper](https://serper.dev/), [Ollama](https://ollama.ai/). Existing repository contains tutorial-style implementation and references to upstream ai-engineering-hub paths; provenance and rights to included sample materials should be reviewed before portfolio claims or redistribution. Original license preserved in [LICENSE](LICENSE).
