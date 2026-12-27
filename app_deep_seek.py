import streamlit as st
from src.agentic_rag.session_safety import (pdf_identity, synchronize_document, validate_query, build_index)

from crewai import Agent, Crew, Process, Task, LLM

@st.cache_resource
def load_llm():
    llm = LLM(
        model="ollama/deepseek-r1:7b",
        base_url="http://localhost:11434"
    )
    return llm

# ===========================
#   Define Agents & Tasks
# ===========================
def create_agents_and_tasks(pdf_tool, allow_web=False):
    """Creates a Crew with the given PDF tool (if any) and a web search tool."""
    web_search_tool = None
    if allow_web:
        from crewai_tools import SerperDevTool
        web_search_tool = SerperDevTool()

    retriever_agent = Agent(
        role="Retrieve relevant information to answer the user query: {query}",
        goal=(
            "Retrieve the most relevant information from the available sources "
            "for the user query: {query}. Always try to use the PDF search tool first. "
            "Only if a web search tool is available and authorized, try web search."
        ),
        backstory=(
            "You're a meticulous analyst with a keen eye for detail. "
            "You're known for your ability to understand user queries: {query} "
            "and retrieve knowledge from the most suitable knowledge base."
        ),
        verbose=False,
        tools=[t for t in [pdf_tool, web_search_tool] if t],
        llm=load_llm()
    )

    response_synthesizer_agent = Agent(
        role="Response synthesizer agent for the user query: {query}",
        goal=(
            "Synthesize the retrieved information into a concise and coherent response "
            "based on the user query: {query}. If you are not able to retrieve the "
            'information then respond with "I\'m sorry, I couldn\'t find the information '
            'you\'re looking for."'
        ),
        backstory=(
            "You're a skilled communicator with a knack for turning "
            "complex information into clear and concise responses."
        ),
        verbose=False,
        llm=load_llm()
    )

    retrieval_task = Task(
        description=(
            "Retrieve the most relevant information from the available "
            "sources for the user query: {query}"
        ),
        expected_output=(
            "The most relevant information in the form of text as retrieved "
            "from the sources."
        ),
        agent=retriever_agent
    )

    response_task = Task(
        description="Synthesize the final response for the user query: {query}",
        expected_output=(
            "A concise and coherent response based on the retrieved information "
            "from the right source for the user query: {query}. If you are not "
            "able to retrieve the information, then respond with: "
            '"I\'m sorry, I couldn\'t find the information you\'re looking for."'
        ),
        agent=response_synthesizer_agent
    )

    crew = Crew(
        agents=[retriever_agent, response_synthesizer_agent],
        tasks=[retrieval_task, response_task],
        process=Process.sequential,  # or Process.hierarchical
        verbose=False
    )
    return crew

# Local startup does not upload a document or call a provider.
st.title("Agentic RAG with DeepSeek-R1")
st.caption("Experimental document Q&A. GroundX indexing sends the PDF to an external provider; optional Serper search sends search queries externally. Do not use private or sensitive documents.")

state = st.session_state
for key, value in {"messages": [], "pdf_tool": None, "pdf_identity": None, "crew": None, "allow_web": False}.items():
    if key not in state:
        state[key] = value

with st.sidebar:
    upload = st.file_uploader("Choose a PDF (10 MiB maximum)", type=["pdf"])
    consent = st.checkbox("I authorize GroundX to receive and retain this non-sensitive document")
    allow_web = st.checkbox("I authorize optional external Serper search queries")
    data, identity = None, None
    if upload is not None:
        try:
            data = upload.getvalue()
            identity = pdf_identity(data)
        except ValueError as exc:
            st.warning(str(exc))
            data = None
    synchronize_document(state, identity, consent)
    if state["allow_web"] != allow_web:
        state["crew"] = None
        state["messages"] = []
        state["allow_web"] = allow_web
    if st.button("Index document", disabled=not (data and consent)):
        state["crew"] = None
        state["pdf_tool"] = None
        state["messages"] = []
        try:
            from src.agentic_rag.tools.custom_tool import DocumentSearchTool
            with st.spinner("Submitting PDF for indexing..."):
                state["pdf_tool"] = build_index(data, consent, DocumentSearchTool)
            st.success("Submitted for indexing. The provider may still be processing it.")
        except Exception:
            st.error("Index submission failed. Check local configuration and provider status.")
    if st.button("Clear conversation"):
        state["messages"] = []
        state["crew"] = None

for message in state["messages"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if not consent or state["pdf_tool"] is None:
    st.info("Select and explicitly index a non-sensitive PDF to chat.")
    st.stop()

prompt = st.chat_input("Ask a question about your indexed PDF")
if prompt:
    try:
        prompt = validate_query(prompt)
    except ValueError as exc:
        st.warning(str(exc))
        st.stop()
    state["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)
    with st.chat_message("assistant"):
        try:
            if state["crew"] is None:
                state["crew"] = create_agents_and_tasks(state["pdf_tool"], allow_web)
            with st.spinner("Retrieving evidence..."):
                result = state["crew"].kickoff(inputs={"query": prompt}).raw
            st.markdown(result)
            state["messages"].append({"role": "assistant", "content": result})
        except Exception:
            state["crew"] = None
            st.error("Retrieval or generation failed. Check provider and local model availability.")
