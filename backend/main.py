
import os
import time
from typing import List, Dict, Any
import tempfile
from uuid import UUID

from fastapi import FastAPI, HTTPException, status, UploadFile, File, Form
from pydantic import BaseModel, Field
from pypdf.errors import PdfReadError
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langchain_community.document_loaders import PyPDFLoader



from agent import rag_agent
from config import DOCCHAT_SESSION_ISOLATION, TAVILY_API_KEY
from vectorstore import add_document

# Initialize FastAPI app
app = FastAPI(
    title="LangGraph RAG Agent API",
    description="API for the LangGraph-powered RAG agent with Pinecone and Groq.",
    version="1.0.0",
)

# In-memory session manager for LangGraph checkpoints
memory = MemorySaver()

# --- Pydantic Models for API ---
class TraceEvent(BaseModel):
    step: int
    node_name: str
    description: str
    details: Dict[str, Any] = Field(default_factory=dict)
    event_type: str

class QueryRequest(BaseModel):
    session_id: str
    query: str
    enable_web_search: bool = True # NEW: Add web search toggle state

class AgentResponse(BaseModel):
    response: str
    trace_events: List[TraceEvent] = Field(default_factory=list)

class DocumentUploadResponse(BaseModel):
    message: str
    filename: str
    processed_chunks: int

def document_namespace(session_id: str | None) -> str | None:
    if not DOCCHAT_SESSION_ISOLATION:
        return None
    try:
        parsed = UUID(session_id or "")
    except ValueError:
        raise HTTPException(status_code=422, detail="A valid chat session is required.") from None
    if parsed.version != 4 or str(parsed) != session_id:
        raise HTTPException(status_code=422, detail="A valid chat session is required.")
    return f"docchat-{parsed}"


# --- Document Upload Endpoint ---
@app.post("/upload-document/", response_model=DocumentUploadResponse, status_code=status.HTTP_200_OK)
async def upload_document(file: UploadFile = File(...), session_id: str | None = Form(None)):
    """
    Uploads a PDF document, extracts text, and adds it to the RAG knowledge base.
    """
    namespace = document_namespace(session_id)
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF files are supported."
        )

    max_bytes = 10 * 1024 * 1024
    file_content = await file.read(max_bytes + 1 if namespace else -1)
    if namespace and len(file_content) > max_bytes:
        raise HTTPException(status_code=413, detail="PDFs must be 10 MB or smaller.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(file_content)
        temp_file_path = tmp_file.name

    try:
        documents = PyPDFLoader(temp_file_path).load()
        full_text_content = "\n\n".join(page.page_content.strip() for page in documents if page.page_content.strip())
        if not full_text_content:
            raise HTTPException(
                status_code=422,
                detail="This PDF has no selectable text. Upload a searchable PDF or run OCR first.",
            )
        add_document(full_text_content, namespace=namespace)
        
        return DocumentUploadResponse(
            message=f"PDF '{file.filename}' successfully uploaded and indexed.",
            filename=file.filename,
            processed_chunks=len(documents)
        )
    except HTTPException:
        raise
    except PdfReadError:
        raise HTTPException(
            status_code=400,
            detail="This PDF could not be opened. Check that it is readable and does not require a password.",
        ) from None
    except Exception as e:
        print(f"PDF indexing failed: {type(e).__name__}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to process this PDF."
        )
    finally:
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)



# --- Chat Endpoint ---
@app.post("/chat/", response_model=AgentResponse)
async def chat_with_agent(request: QueryRequest):
    namespace = document_namespace(request.session_id)
    if namespace and not 1 <= len(request.query.strip()) <= 2000:
        raise HTTPException(status_code=422, detail="Questions must be 1 to 2,000 characters.")
    trace_events_for_frontend: List[TraceEvent] = []
    
    try:
        # Pass enable_web_search into the config for the agent to access
        config = {
            "configurable": {
                "thread_id": request.session_id,
                "web_search_enabled": request.enable_web_search and bool(TAVILY_API_KEY),
                "document_namespace": namespace
            }
        }
        inputs = {"messages": [HumanMessage(content=request.query)]}

        final_message = ""
        
        s = None
        for i, s in enumerate(rag_agent.stream(inputs, config=config)):
            current_node_name = None
            node_output_state = None

            if '__end__' in s:
                current_node_name = '__end__'
                node_output_state = s['__end__']
            else:
                current_node_name = list(s.keys())[0] 
                node_output_state = s[current_node_name]

            event_description = f"Executing node: {current_node_name}"
            event_details = {}
            event_type = "generic_node_execution"

            if current_node_name == "router":
                route_decision = node_output_state.get('route')
                # Check for overridden route if web search was disabled
                initial_decision = node_output_state.get('initial_router_decision', route_decision)
                override_reason = node_output_state.get('router_override_reason', None)

                if override_reason:
                    event_description = f"Router initially decided: '{initial_decision}'. Overridden to: '{route_decision}' because {override_reason}."
                    event_details = {"initial_decision": initial_decision, "final_decision": route_decision, "override_reason": override_reason}
                else:
                    event_description = f"Router decided: '{route_decision}'"
                    event_details = {"decision": route_decision, "reason": "Based on initial query analysis."}
                event_type = "router_decision"
            elif current_node_name == "rag_lookup":
                rag_context = node_output_state.get("rag", "")
                rag_content_summary = rag_context[:200] + "..." if rag_context else ""
                
                rag_sufficient = node_output_state.get("rag_sufficient", False)
                
                if rag_sufficient:
                    event_description = f"RAG Lookup performed. Content found and deemed sufficient. Proceeding to answer."
                    event_details = {
                        "retrieved_content_summary": rag_content_summary,
                        "retrieved_context": rag_context,
                        "sufficiency_verdict": "Sufficient"
                    }
                else:
                    event_description = (
                        "Document evidence was insufficient. Checking the web."
                        if node_output_state.get("route") == "web"
                        else "Document evidence did not establish a complete answer."
                    )
                    event_details = {
                        "retrieved_content_summary": rag_content_summary,
                        "retrieved_context": rag_context,
                        "sufficiency_verdict": "Not Sufficient"
                    }
                
                event_type = "rag_action"
            elif current_node_name == "web_search":
                web_content_summary = node_output_state.get("web", "")[:200] + "..."
                event_description = f"Web Search performed. Results retrieved. Proceeding to answer."
                event_details = {"retrieved_content_summary": web_content_summary}
                event_type = "web_action"
            elif current_node_name == "answer":
                event_description = "Generating final answer using gathered context."
                event_type = "answer_generation"
            elif current_node_name == "__end__":
                event_description = "Agent process completed."
                event_type = "process_end"

            trace_events_for_frontend.append(
                TraceEvent(
                    step=i + 1,
                    node_name=current_node_name,
                    description=event_description,
                    details=event_details,
                    event_type=event_type
                )
            )
            print(f"Streamed Event: Step {i+1} - Node: {current_node_name} - Desc: {event_description}")

        # Get the final state from the last yielded item in the stream
        final_actual_state_dict = None
        if s:
            if '__end__' in s:
                final_actual_state_dict = s['__end__']
            else:
                if list(s.keys()):
                    final_actual_state_dict = s[list(s.keys())[0]]

        if final_actual_state_dict and "messages" in final_actual_state_dict:
            for msg in reversed(final_actual_state_dict["messages"]):
                if isinstance(msg, AIMessage):
                    final_message = msg.content
                    break
        
        if not final_message:
             print("Agent finished, but no final AIMessage found in the final state after stream completion.")
             raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="Agent did not return a valid response (final AI message not found).")

        return AgentResponse(response=final_message, trace_events=trace_events_for_frontend)

    except HTTPException:
        raise
    except Exception as e:
        print(f"Agent invocation failed: {type(e).__name__}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="The assistant could not complete the request.",
        ) from None
    

@app.get("/health")
async def health_check():
    return {"status": "ok"}
