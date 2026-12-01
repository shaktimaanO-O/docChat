from typing import Annotated, List, Literal, TypedDict

from groq import BadRequestError
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.runnables import RunnableConfig 

from config import GROQ_MODEL, TAVILY_API_KEY
from vectorstore import get_retriever

#Tools
tavily = TavilySearch(max_results=3, topic="general") if TAVILY_API_KEY else None

@tool
def web_search_tool(query: str) -> str:
    """Up-to-date web info via Tavily"""
    if tavily is None:
        return "WEB_ERROR::Web search is unavailable."
    try:
        result = tavily.invoke({"query": query})
        if isinstance(result, dict) and 'results' in result:
            formatted_results = []
            for item in result['results']:
                title = item.get('title', 'No title')
                content = item.get('content', 'No content')
                url = item.get('url', '')
                formatted_results.append(f"Title: {title}\nContent: {content}\nURL: {url}")
            return "\n\n".join(formatted_results) if formatted_results else "No results found"
        else:
            return str(result)
    except Exception as e:
        return f"WEB_ERROR::{e}"

@tool
def rag_search_tool(query: str, namespace: str | None = None) -> str:
    """Top-K chunks from KB (empty string if none)"""
    try:
        retriever_instance = get_retriever(namespace=namespace)
        docs = retriever_instance.invoke(query, k=5) # Increased from 3 to 5
        return "\n\n".join(d.page_content for d in docs) if docs else ""
    except Exception as e:
        return f"RAG_ERROR::{e}"

#Pydantic schemas
class RouteDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    route: Literal["rag", "web", "answer", "end"]
    reply: str | None = Field(description="The greeting for route 'end', otherwise null.")

class RagJudge(BaseModel):
    model_config = ConfigDict(extra="forbid")
    sufficient: bool = Field(..., description="True if retrieved information is sufficient to answer the user's question, False otherwise.")

decision_llm = ChatGroq(model=GROQ_MODEL, temperature=0)


def decision_chain(schema: type[BaseModel]):
    if GROQ_MODEL not in {"openai/gpt-oss-20b", "openai/gpt-oss-120b"}:
        return decision_llm.with_structured_output(schema)
    response_format = {
        "type": "json_schema",
        "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema(), "strict": True},
    }
    return decision_llm.bind(response_format=response_format) | PydanticOutputParser(pydantic_object=schema)


router_llm = decision_chain(RouteDecision)
judge_llm = decision_chain(RagJudge)
answer_llm = ChatGroq(model=GROQ_MODEL, temperature=0.7)

# Shared state type
class AgentState(TypedDict, total=False):
    messages: Annotated[List[BaseMessage], add_messages]
    route: Literal["rag", "web", "answer", "end"]
    rag: str
    rag_sufficient: bool
    web: str
    web_search_enabled: bool # NEW: Add web search enabled flag to state

#Node 1: router (decision)
def router_node(state: AgentState,config : RunnableConfig) -> AgentState:
    print("\n--- Entering router_node ---")
    
    #Get web_search_enabled directly from the config
    web_search_enabled = config.get("configurable", {}).get("web_search_enabled", True) # <-- CHANGED LINE
    print(f"Router received web search info : {web_search_enabled}")
 
    system_prompt = (
        "You are an intelligent routing agent designed to direct user queries to the most appropriate tool."
        "Your primary goal is to provide accurate and relevant information by selecting the best source."
        "Prioritize using the **internal knowledge base (RAG)** for factual information that is likely "
        "to be contained within pre-uploaded documents or for common, well-established facts."
    )
    
    if web_search_enabled:
        system_prompt += (
            "You **CAN** use web search for queries that require very current, real-time, or broad general knowledge "
            "that is unlikely to be in a specific, static knowledge base (e.g., today's news, live data, very recent events)."
            "\n\nChoose one of the following routes:"
            "\n- 'rag': For queries about specific entities, historical facts, product details, procedures, or any information that would typically be found in a curated document collection (e.g., 'What is X?', 'How does Y work?', 'Explain Z policy')."
            "\n- 'web': For queries about current events, live data, very recent news, or broad general knowledge that requires up-to-date internet access (e.g., 'Who won the election yesterday?', 'What is the weather in London?', 'Latest news on technology')."
        )
    else:
        system_prompt += (
            "**Web search is currently DISABLED.** You **MUST NOT** choose the 'web' route."
            "If a query would normally require web search, you should attempt to answer it using RAG (if applicable) or directly from your general knowledge."
            "\n\nChoose one of the following routes:"
            "\n- 'rag': For queries about specific entities, historical facts, product details, procedures, or any information that would typically be found in a curated document collection, AND for queries that would normally go to web search but web search is disabled."
            "\n- 'answer': For very simple, direct questions you can answer without any external lookup (e.g., 'What is your name?')."
        )

    system_prompt += (
        "\n- 'answer': For very simple, direct questions you can answer without any external lookup (e.g., 'What is your name?')."
        "\n- 'end': For pure greetings or small-talk where no factual answer is expected (e.g., 'Hi', 'How are you?'). If choosing 'end', you MUST provide a 'reply'."
        "\n\nExample routing decisions:"
        "\n- User: 'What are the treatment of diabetes?' -> Route: 'rag' (Factual knowledge, likely in KB)."
        "\n- User: 'What is the capital of France?' -> Route: 'rag' (Common knowledge, can be in KB or answered directly if LLM knows)."
        "\n- User: 'Who won the NBA finals last night?' -> Route: 'web' (Current event, requires live data)."
        "\n- User: 'How do I submit an expense report?' -> Route: 'rag' (Internal procedure)."
        "\n- User: 'Tell me about quantum computing.' -> Route: 'rag' (Foundational knowledge can be in KB. If KB is sparse, judge will route to web if enabled)."
        "\n- User: 'Hello there!' -> Route: 'end', reply='Hello! How can I assist you today?'"
    )

    messages = [("system", system_prompt), *state["messages"][-7:]]
    try:
        result: RouteDecision = router_llm.invoke(messages)
    except (BadRequestError, OutputParserException, ValidationError):
        print("Router structured response failed. Attempting document retrieval.")
        result = RouteDecision(route="rag", reply=None)
    
    initial_router_decision = result.route
    router_override_reason = None

    #Override router decision if web search is disabled and LLM chose 'web'
    if not web_search_enabled and result.route == "web":
        # If web search is disabled, force it to try RAG instead
        result.route = "rag" 
        router_override_reason = "Web search disabled by user; redirected to RAG."
        print(f"Router decision overridden: changed from 'web' to 'rag' because web search is disabled.")
    
    print(f"Router final decision: {result.route}")
    
    out = {
        "route": result.route,
        "rag": "",
        "rag_sufficient": False,
        "web": "",
        "web_search_enabled": web_search_enabled,
    }
    if router_override_reason: #for tracing(override reason)
        out["initial_router_decision"] = initial_router_decision
        out["router_override_reason"] = router_override_reason

    if result.route == "end":
        out["messages"] = [AIMessage(content=result.reply or "Hello!")]
    
    print("--- Exiting router_node ---")
    return out

#Node 2: RAG lookup
def rag_node(state: AgentState,config:RunnableConfig) -> AgentState:
    print("\n--- Entering rag_node ---")
    query = next((m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), "")
    # MODIFIED: Get web_search_enabled directly from the config
    web_search_enabled = config.get("configurable", {}).get("web_search_enabled", True)
    print(f"Router received web search info : {web_search_enabled}")
    namespace = config.get("configurable", {}).get("document_namespace")
    chunks = rag_search_tool.invoke({"query": query, "namespace": namespace})
    
    if not chunks or chunks.startswith("RAG_ERROR::"):
        print("No document context was available.")
        return {"rag": "", "rag_sufficient": False, "route": "web" if web_search_enabled else "answer"}

    print("Retrieved document chunks.")

    judge_messages = [
        ("system", (
            "You are a judge evaluating if the **retrieved information** is **sufficient and relevant** "
            "to fully and accurately answer the user's question. "
            "Consider if the retrieved text directly addresses the question's core and provides enough detail."
            "If the information is incomplete, vague, outdated, or doesn't directly answer the question, it's NOT sufficient."
            "If it provides a clear, direct, and comprehensive answer, it IS sufficient."
            "If no relevant information was retrieved at all (e.g., 'No results found'), it is definitely NOT sufficient."
            "\n\nRespond ONLY with a JSON object: {\"sufficient\": true/false}"
            "\n\nExample 1: Question: 'What is the capital of France?' Retrieved: 'Paris is the capital of France.' -> {\"sufficient\": true}"
            "\nExample 2: Question: 'What are the symptoms of diabetes?' Retrieved: 'Diabetes is a chronic condition.' -> {\"sufficient\": false} (Doesn't answer symptoms)"
            "\nExample 3: Question: 'How to fix error X in software Y?' Retrieved: 'No relevant information found.' -> {\"sufficient\": false}"
        )),
        ("user", f"Question: {query}\n\nRetrieved info: {chunks}\n\nIs this sufficient to answer the question?")
    ]
    try:
        sufficient = judge_llm.invoke(judge_messages).sufficient
    except (BadRequestError, OutputParserException, ValidationError):
        print("Judge structured response failed. Continuing with retrieved passages.")
        return {"rag": chunks, "rag_sufficient": False, "route": "answer"}

    print(f"RAG Judge verdict: {sufficient}")
    return {
        "rag": chunks,
        "rag_sufficient": sufficient,
        "route": "web" if not sufficient and web_search_enabled else "answer",
    }

# Node 3: web search
def web_node(state: AgentState,config:RunnableConfig) -> AgentState:
    print("\n--- Entering web_node ---")
    query = next((m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), "")
    
    # Check if web search is actually enabled before performing it
    web_search_enabled = config.get("configurable", {}).get("web_search_enabled", True)
    print(f"Router received web search info : {web_search_enabled}")
    if not web_search_enabled:
        print("Web search node entered but web search is disabled. Skipping actual search.")
        return {**state, "web": "Web search was disabled by the user.", "route": "answer"}

    snippets = web_search_tool.invoke(query)
    
    if snippets.startswith("WEB_ERROR::"):
        print("Web search failed.")
        return {**state, "web": "", "route": "answer"}

    print("Retrieved web search results.")
    print("--- Exiting web_node ---")
    return {**state, "web": snippets, "route": "answer"}

# Node 4: final answer
def answer_node(state: AgentState) -> AgentState:
    print("\n--- Entering answer_node ---")
    user_q = next((m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), "")
    
    ctx_parts = []
    if state.get("rag"):
        ctx_parts.append("Knowledge Base Information:\n" + state["rag"])
    if state.get("web"):
        # If web search was disabled, the 'web' field might contain a message like "Web search was disabled..."
        # We should only include actual search results here.
        if state["web"] and not state["web"].startswith("Web search was disabled"):
            ctx_parts.append("Web Search Results:\n" + state["web"])
    
    context = "\n\n".join(ctx_parts)
    if not context.strip():
        context = "No external context was available for this question."

    prompt = f"""Answer the user's question using the conversation and the context below.
For questions about an uploaded document, cite a short supporting passage when available.
If the uploaded document does not provide the requested information, say so.
For other questions, you may use general knowledge and identify it as such.

Question: {user_q}

Context:
{context}

Provide a helpful, accurate, and concise response based on the available information."""

    history = state["messages"][:-1][-6:]
    ans = answer_llm.invoke([*history, HumanMessage(content=prompt)]).content
    print("--- Exiting answer_node ---")
    return {"messages": [AIMessage(content=ans)]}

#Routing helpers
def from_router(st: AgentState) -> Literal["rag", "web", "answer", "end"]:
    return st["route"]

def after_rag(st: AgentState) -> Literal["answer", "web"]:
    return st["route"]

def after_web(_) -> Literal["answer"]:
    return "answer"

# graph
def build_agent():
    """Builds and compiles the LangGraph agent."""
    g = StateGraph(AgentState)
    g.add_node("router", router_node)
    g.add_node("rag_lookup", rag_node)
    g.add_node("web_search", web_node)
    g.add_node("answer", answer_node)

    g.set_entry_point("router")
    
    g.add_conditional_edges(
        "router",
        from_router,
        {
            "rag": "rag_lookup",
            "web": "web_search",
            "answer": "answer",
            "end": END
        }
    )
    
    g.add_conditional_edges(
        "rag_lookup",
        after_rag,
        {
            "answer": "answer",
            "web": "web_search"
        }
    )
    
    g.add_edge("web_search", "answer")
    g.add_edge("answer", END)

    agent = g.compile(checkpointer=MemorySaver())
    return agent

rag_agent = build_agent()
