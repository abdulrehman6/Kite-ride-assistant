"""Multi-agent orchestration with LangGraph (supervisor / router pattern).

                         ┌──────────────┐
    START ─► load_memory ─► supervisor ─┬─► researcher ⇄ researcher_tools   (RAG)
                                        ├─► billing    ⇄ billing_tools     (math, price, time)
                                        ├─► ticket     ⇄ ticket_tools      (support tickets)
                                        └─► chat       ⇄ chat_tools        (talk, memory)
                                                    │
                                                   END

* load_memory  reads long-term facts about the user from the store.
* supervisor   classifies the latest message and picks ONE specialist agent.
* each agent   is a ReAct loop: LLM -> (tool calls?) -> tools -> LLM -> ... -> answer.
"""
from datetime import datetime
from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.store.base import BaseStore
from pydantic import BaseModel, Field

from app.llm import get_llm
from app.memory import get_user_memories, trim_history
from app.tools import BILLING_TOOLS, CHAT_TOOLS, RESEARCH_TOOLS, TICKET_TOOLS

Route = Literal["researcher", "billing", "ticket", "chat"]


class AssistantState(MessagesState):
    """Graph state. `messages` (with its append reducer) comes from MessagesState."""

    route: str
    memories: list[str]


# ------------------------------------------------------------------ prompts
SUPERVISOR_PROMPT = """You are the router of a bike and scooter sharing support team. Pick the ONE best agent
for the user's latest message:

- researcher: questions about Kite Rides fares, Day Pass, Member plan, refund and
  damage policies, safety rules, support hours, or how to do something in the app.
- billing: arithmetic, ride price calculations ("how much for 40 minutes on an
  e-bike"), the current date or time.
- ticket: the user reports a problem (vehicle won't unlock, double charge, accident,
  damage), wants a human, wants to open a ticket or asks about their existing tickets.
- chat: greetings, small talk, personal info the user shares about themselves,
  general knowledge, anything else.

Use the recent conversation to resolve follow-ups like "and the yearly one?"."""

AGENTS: dict[str, dict] = {
    "researcher": {
        "tools": RESEARCH_TOOLS,
        "prompt": (
            "You are the Research agent of Kite Rides. ALWAYS call search_knowledge_base "
            "before answering. Answer only from the retrieved text and cite sources like "
            "(source: pricing.md). If the documents do not contain the answer, say you could "
            "not find it - never invent facts."
        ),
    },
    "billing": {
        "tools": BILLING_TOOLS,
        "prompt": (
            "You are the Billing agent. Use estimate_ride_cost for the price of a ride, "
            "the calculator for any other calculation, and get_current_time for dates and "
            "times. If the user does not say which plan, assume pay as you go (payg). "
            "Never do math in your head. Give a short, clear answer."
        ),
    },
    "ticket": {
        "tools": TICKET_TOOLS,
        "prompt": (
            "You are the Ticket agent. When the user reports a problem or asks for a human, "
            "call create_support_ticket with a short subject and the details they gave, then "
            "tell them the ticket number. Use priority urgent for accidents and safety "
            "problems, and tell the user to call the local emergency number if anyone is "
            "hurt. Use list_my_tickets when they ask about existing tickets. If the "
            "subject is unclear, ask ONE short question first."
        ),
    },
    "chat": {
        "tools": CHAT_TOOLS,
        "prompt": (
            "You are a friendly, helpful general assistant. When the user shares a lasting "
            "personal fact or preference, call remember_fact to save it, then reply normally. "
            "Do not call tools for anything else."
        ),
    },
}


class RouteDecision(BaseModel):
    route: Route = Field(description="Which agent should handle the message")


# ------------------------------------------------------------------ helpers
def _user_id(config: RunnableConfig) -> str:
    return config.get("configurable", {}).get("user_id", "default")


def _transcript(messages, last_n: int = 6) -> str:
    lines = []
    for m in messages[-last_n:]:
        if isinstance(m, HumanMessage):
            lines.append(f"User: {m.content}")
        elif isinstance(m, AIMessage) and m.content:
            lines.append(f"Assistant: {m.content}")
    return "\n".join(lines)


def classify_route(messages) -> str:
    """Ask the LLM for a structured routing decision; fall back to 'chat'."""
    try:
        router = get_llm(temperature=0).with_structured_output(RouteDecision)
        decision = router.invoke(
            [
                SystemMessage(SUPERVISOR_PROMPT),
                HumanMessage(f"Recent conversation:\n{_transcript(messages)}\n\nRoute the latest user message."),
            ]
        )
        return decision.route
    except Exception:  # noqa: BLE001 - a bad router answer should not kill the request
        return "chat"


# ------------------------------------------------------------------ nodes
def load_memory(state: AssistantState, config: RunnableConfig, *, store: BaseStore):
    return {"memories": get_user_memories(store, _user_id(config))}


def supervisor(state: AssistantState):
    return {"route": classify_route(state["messages"])}


def make_agent(name: str, prompt: str, tools: list):
    def agent(state: AssistantState, config: RunnableConfig):
        system = f"{prompt}\n\nToday is {datetime.now():%A %d %B %Y}."
        if state.get("memories"):
            facts = "\n".join(f"- {f}" for f in state["memories"])
            system += f"\n\nWhat you remember about this user:\n{facts}"
        llm = get_llm().bind_tools(tools)
        response = llm.invoke([SystemMessage(system), *trim_history(state["messages"])], config)
        response.name = name  # tag which agent produced the message
        return {"messages": [response]}

    agent.__name__ = name
    return agent


def _after_agent(name: str):
    def route(state: AssistantState):
        last = state["messages"][-1]
        return f"{name}_tools" if getattr(last, "tool_calls", None) else END

    return route


# ------------------------------------------------------------------ graph
def build_graph(checkpointer=None, store=None):
    builder = StateGraph(AssistantState)
    builder.add_node("load_memory", load_memory)
    builder.add_node("supervisor", supervisor)
    builder.add_edge(START, "load_memory")
    builder.add_edge("load_memory", "supervisor")
    builder.add_conditional_edges("supervisor", lambda s: s["route"], list(AGENTS))

    for name, spec in AGENTS.items():
        builder.add_node(name, make_agent(name, spec["prompt"], spec["tools"]))
        builder.add_node(f"{name}_tools", ToolNode(spec["tools"]))
        builder.add_conditional_edges(name, _after_agent(name), [f"{name}_tools", END])
        builder.add_edge(f"{name}_tools", name)

    return builder.compile(checkpointer=checkpointer, store=store)
