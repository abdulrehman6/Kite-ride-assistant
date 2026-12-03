"""Tools the agents can call.

A tool = a typed Python function + a docstring. The docstring is what the LLM
reads to decide WHEN to call it, so write it for the model, not for humans.
"""
import ast
import operator
import uuid
from datetime import datetime, timezone
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from langchain_core.tools import tool
from langgraph.config import get_config, get_store

from app import rag
from app.memory import MEMORY_NAMESPACE, TICKET_NAMESPACE

# ---------------------------------------------------------------- calculator
_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_eval(node: ast.AST) -> float:
    """Evaluate arithmetic only. Never use eval() on model output."""
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _safe_eval(node.left), _safe_eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("exponent too large")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("only numbers and + - * / // % ** ( ) are allowed")


@tool
def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression exactly, e.g. "(12.5 * 4) / 3" or "2 ** 10".
    Use this for ANY math instead of computing it yourself."""
    try:
        result = _safe_eval(ast.parse(expression, mode="eval"))
    except Exception as exc:  # noqa: BLE001 - return the error to the model
        return f"Error: {exc}"
    if isinstance(result, float) and result.is_integer():
        result = int(result)
    return str(result)


# ---------------------------------------------------------------- time
@tool
def get_current_time(timezone: str = "UTC") -> str:
    """Get the current date and time in an IANA timezone such as "UTC",
    "Asia/Karachi" or "America/New_York"."""
    try:
        now = datetime.now(ZoneInfo(timezone))
    except (ZoneInfoNotFoundError, ValueError):
        return f"Unknown timezone '{timezone}'. Use an IANA name like 'Europe/London'."
    return now.strftime(f"%A %d %B %Y, %H:%M ({timezone})")


# ---------------------------------------------------------------- RAG
@tool
def search_knowledge_base(query: str) -> str:
    """Search the Kite Rides knowledge base (fares, Day Pass, Member plan, refund policy,
    damage and lost-vehicle rules, support hours, how-to FAQ). Call this before
    answering any question about Kite Rides."""
    try:
        docs = rag.search(query)
    except Exception as exc:  # noqa: BLE001
        return f"Knowledge base unavailable: {exc}"
    if not docs:
        return "No relevant documents found."
    return "\n\n".join(
        f"[{i}] (source: {d.metadata.get('source', '?')})\n{d.page_content}"
        for i, d in enumerate(docs, 1)
    )


# ---------------------------------------------------------------- fare estimate
# Same numbers as data/docs/pricing.md. Prices live in ONE place so the tool and
# the documents can be checked against each other. All money is in CENTS (whole
# numbers) so there are never rounding errors like 0.1 + 0.2 = 0.30000000000000004.
VEHICLES = {
    "bike": {"unlock": 100, "per_min": 10},
    "ebike": {"unlock": 100, "per_min": 30},
    "scooter": {"unlock": 100, "per_min": 35},
}
DAY_PASS_PRICE = 900          # covers bike + ebike only
DAY_PASS_FREE_MINUTES = 45    # per ride
MEMBER_FREE_BIKE_MINUTES = 30  # per ride, classic bike only
MEMBER_DISCOUNT_PERCENT = 20  # per-minute fare of ebike and scooter
HELMET_FEE = 100              # per ride, free for members
OUT_OF_ZONE_FEE = 500
PLANS = ("payg", "daypass", "member")


def _usd(cents: int) -> str:
    return f"${cents // 100}.{cents % 100:02d}"


@tool
def estimate_ride_cost(
    vehicle: str,
    minutes: int,
    plan: str = "payg",
    helmet: bool = False,
    parked_outside_zone: bool = False,
) -> str:
    """Work out the exact price of ONE ride. vehicle is one of: bike, ebike, scooter.
    minutes is the ride length. plan is one of: payg (pay as you go), daypass, member.
    Optionally add a helmet rental and a parking-outside-zone fee.
    The daypass price ($9.00) is included in the total; the member monthly fee is not.
    Use this for any "how much would a ride cost" question."""
    v = vehicle.strip().lower().replace("-", "").replace(" ", "")
    v = {"classicbike": "bike", "ebike": "ebike", "escooter": "scooter"}.get(v, v)
    p = plan.strip().lower().replace(" ", "").replace("-", "").replace("_", "")
    p = {"payasyougo": "payg", "daypass": "daypass", "membership": "member"}.get(p, p)
    if v not in VEHICLES:
        return f"Unknown vehicle '{vehicle}'. Choose one of: {', '.join(VEHICLES)}."
    if p not in PLANS:
        return f"Unknown plan '{plan}'. Choose one of: {', '.join(PLANS)}."
    if minutes < 1 or minutes > 720:
        return "minutes must be between 1 and 720."
    if p == "daypass" and v == "scooter":
        return "The Day Pass does not cover e-scooters. Use plan payg or member for a scooter."

    unlock, per_min = VEHICLES[v]["unlock"], VEHICLES[v]["per_min"]
    lines: list[str] = []
    if p == "payg":
        ride = unlock + per_min * minutes
        lines.append(f"{v} for {minutes} min (pay as you go): {_usd(ride)}")
    elif p == "daypass":
        extra = max(0, minutes - DAY_PASS_FREE_MINUTES)
        ride = DAY_PASS_PRICE + per_min * extra
        lines.append(f"Day Pass: {_usd(DAY_PASS_PRICE)}")
        lines.append(f"{extra} min over the free {DAY_PASS_FREE_MINUTES}: {_usd(per_min * extra)}")
    else:  # member: unlock is free
        if v == "bike":
            ride = per_min * max(0, minutes - MEMBER_FREE_BIKE_MINUTES)
        else:
            ride = (per_min * (100 - MEMBER_DISCOUNT_PERCENT) // 100) * minutes
        lines.append(f"{v} for {minutes} min (member, no unlock fee): {_usd(ride)}")
        lines.append("Membership fee of $25.00 per month is not included.")
    total = ride
    if helmet and p != "member":
        total += HELMET_FEE
        lines.append(f"Helmet rental: {_usd(HELMET_FEE)}")
    elif helmet:
        lines.append("Helmet rental: $0.00 (free for members)")
    if parked_outside_zone:
        total += OUT_OF_ZONE_FEE
        lines.append(f"Parked outside a zone: {_usd(OUT_OF_ZONE_FEE)}")
    lines.append(f"TOTAL: {_usd(total)}")
    return "\n".join(lines)


# ---------------------------------------------------------------- support tickets
def _ticket_scope() -> tuple:
    """Tickets are stored per user, in the same LangGraph store as the memories."""
    user_id = get_config()["configurable"].get("user_id", "default")
    return (TICKET_NAMESPACE, user_id)


@tool
def create_support_ticket(subject: str, details: str, priority: str = "normal") -> str:
    """Open a support ticket for a human agent. Use it when the user reports a problem
    (vehicle will not unlock or lock, double charge, accident, damage, lost vehicle,
    refund request) or asks to talk to a person. priority is "low", "normal" or
    "urgent" (urgent = accident or safety problem). Returns the ticket number."""
    if priority not in ("low", "normal", "urgent"):
        priority = "normal"
    store = get_store()
    scope = _ticket_scope()
    number = f"KT-{len(store.search(scope, limit=1000)) + 1001}"
    store.put(
        scope,
        number,
        {
            "number": number,
            "subject": subject,
            "details": details,
            "priority": priority,
            "status": "open",
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        },
    )
    return f"Ticket {number} created (priority: {priority}). A human agent will reply in the app."


@tool
def list_my_tickets() -> str:
    """List the support tickets this user has opened, with their status.
    Use it when the user asks about an existing ticket or "my tickets"."""
    items = get_store().search(_ticket_scope(), limit=50)
    if not items:
        return "This user has no tickets."
    return "\n".join(
        f"{i.value['number']} | {i.value['status']} | {i.value['priority']} | {i.value['subject']}"
        for i in sorted(items, key=lambda i: i.value["number"])
    )


# ---------------------------------------------------------------- long-term memory
@tool
def remember_fact(fact: str) -> str:
    """Save a lasting fact about the user (name, preferences, goals, projects) so it
    is remembered in future conversations. Write it as a short sentence,
    e.g. "User's name is Sara" or "User prefers answers in bullet points"."""
    # get_store/get_config work because LangGraph runs this tool inside the graph.
    store = get_store()
    user_id = get_config()["configurable"].get("user_id", "default")
    store.put((MEMORY_NAMESPACE, user_id), str(uuid.uuid4()), {"fact": fact})
    return f"Saved to memory: {fact}"


RESEARCH_TOOLS = [search_knowledge_base]
BILLING_TOOLS = [calculator, estimate_ride_cost, get_current_time, remember_fact]
TICKET_TOOLS = [create_support_ticket, list_my_tickets]
CHAT_TOOLS = [remember_fact]
