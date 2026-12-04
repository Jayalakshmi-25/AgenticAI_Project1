import os
import re
from typing import Any, TypedDict

import httpx
from dotenv import load_dotenv

try:
    from langgraph.graph import END, START, StateGraph
except (ImportError, OSError):
    END = START = StateGraph = None

from .agents import run_specialist
from .agents.common import AgentResult

load_dotenv()

AGENT_LABELS = {
    "intent_agent": "Intent router",
    "order_agent": "Order specialist",
    "product_agent": "Product specialist",
    "returns_agent": "Returns specialist",
    "loyalty_agent": "Loyalty specialist",
    "policy_agent": "Store policy specialist",
    "response_agent": "Response writer",
}

INTENT_TO_NODE = {
    "order": "order_agent",
    "product": "product_agent",
    "returns": "returns_agent",
    "loyalty": "loyalty_agent",
    "policy": "policy_agent",
}


class SupportState(TypedDict):
    customer_id: int
    session_id: str | None
    question: str
    intent: str
    agent_name: str
    context: str
    system_prompt: str
    sources: list[dict[str, Any]]
    answer: str
    llm_mode: str


def _intent_agent(state: SupportState) -> dict[str, str]:
    question = state["question"].lower()
    if any(word in question for word in ("return", "refund", "exchange", "damaged")):
        intent = "returns"
    elif any(
        word in question
        for word in ("order", "delivery", "tracking", "track", "shipped", "package", "shipment")
    ):
        intent = "order"
    elif any(
        word in question
        for word in (
            "product",
            "price",
            "stock",
            "available",
            "recommend",
            "headphone",
            "catalog",
            "do you have",
            "do you sell",
            "looking for",
            "can i buy",
        )
    ):
        intent = "product"
    elif any(word in question for word in ("points", "loyalty", "rewards", "membership")):
        intent = "loyalty"
    else:
        intent = "policy"
    return {"intent": intent}


def _local_answer(context: str) -> str:
    context = context.strip()
    order = re.fullmatch(
        r"Order #(\d+): status ([^,]+), placed ([^,]+), total (\$[\d.]+)\.",
        context,
    )
    if order:
        return (
            f"Your order #{order.group(1)} is {order.group(2)}. It was placed on "
            f"{order.group(3)}, and the total was {order.group(4)}."
        )
    if context.startswith("Catalog matches:"):
        matches = context.removeprefix("Catalog matches:").strip().split("; ")
        return "Here are the matching products I found:\n" + "\n".join(
            f"- {match}" for match in matches
        )
    if context.startswith("Policy:"):
        return "According to the relevant store policy:\n" + context
    if context.startswith("No matching order"):
        return (
            "I couldn't find that order on your account. Please check the order number, "
            "or ask me to look up your latest order."
        )
    if context.startswith("No direct product match"):
        return (
            "I couldn't find a direct match in the catalog. Try a product name or category "
            "and I'll check again."
        )
    if context.startswith("No matching policy") or context.startswith("No directly matching"):
        return (
            "I couldn't find a matching policy detail. Is your question about shipping, "
            "payments, returns, or refunds?"
        )
    if "does not calculate loyalty balances" in context:
        return (
            "I can't view or calculate loyalty points in this demo, so I don't want to "
            "guess at your balance."
        )
    return context or "I couldn't find verified store information for that question."


def _specialist_node(agent_name: str):
    def run(state: SupportState) -> dict[str, Any]:
        result = run_specialist(
            agent_name,
            state["question"],
            state["customer_id"],
        )
        return {
            "agent_name": result.agent_name,
            "context": result.context,
            "system_prompt": result.system_prompt,
            "sources": result.sources,
        }

    return run


def _complete_response(
    question: str,
    context: str,
    system_prompt: str,
) -> tuple[str, str]:
    token = os.getenv("OPENAI_API_KEY")
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    if not token:
        return (
            f"{_local_answer(context)}\n\n"
            "This answer is based on verified local store data.",
            "local-demo",
        )

    try:
        response = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {token}"},
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {
                        "role": "user",
                        "content": f"Customer question:\n{question}\n\nVerified store context:\n{context}",
                    },
                ],
                "temperature": 0.2,
                "max_tokens": 250,
            },
            timeout=float(os.getenv("OPENAI_TIMEOUT_SECONDS", "7")),
        )
        response.raise_for_status()
    except httpx.HTTPStatusError as error:
        if error.response.status_code not in (401, 429):
            raise
        status = (
            "HTTP 429 (rate limit or quota)"
            if error.response.status_code == 429
            else "HTTP 401 (authentication failure)"
        )
        return (
            f"{_local_answer(context)}\n\n"
            f"OpenAI returned {status}; this answer uses verified local store data.",
            "local-demo-fallback",
        )
    payload = response.json()
    answer = payload["choices"][0]["message"]["content"]
    if not isinstance(answer, str) or not answer.strip():
        raise RuntimeError("OpenAI returned an empty chat response.")
    return answer.strip(), f"openai:{model}"


def _response_agent(state: SupportState) -> dict[str, str]:
    answer, llm_mode = _complete_response(
        state["question"],
        state["context"],
        state["system_prompt"],
    )
    return {"answer": answer, "llm_mode": llm_mode}


support_graph = None
if StateGraph is not None:
    workflow = StateGraph(SupportState)
    workflow.add_node("intent_agent", _intent_agent)
    for intent in INTENT_TO_NODE:
        node_name = INTENT_TO_NODE[intent]
        workflow.add_node(node_name, _specialist_node(intent))
    workflow.add_node("response_agent", _response_agent)

    workflow.add_edge(START, "intent_agent")
    workflow.add_conditional_edges(
        "intent_agent",
        lambda state: INTENT_TO_NODE[state["intent"]],
        {node_name: node_name for node_name in INTENT_TO_NODE.values()},
    )
    for node_name in INTENT_TO_NODE.values():
        workflow.add_edge(node_name, "response_agent")
    workflow.add_edge("response_agent", END)
    support_graph = workflow.compile()


def _initial_state(
    customer_id: int,
    question: str,
    session_id: str | None = None,
) -> SupportState:
    return {
        "customer_id": customer_id,
        "session_id": session_id,
        "question": question,
        "intent": "",
        "agent_name": "",
        "context": "",
        "system_prompt": "",
        "sources": [],
        "answer": "",
        "llm_mode": "",
    }


def answer_question(
    customer_id: int,
    question: str,
    session_id: str | None = None,
) -> dict[str, Any]:
    if support_graph is None:
        state = _initial_state(customer_id, question, session_id)
        state.update(_intent_agent(state))
        specialist_name = state["intent"]
        specialist = _specialist_node(specialist_name)
        state.update(specialist(state))
        state.update(_response_agent(state))
        return {
            "answer": state["answer"],
            "intent": state["intent"],
            "llm_mode": state["llm_mode"],
            "sources": state["sources"],
            "agent": state["agent_name"],
            "session_id": state["session_id"],
        }
    result = support_graph.invoke(_initial_state(customer_id, question, session_id))
    return {
        "answer": result["answer"],
        "intent": result["intent"],
        "llm_mode": result["llm_mode"],
        "sources": result["sources"],
        "agent": result["agent_name"],
        "session_id": result["session_id"],
    }


def answer_with_agent(agent_name: str, customer_id: int, question: str) -> dict[str, Any]:
    result: AgentResult = run_specialist(agent_name, question, customer_id)
    answer, llm_mode = _complete_response(question, result.context, result.system_prompt)
    return {
        "agent": result.agent_name,
        "answer": answer,
        "context": result.context,
        "sources": result.sources,
        "llm_mode": llm_mode,
    }


def stream_question(
    customer_id: int,
    question: str,
    session_id: str | None = None,
):
    state = _initial_state(customer_id, question, session_id)
    if support_graph is None:
        state.update(_intent_agent(state))
        yield {
            "type": "progress",
            "agent": "intent_agent",
            "label": AGENT_LABELS["intent_agent"],
            "status": "completed",
            "intent": state["intent"],
        }
        specialist_name = state["intent"]
        node_name = INTENT_TO_NODE[specialist_name]
        state.update(_specialist_node(specialist_name)(state))
        yield {
            "type": "progress",
            "agent": node_name,
            "label": AGENT_LABELS[node_name],
            "status": "completed",
            "intent": state["intent"],
        }
        state.update(_response_agent(state))
        yield {
            "type": "progress",
            "agent": "response_agent",
            "label": AGENT_LABELS["response_agent"],
            "status": "completed",
            "intent": state["intent"],
        }
        yield {
            "type": "answer",
            "answer": state["answer"],
            "intent": state["intent"],
            "llm_mode": state["llm_mode"],
            "sources": state["sources"],
            "agent": state["agent_name"],
            "session_id": state["session_id"],
        }
        return
    for update in support_graph.stream(state, stream_mode="updates"):
        for node_name, values in update.items():
            state.update(values)
            yield {
                "type": "progress",
                "agent": node_name,
                "label": AGENT_LABELS[node_name],
                "status": "completed",
                "intent": state["intent"],
            }
    yield {
        "type": "answer",
        "answer": state["answer"],
        "intent": state["intent"],
        "llm_mode": state["llm_mode"],
        "sources": state["sources"],
        "agent": state["agent_name"],
        "session_id": state["session_id"],
    }
