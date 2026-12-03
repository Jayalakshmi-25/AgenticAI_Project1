import os
from typing import Any, TypedDict

import httpx
from dotenv import load_dotenv
from langgraph.graph import END, START, StateGraph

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
    elif any(word in question for word in ("order", "delivery", "tracking", "shipped")):
        intent = "order"
    elif any(word in question for word in ("product", "price", "stock", "available", "recommend")):
        intent = "product"
    elif any(word in question for word in ("points", "loyalty", "rewards", "membership")):
        intent = "loyalty"
    else:
        intent = "policy"
    return {"intent": intent}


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
            f"{context}\n\n"
            "This response uses the local demo knowledge base. Set OPENAI_API_KEY to enable "
            "OpenAI model-generated answers.",
            "local-demo",
        )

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


workflow = StateGraph(SupportState)
workflow.add_node("intent_agent", _intent_agent)
for intent in INTENT_TO_NODE:
    agent_name = intent
    node_name = INTENT_TO_NODE[intent]
    workflow.add_node(node_name, _specialist_node(agent_name))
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
