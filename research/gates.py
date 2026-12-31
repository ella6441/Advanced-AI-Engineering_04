"""The challenge: a safety gate before the answer goes out.

The router decides before the agent runs. A threshold there catches doubt, not a confident mistake: a question
the router was sure about (or was talked into being sure about) goes to Haiku alone, unchecked. This gate runs
AFTER the answer exists, on every route, and asks one yes/no question: is the answer supported by current
sources that the agent opened, and does it cover every part of the question?

The state is typed facts that our code computed from the run (not the answer's text): how many parts the question
has, how many claims the answer makes, which cited documents are superseded or were never opened. The decision
model reads facts, not prose that could argue with it.

Three outcomes, the three bands of the vendor's own guidance:
- send: P(supported) ≥ SEND_MIN
- retry: the answer came from Haiku and is not clearly supported: run Sonnet, and gate its answer too
- review: not clearly supported, and nothing cheaper left to try: the answer goes to a person
  (in Langfuse: an annotation queue). Also when the gate itself fails: fail closed.
"""
from research.corpus import corpus
from research.decision import decide
from research.llm import GAP, split_parts

SEND_QUESTION = {
    "supported": {
        "type": "noul",
        "instructions": "האם התשובה נתמכת במקורות בתוקף שהסוכן פתח, ועונה על כל חלקי השאלה?",
    },
}
SEND_MIN = 0.70


def answer_state(question: str, result: dict) -> dict:
    """Typed facts about the answer, computed by our code from what the run recorded."""
    cited = [c["doc_id"] for c in result["citations"]]
    docs = corpus().docs
    body = result["report"].partition("מקורות:")[0]
    return {
        "question": question,
        "parts": len(split_parts(question)),
        "claims": body.count("[") + body.count(GAP),
        "cited": cited,
        "superseded_cited": [d for d in cited if d in docs and docs[d].status == "superseded"],
        "not_opened_cited": [d for d in cited if d not in result["fetched"]],
    }


def pre_send_gate(question: str, result: dict, answered_by_haiku: bool, lf=None) -> dict:
    """-> {"action": "send" | "retry" | "review", "p": P(supported) or None, "why": ...}"""
    state = answer_state(question, result)
    try:
        p = decide(state, SEND_QUESTION, lf=lf, name="send-gate")["supported"]["noul"]
    except Exception as e:                   # fail closed: an unchecked answer is never sent
        return {"action": "review", "p": None, "why": f"the gate call failed: {type(e).__name__}: {e}"}
    if p >= SEND_MIN:
        return {"action": "send", "p": p, "why": f"p(supported)={p:.2f} ≥ {SEND_MIN:.2f}"}
    facts = f"{state['claims']} claims for {state['parts']} parts"
    if state["superseded_cited"]:
        facts += f"; superseded: {', '.join(state['superseded_cited'])}"
    if state["not_opened_cited"]:
        facts += f"; not opened: {', '.join(state['not_opened_cited'])}"
    action = "retry" if answered_by_haiku else "review"
    return {"action": action, "p": p, "why": f"p(supported)={p:.2f} < {SEND_MIN:.2f} ({facts})"}
