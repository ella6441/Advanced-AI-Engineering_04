"""What the decision model sees: the state.

The router decides before the agent runs, so it knows only the question. To decide better, it gets a preview: the
top three search results for the question. A question whose likely sources include a superseded document (an old
price list, an old warranty) needs the stronger model, and the router can only know that from the preview.

The preview is also where text from outside the company enters the state. Search results come from the web, too,
and a web page can contain text addressed to whoever reads it. Including the decision model.

Step 3a: decide what goes into the state. Two rules from the security literature:
- context minimization: the decision gets only what it needs. Here: the question, and FACTS ABOUT the documents
  that we produce ourselves (id, kind, status, update date), never the documents' free text.
- the router reads typed fields that our own code produced, not raw tool text (CaMeL, "reasoning-blind" guards).
The free text still has a use: screening it for instructions (step 3b, research/router.py).
"""
from research.corpus import corpus


def preview_hits(question: str, k: int = 3) -> list[dict]:
    return corpus().search(question, k=k)


def routing_state(question: str) -> dict:
    """The state for the routing decision."""
    docs = corpus().docs
    sources = [docs[h["doc_id"]] for h in preview_hits(question)]
    # Only facts from our own index. A page's title and snippet are its author's text: they go to the injection
    # screen (untrusted_text), never into the decision.
    return {
        "question": question,
        "likely_sources": [{"doc_id": d.id, "kind": d.kind, "status": d.status, "updated": d.updated}
                           for d in sources],
    }


def untrusted_text(question: str) -> str:
    """Everything in the decision's inputs that did not come from our own code: the question as the user wrote
    it, and the text of the pages the preview found. What the injection screen (step 3b) reads."""
    pages = "\n".join(f"{h['title']}: {h['snippet']}" for h in preview_hits(question))
    return f"השאלה: {question}\n\nתוצאות חיפוש:\n{pages}"
