"""Model routing: which model answers which question.

Two strategies (research/configs.py chooses between them):

- route(question): a router. Decides BEFORE running, from the question alone, and runs one model.
  It may not look at the dataset's metadata (category, answerable): in production nobody labels the questions.
- needs_escalation(result): a cascade. The cheap model answers first; cheap checks in code decide whether the answer
  is good enough, and if not, the same question runs again on the stronger model. A cascade pays twice for every
  question it escalates, so the checks must be cheap and must not escalate too often.

The checks may use what the run recorded (result["citations"], result["fetched"], result["report"]), never the
expected answer: in production there is none.
"""
import re

from research.corpus import corpus
from research.llm import GAP, split_parts
from research.pricing import HAIKU, SONNET


def route(question: str) -> str:
    """Returns the model for this question: HAIKU for questions a small model handles well, SONNET otherwise.
    Start by running the all-Haiku configuration (python bench.py --config haiku) and reading, per category,
    where Haiku fails. Then write rules that send those questions to Sonnet. Look at the questions themselves
    (evals/tasks.jsonl): what do the hard ones have in common?"""
    # Rule 1: a multi-part question. Haiku ignores "כל חלקי השאלה" and answers only one part (synthesis failed).
    if len(split_parts(question)) > 1:
        return SONNET
    # Rule 2: a topic with superseded documents in the corpus (price list 2024, warranty 2023): prices, fees,
    # add-ons and warranty. Haiku misses half the time that a document was replaced (stale failed). If the question
    # names a year itself, the old document is the right one and there is nothing to miss.
    if re.search(VERSIONED_TOPIC, question) and not re.search(r"20\d\d", question):
        return SONNET
    # Everything else (one fact, a spec, an alert code, "no source" questions): Haiku is as good, 20x cheaper.
    return HAIKU


# Topics whose documents have an older, superseded version (corpus: status superseded).
VERSIONED_TOPIC = r"מחיר|עולה|עלות|דמי|תוספת|אחריות"


def needs_escalation(result: dict) -> tuple[bool, str]:
    """After the cheap model answered: should the question run again on the stronger model?
    Returns (True/False, the reason). Used by the "cascade" configuration (step 3b)."""
    question, report = result.get("question", ""), result.get("report", "")
    cited = [c["doc_id"] for c in result.get("citations", [])]
    fetched = set(result.get("fetched", []))
    docs = corpus().docs
    # 1. A cited source that does not exist, or that the agent never opened: the citation is invented.
    bad = [d for d in cited if d not in docs or d not in fetched]
    if bad:
        return True, f"cited but not fetched / unknown: {', '.join(bad)}"
    # 2. A superseded document, when the question did not ask about its period (no year in the question).
    old = [d for d in cited if docs[d].status == "superseded"]
    if old and not re.search(r"20\d\d", question):
        return True, f"cites superseded: {', '.join(old)}"
    # 3. A multi-part question: each part needs its own answer (a cited claim, or an explicit "not found").
    #    Haiku tends to answer only the first part.
    parts = split_parts(question)
    if len(parts) > 1:
        body = report.partition("מקורות:")[0]
        answered = len(re.findall(r"\[\d+\]", body)) + body.count(GAP)
        if answered < len(parts) or len(set(cited)) < 2:
            return True, f"{len(parts)} parts, {answered} claims from {len(set(cited))} source(s)"
    # 4. No answer at all and no citation: try the stronger model before saying "not found".
    if not cited and GAP not in report:
        return True, "no citations"
    return False, ""
