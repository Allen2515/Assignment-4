"""KG query system for Assignment 4.

Keep these APIs unchanged for auto-test:
- generate_text(messages, max_new_tokens=220)
- get_relevant_articles(question)
- generate_answer(question, rule_results)

Keep Rule fields aligned with build_kg output:
rule_id, type, action, result, art_ref, reg_name
"""

import os
import re
from typing import Any

from neo4j import GraphDatabase
from dotenv import load_dotenv

from llm_loader import load_local_llm, get_tokenizer, get_raw_pipeline


# ========== 0) Initialization ==========
load_dotenv()

URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
AUTH = (
    os.getenv("NEO4J_USER", "neo4j"),
    os.getenv("NEO4J_PASSWORD", "password"),
)

for key in ["http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY"]:
    if key in os.environ:
        del os.environ[key]


try:
    driver = GraphDatabase.driver(URI, auth=AUTH)
    driver.verify_connectivity()
except Exception as e:
    print(f"Neo4j connection warning: {e}")
    driver = None


# ========== 1) Public API (query flow order) ==========
# Order: extract_entities -> build_typed_cypher -> get_relevant_articles -> generate_answer

def generate_text(messages: list[dict[str, str]], max_new_tokens: int = 220) -> str:
    """Call local HF model via chat template + raw pipeline."""
    tok = get_tokenizer()
    pipe = get_raw_pipeline()
    if tok is None or pipe is None:
        load_local_llm()
        tok = get_tokenizer()
        pipe = get_raw_pipeline()
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return pipe(prompt, max_new_tokens=max_new_tokens)[0]["generated_text"].strip()


# Stop-words to skip when extracting question keywords
_STOP_WORDS = {
    "what", "is", "the", "a", "an", "for", "of", "in", "to", "how", "many",
    "can", "i", "my", "are", "be", "this", "that", "which", "will", "if",
    "before", "after", "when", "under", "at", "on", "by", "from", "with",
    "such", "as", "it", "its", "was", "not", "no", "or", "and", "but",
    "does", "do", "did", "has", "have", "had", "may", "might", "should",
    "would", "could", "than", "more", "less", "also", "only", "any",
    "them", "they", "their", "student", "students", "take", "taken",
    "get", "give", "given", "being", "using", "during",
}


def extract_entities(question: str) -> dict[str, Any]:
    """Parse question to identify question_type, subject_terms, and aspect."""
    q = question.lower()

    # Identify question type
    question_type = "general"
    if re.search(r"\b(penalty|penalt|punish|consequence|what happen)\b", q):
        question_type = "penalty"
    elif re.search(r"\b(fee|cost|price|charge|ntd|dollar)\b", q):
        question_type = "fee"
    elif re.search(r"\b(how many|minimum|maximum|at least|at most|total)\b", q):
        question_type = "quantity"
    elif re.search(r"\b(allowed|can i|may i|permitted|is.*allowed)\b", q):
        question_type = "eligibility"
    elif re.search(r"\b(how long|duration|period|years|semesters|days|minutes)\b", q):
        question_type = "duration"
    elif re.search(r"\b(passing score|pass)\b", q):
        question_type = "academic"

    # Extract keywords (preserve numbers)
    tokens = re.findall(r"\b[\w]+\b", q)
    subject_terms = [
        t for t in tokens
        if t not in _STOP_WORDS and (len(t) > 2 or t.isdigit())
    ]

    return {
        "question_type": question_type,
        "subject_terms": subject_terms,
        "aspect": question_type,
    }


def _sanitize_query(terms: list[str]) -> str:
    """Build a Lucene-safe fulltext query from a list of terms."""
    clean = []
    for t in terms:
        t = re.sub(r"[+\-&|!(){}\[\]^\"~*?:\\/]", "", t)
        if t and len(t) > 1:
            clean.append(t)
    return " ".join(clean) if clean else "*"


def build_typed_cypher(entities: dict[str, Any]) -> tuple[str, str]:
    """Return (typed_query, broad_query) Cypher strings for fulltext retrieval."""
    cypher_typed = """
    CALL db.index.fulltext.queryNodes("rule_idx", $typed_query)
    YIELD node, score
    MATCH (a:Article)-[:CONTAINS_RULE]->(node)
    RETURN node.rule_id  AS rule_id,
           node.type     AS type,
           node.action   AS action,
           node.result   AS result,
           node.art_ref  AS art_ref,
           node.reg_name AS reg_name,
           a.content     AS article_content,
           score
    ORDER BY score DESC
    LIMIT 5
    """

    cypher_broad = """
    CALL db.index.fulltext.queryNodes("article_content_idx", $broad_query)
    YIELD node, score
    MATCH (node)-[:CONTAINS_RULE]->(r:Rule)
    RETURN r.rule_id   AS rule_id,
           r.type      AS type,
           r.action    AS action,
           r.result    AS result,
           r.art_ref   AS art_ref,
           r.reg_name  AS reg_name,
           node.content AS article_content,
           score
    ORDER BY score DESC
    LIMIT 5
    """

    return cypher_typed, cypher_broad


def get_relevant_articles(question: str) -> list[dict[str, Any]]:
    """Run typed + broad fulltext retrieval and return merged, deduplicated rule dicts."""
    if driver is None:
        return []

    entities = extract_entities(question)
    subject_terms = entities.get("subject_terms", [])

    if not subject_terms:
        return []

    typed_q = _sanitize_query(subject_terms[:5])
    broad_q = _sanitize_query(subject_terms[:8])

    cypher_typed, cypher_broad = build_typed_cypher(entities)

    results: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    with driver.session() as session:
        # Primary: rule-level fulltext search
        try:
            for record in session.run(cypher_typed, typed_query=typed_q):
                rid = record.get("rule_id")
                if rid and rid not in seen_ids:
                    seen_ids.add(rid)
                    results.append(dict(record))
        except Exception as e:
            print(f"[Typed query error]: {e}")

        # Secondary: article-level fulltext search (routed through KG)
        try:
            for record in session.run(cypher_broad, broad_query=broad_q):
                rid = record.get("rule_id")
                if rid and rid not in seen_ids:
                    seen_ids.add(rid)
                    results.append(dict(record))
        except Exception as e:
            print(f"[Broad query error]: {e}")

        # Fallback: keyword search on article content if no results yet
        if not results:
            fallback_q = _sanitize_query(subject_terms[:3])
            fallback_cypher = """
            MATCH (a:Article)
            WHERE toLower(a.content) CONTAINS toLower($kw)
            MATCH (a)-[:CONTAINS_RULE]->(r:Rule)
            RETURN r.rule_id   AS rule_id,
                   r.type      AS type,
                   r.action    AS action,
                   r.result    AS result,
                   r.art_ref   AS art_ref,
                   r.reg_name  AS reg_name,
                   a.content   AS article_content,
                   1.0         AS score
            LIMIT 5
            """
            try:
                for kw in subject_terms[:3]:
                    for record in session.run(fallback_cypher, kw=kw):
                        rid = record.get("rule_id")
                        if rid and rid not in seen_ids:
                            seen_ids.add(rid)
                            results.append(dict(record))
                    if results:
                        break
            except Exception as e:
                print(f"[Fallback query error]: {e}")

    return results[:10]


def generate_answer(question: str, rule_results: list[dict[str, Any]]) -> str:
    """Generate a grounded answer from retrieved rule evidence using the local LLM."""
    if not rule_results:
        return "Insufficient rule evidence to answer this question."

    # Build concise evidence block (deduplicated)
    evidence_lines: list[str] = []
    seen_content: set[str] = set()

    for r in rule_results[:5]:
        reg_name = r.get("reg_name", "")
        art_ref = r.get("art_ref", "")
        action = r.get("action", "")
        result_text = r.get("result", "")
        art_content = r.get("article_content", "")

        rule_line = f"[{reg_name} | {art_ref}] Action: {action} → Result: {result_text}"
        if rule_line not in seen_content:
            seen_content.add(rule_line)
            evidence_lines.append(rule_line)

        # Include article text for richer context (truncated)
        if art_content:
            ctx = art_content[:400]
            ctx_line = f"Article text: {ctx}"
            if ctx_line not in seen_content:
                seen_content.add(ctx_line)
                evidence_lines.append(ctx_line)

    evidence = "\n".join(evidence_lines)

    messages = [
        {
            "role": "system",
            "content": (
                "You are a precise university regulation assistant. "
                "Answer the question using ONLY the provided regulation evidence. "
                "Be concise and specific — include the exact number, rule, or fact asked for. "
                "Do not add information not found in the evidence."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Question: {question}\n\n"
                f"Regulation Evidence:\n{evidence}\n\n"
                "Direct answer (be brief and cite the specific fact):"
            ),
        },
    ]

    return generate_text(messages, max_new_tokens=150)


def main() -> None:
    """Interactive CLI."""
    if driver is None:
        print("Cannot start: Neo4j not available.")
        return

    load_local_llm()

    print("=" * 55)
    print("NCU Regulation Assistant")
    print("=" * 55)
    print("Try: 'What is the penalty for forgetting student ID?'")
    print("Type 'exit' to quit.\n")

    while True:
        try:
            user_q = input("\nUser: ").strip()
            if not user_q:
                continue
            if user_q.lower() in {"exit", "quit"}:
                print("Bye!")
                break

            results = get_relevant_articles(user_q)
            answer = generate_answer(user_q, results)
            print(f"Bot: {answer}")

        except KeyboardInterrupt:
            print("\nBye!")
            break
        except Exception as e:
            print(f"Error: {e}")

    driver.close()


if __name__ == "__main__":
    main()
