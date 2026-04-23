# Assignment 4: KG-based QA for NCU Regulations

## Prerequisites

* Python 3.11
* Docker Desktop (to run Neo4j)
* Internet access for first-time HuggingFace model download (cached locally afterward)

---

## Environment Setup

### 1. Start Neo4j via Docker

```bash
docker run -d --name neo4j -p 7474:7474 -p 7687:7687 -e NEO4J_AUTH=neo4j/password neo4j:latest
```

Verify at http://localhost:7474 (user: `neo4j`, password: `password`).

### 2. Create and activate virtual environment

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**
```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## Execution Order

```bash
# 1. Parse PDFs → SQLite  (skip if ncu_regulations.db is already present)
python setup_data.py

# 2. Build the Knowledge Graph in Neo4j
python build_kg.py

# 3. Optional: interactive manual test
python query_system.py

# 4. Automated benchmark evaluation
python auto_test.py
```

Run all commands from the repository root.

---

## KG Schema Design

### Graph Structure

```
(:Regulation)-[:HAS_ARTICLE]->(:Article)-[:CONTAINS_RULE]->(:Rule)
```

```
Regulation
  ├── id        (integer, primary key)
  ├── name      (string)
  └── category  (string)

Article
  ├── number    (string, e.g. "Article 3" / "Rule 5")
  ├── content   (string, full article text)
  ├── reg_name  (string, parent regulation name)
  └── category  (string)

Rule
  ├── rule_id   (string, unique: "R{reg_id}_{article}_{counter}")
  ├── type      (string: penalty | requirement | fee | duration | condition | procedure | general)
  ├── action    (string, the triggering condition or behavior)
  ├── result    (string, the consequence or outcome)
  ├── art_ref   (string, source article number)
  └── reg_name  (string, source regulation name)
```

### Fulltext Indexes

| Index name            | Indexed fields              | Purpose                                 |
|-----------------------|-----------------------------|-----------------------------------------|
| `article_content_idx` | `Article.content`           | Broad keyword search on article text    |
| `rule_idx`            | `Rule.action`, `Rule.result`| Precise search on structured rule facts |

### Schema Diagram

```
[Regulation] ──HAS_ARTICLE──> [Article] ──CONTAINS_RULE──> [Rule]
  id                             number                       rule_id
  name                           content                      type
  category                       reg_name                     action
                                 category                     result
                                                              art_ref
                                                              reg_name
```

---

## KG Construction Logic (`build_kg.py`)

### Step 1 – Regulation nodes
One node per PDF source, read from the `regulations` SQLite table.

### Step 2 – Article nodes + `HAS_ARTICLE` relationships
One node per parsed article/rule section, read from the `articles` SQLite table.

### Step 3 – Fulltext index on Article content
`article_content_idx` is created over `Article.content` for broad fallback search.

### Step 4 – Rule extraction (LLM + deterministic fallback)

For each article, the system attempts **two-stage rule extraction**:

**Stage A – LLM extraction (primary)**
- The local Qwen2.5-3B-Instruct model is prompted with the article text.
- The model is asked to return a JSON object: `{"rules": [{"type": "...", "action": "...", "result": "..."}]}`.
- Three JSON-parsing strategies are tried in sequence (full parse → brace scan → array scan).
- If valid rules are returned, they are used directly.

**Stage B – Deterministic fallback**
- Applied when LLM output cannot be parsed.
- Splits article content on sentence boundaries.
- Classifies each sentence as `penalty | fee | requirement | duration | academic | eligibility | general` via regex.
- Splits sentence on modal verbs (`will`, `shall`) to separate action from result.
- Always prepends a "full-article" rule so broad keyword searches can match even sparse articles.

**Deduplication**
- Rules with the same leading 80 characters of their `action` field are merged.
- Rules with empty or very short `action`/`result` fields are skipped.

---

## Query Strategy (`query_system.py`)

### Question Parsing (`extract_entities`)
- Detects question type: `penalty | fee | quantity | eligibility | duration | academic | general`.
- Extracts keywords from the question, excluding common stop-words but **preserving numbers**.

### Dual Retrieval (`get_relevant_articles`)

| Channel        | Index                 | Description                                          |
|----------------|-----------------------|------------------------------------------------------|
| Typed (primary)| `rule_idx`            | Searches `Rule.action` + `Rule.result` directly      |
| Broad (secondary)| `article_content_idx` | Searches `Article.content`, then traverses to Rules  |
| Keyword fallback| Cypher `CONTAINS`   | Used only when both fulltext channels return nothing  |

Results from all channels are merged and deduplicated by `rule_id`, returning at most 10 candidates.

### Answer Generation (`generate_answer`)
- Top 5 rule candidates are formatted as evidence lines: `[Regulation | Article] Action → Result`.
- The raw article text is also appended (up to 400 chars) for additional context.
- The local LLM is prompted with a strict instruction to answer **only from the provided evidence**, avoiding hallucination.

---

## Screenshots

> **Note:** Run `build_kg.py` and open the Neo4j Browser at http://localhost:7474, then execute the queries below to reproduce the screenshots.

### All node types

```cypher
MATCH (reg:Regulation)-[:HAS_ARTICLE]->(a:Article)-[:CONTAINS_RULE]->(r:Rule)
RETURN reg, a, r LIMIT 30
```

### Example: Exam penalty rules

```cypher
MATCH (a:Article {reg_name: "NCU Student Examination Rules"})-[:CONTAINS_RULE]->(r:Rule {type: "penalty"})
RETURN a, r LIMIT 20
```

### KG Data Table View

![KG Table Screenshot](kg_screenshot.png)

The table shows the three-layer structure: **Regulation → Article → Rule**, with each Rule's `type`, `action`, and `result` fields extracted from the regulation text.

---

## Failure Analysis and Improvements

### Challenge 1: LLM JSON output instability
Small models (3B parameters) occasionally deviate from the requested JSON format.
**Fix:** Three-stage JSON extraction (full parse → brace scan → array scan) plus a deterministic sentence-based fallback guarantees at least one rule per article.

### Challenge 2: Short articles with no extractable rules
Some articles state definitions or cross-references without actionable rules.
**Fix:** The fallback always creates a "full article" rule whose `action` and `result` fields contain the full text, keeping the article searchable.

### Challenge 3: Fulltext query precision vs. recall trade-off
Searching all keywords with AND yields high precision but low recall; OR yields high recall but too many false positives.
**Fix:** The typed query uses the top 5 most distinctive keywords (implicit OR in Lucene), while the broad query uses up to 8 keywords on article content. A keyword `CONTAINS` fallback is used only when both return empty.

### Challenge 4: Numerical facts buried in long sentences
Numbers like "20 minutes", "200 NTD", "128 credits" must survive into `Rule.result` for retrieval.
**Fix:** The deterministic fallback preserves numbers in the `result` field by using the full sentence text rather than abstracting it away.

---

## File Descriptions

| File              | Purpose                                                       |
|-------------------|---------------------------------------------------------------|
| `setup_data.py`   | Parse PDFs → SQLite (`ncu_regulations.db`)                    |
| `build_kg.py`     | Build Neo4j KG from SQLite (Regulation → Article → Rule)      |
| `llm_loader.py`   | Load and cache local Qwen2.5-3B-Instruct model                |
| `query_system.py` | KG retrieval + LLM-based answer generation                    |
| `auto_test.py`    | Automated benchmark using LLM-as-a-judge on `test_data.json`  |
| `requirements.txt`| Python dependencies                                           |
| `source/`         | Raw NCU regulation PDFs (ncu1–ncu6)                           |
