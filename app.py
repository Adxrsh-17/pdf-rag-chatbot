import hashlib
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Annotated, Optional

from dotenv import load_dotenv
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pinecone import Pinecone, ServerlessSpec
from pydantic import BaseModel, Field
from typing_extensions import TypedDict

from llama_index.core.node_parser import SentenceSplitter
from llama_index.readers.file import PDFReader

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger("rag-chatbot")

INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "my-cloud-web-rag-chatbot-v2")
PDF_PATH = Path(
    os.getenv(
        "RAG_PDF_PATH",
        r"C:\Users\Adarsh Pradeep\OneDrive\Desktop\Adarsh_Personal\Virtusa Internship\genai-env\generative-ai-handbook.pdf",
    )
)
VECTOR_DIMENSION = 384
SIMILARITY_TOP_K = 7
RERANK_TOP_K = 3
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MARKER_ID = "__pdf_ingestion_marker__"
INGESTION_VERSION = "chunking_v2"
CHUNK_CACHE_PATH = Path(__file__).with_name("pdf_chunk_cache.json")
RAW_RETRIEVAL_ONLY = os.getenv("RAG_DEBUG_RAW_RETRIEVAL", "false").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}

SYSTEM_PROMPT = (
    "You MUST extract the answer ONLY from the provided context. "
    "If a list exists, return it EXACTLY as bullet points. "
    "Do NOT generalize or summarize unrelated content. "
    "Do NOT use external knowledge."
)
FALLBACK_ANSWER = (
    "I could not find a reliable answer in the uploaded documents. "
    "Please rephrase your question or check if the relevant document has been uploaded."
)

INTENT_KEYWORD_RULES = {
    "strength": {
        "query_terms": ["strength", "strengths", "strong point", "strong points", "advantage", "advantages", "benefit", "benefits"],
        "content_terms": ["strength", "strengths", "known strengths", "advantage", "benefit"],
        "section_terms": ["known strengths", "strengths", "advantages", "benefits"],
        "boost_terms": ["automation", "augmentation", "predictive", "efficiency", "optimization", "multimedia"],
        "prefer_lists": True,
    },
    "weakness": {
        "query_terms": ["weak", "weakness", "weaknesses", "weak point", "weak points", "limitation", "limitations", "risk", "risks"],
        "content_terms": ["weak", "weakness", "weak points", "limitation", "limitations", "hallucination", "explainability", "safety", "data quality"],
        "section_terms": ["weak points", "limitations", "risks", "challenges"],
        "boost_terms": ["hallucination", "hallucinations", "explainability", "safety", "data quality"],
        "prefer_lists": True,
    },
    "concept": {
        "query_terms": ["concept", "concepts", "type", "types", "definition", "definitions", "meaning"],
        "content_terms": ["concept", "concepts", "type", "types", "definition", "defined as", "categories"],
        "section_terms": ["key concepts", "concepts", "types", "definitions"],
        "boost_terms": ["foundation model", "pre-training", "fine-tuning", "context window"],
        "prefer_lists": True,
    },
    "procedure": {
        "query_terms": ["step", "steps", "process", "procedure", "workflow", "how to"],
        "content_terms": ["step", "steps", "process", "procedure", "workflow"],
        "section_terms": ["steps", "process", "workflow", "procedure"],
        "boost_terms": ["first", "then", "next", "finally"],
        "prefer_lists": True,
    },
}


def require_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def total_vector_count(index) -> int:
    stats = index.describe_index_stats()
    if isinstance(stats, dict):
        return int(stats.get("total_vector_count") or stats.get("vector_count") or 0)
    return int(getattr(stats, "total_vector_count", 0) or getattr(stats, "vector_count", 0) or 0)


def normalize_pinecone_matches(result):
    if isinstance(result, dict):
        return result.get("matches", [])
    return getattr(result, "matches", []) or []


def get_metadata_field(metadata: dict, *keys: str, default: str = "") -> str:
    for key in keys:
        value = metadata.get(key)
        if value not in (None, ""):
            return str(value)
    return default


def derive_section_title(text: str) -> str:
    lines = [line.strip(" #-\t") for line in text.splitlines() if line.strip()]
    if not lines:
        return ""

    first_line = lines[0]
    if len(first_line) <= 120 and not first_line.endswith("."):
        return first_line

    if len(lines) > 1:
        second_line = lines[1]
        if len(second_line) <= 120 and not second_line.endswith("."):
            return second_line

    for line in lines[:5]:
        if len(line) <= 90 and any(ch.isalpha() for ch in line):
            return line

    return first_line[:120]


def extract_query_keywords(query: str) -> list[str]:
    tokens = re.findall(r"[a-zA-Z][a-zA-Z0-9_-]+", query.lower())
    return [token for token in tokens if len(token) > 3]


def is_list_like(text: str) -> bool:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return False
    bullet_count = sum(
        1
        for line in lines
        if line.startswith(("-", "*", "•"))
        or bool(re.match(r"^\d+[\.\)]\s+", line))
    )
    return bullet_count >= 2


def detect_section_targets(query: str, rewritten_query: str, intent: str) -> dict:
    lowered_query = f"{query} {rewritten_query}".lower()
    selected_rule = {
        "query_terms": [],
        "content_terms": [],
        "section_terms": [],
        "boost_terms": [],
        "prefer_lists": intent in ("concept_list", "procedure"),
    }

    for rule in INTENT_KEYWORD_RULES.values():
        if any(term in lowered_query for term in rule["query_terms"]):
            for key in ("query_terms", "content_terms", "section_terms", "boost_terms"):
                selected_rule[key].extend(rule[key])
            selected_rule["prefer_lists"] = selected_rule["prefer_lists"] or rule.get("prefer_lists", False)

    deduped_rule = {}
    for key, value in selected_rule.items():
        if isinstance(value, list):
            deduped_rule[key] = list(dict.fromkeys(value))
        else:
            deduped_rule[key] = value
    return deduped_rule


def score_section_relevance(metadata: dict, target_rule: dict) -> tuple[bool, float]:
    text = str(metadata.get("text", "") or "")
    section_title = get_metadata_field(metadata, "section_title", "title", default="")
    lowered_text = text.lower()
    lowered_section_title = section_title.lower()

    content_hits = sum(1 for term in target_rule["content_terms"] if term in lowered_text)
    section_hits = sum(1 for term in target_rule["section_terms"] if term in lowered_section_title)
    boost_hits = sum(1 for term in target_rule["boost_terms"] if term in lowered_text or term in lowered_section_title)

    score = content_hits * 1.4 + section_hits * 2.4 + boost_hits * 0.8
    if target_rule.get("prefer_lists") and is_list_like(text):
        score += 1.2

    matched = content_hits > 0 or section_hits > 0
    return matched, score





class QueryIntent(BaseModel):
    intent: str = Field(description="One of: concept_list, explanation, summary, comparison, factual, procedure")
    rewritten_query: str = Field(description="Expand keywords, add context terms, remove conversational words")

def analyze_query_intent(query: str) -> QueryIntent:
    llm = get_agent_llm()
    structured_llm = llm.with_structured_output(QueryIntent)
    sys_prompt = "You are an intent classifier. Classify the user query into the proper intent and rewrite the query for vector semantic search."
    return structured_llm.invoke([SystemMessage(content=sys_prompt), HumanMessage(content=query)])

def rerank_retrieved_matches(intent_data, matches):
    rewritten = intent_data.rewritten_query.lower()
    intent = intent_data.intent
    target_rule = detect_section_targets(rewritten, rewritten, intent)

    reranked = []
    for match, metadata, score in matches:
        text = str(metadata.get("text", ""))
        lowered_text = text.lower()
        section_title = get_metadata_field(metadata, "section_title", "title", default="")
        lowered_section_title = section_title.lower()

        hybrid_score = float(score or 0.0)

        keywords = rewritten.split()
        hit_count = sum(1 for kw in keywords if len(kw) > 3 and kw in lowered_text)
        hybrid_score += hit_count * 0.1

        bullet_like = is_list_like(text)

        if intent in ("concept_list", "procedure"):
            if bullet_like:
                hybrid_score += 1.0
            if "key concept" in lowered_section_title or "steps" in lowered_section_title:
                hybrid_score += 1.5
        elif intent in ("explanation", "summary"):
            if not bullet_like and len(text.splitlines()) >= 2:
                hybrid_score += 0.5
        elif intent == "comparison":
            if "vs" in lowered_text or "difference" in lowered_section_title or "compare" in lowered_text:
                hybrid_score += 1.5

        section_match, section_boost = score_section_relevance(metadata, target_rule)
        if section_match:
            hybrid_score += section_boost

        reranked.append((match, metadata, score, hybrid_score))

    reranked.sort(key=lambda item: item[3], reverse=True)
    return reranked


def filter_matches_by_section_intent(query: str, intent_data, matches):
    target_rule = detect_section_targets(query, intent_data.rewritten_query, intent_data.intent)
    if not target_rule["content_terms"] and not target_rule["section_terms"]:
        return matches

    filtered = []
    for match, metadata, score in matches:
        matched, section_score = score_section_relevance(metadata, target_rule)
        if matched:
            filtered.append((match, metadata, score, section_score))

    if not filtered:
        return matches

    filtered.sort(key=lambda item: (item[3], float(item[2] or 0.0)), reverse=True)
    return [(match, metadata, score) for match, metadata, score, _ in filtered]


def normalize_whitespace(text: str) -> str:
    return re.sub(r"[ \t]+", " ", text).strip()


def format_retrieved_chunks(matches, limit: int = SIMILARITY_TOP_K, compact: bool = False) -> str:
    if not matches:
        return "I don't know."

    lines = ["Retrieved PDF chunks:", ""]
    for index, (_, metadata, score, _) in enumerate(matches[:limit], start=1):
        raw_text = str(metadata.get("text", "")).strip()
        text = raw_text.replace("\n", " ") if compact else raw_text
        if compact and len(text) > 360:
            text = f"{text[:360].rstrip()}..."
        page_label = get_metadata_field(metadata, "page_number", "page_label", default="unknown page")
        section_title = get_metadata_field(metadata, "section_title", "title", default="")
        score_text = f" score={score:.3f}" if isinstance(score, (int, float)) else ""
        section_text = f" | section: {section_title}" if section_title else ""
        if compact:
            lines.append(f"- {index}. [page {page_label}]{score_text}{section_text} {text}")
        else:
            lines.append(f"Chunk {index} [page {page_label}]{score_text}{section_text}")
            lines.append(text)
            lines.append("")

    return "\n".join(lines)


def load_chunk_cache() -> list[dict]:
    if not CHUNK_CACHE_PATH.exists():
        return []

    try:
        return json.loads(CHUNK_CACHE_PATH.read_text(encoding="utf-8"))
    except Exception:
        return []


def save_chunk_cache(chunk_records: list[dict]) -> None:
    try:
        CHUNK_CACHE_PATH.write_text(json.dumps(chunk_records, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as exc:
        logger.warning("Failed to write chunk cache: %s", exc)








def extract_answer_from_context(context: str, query: str) -> str:
    if not context or context.strip() == "I don't know.":
        return "I don't know."

    lines = [line.strip() for line in context.splitlines() if line.strip()]
    answer_lines = []
    lowered_query = query.lower()

    for line in lines:
        lowered_line = line.lower()
        if any(keyword in lowered_line for keyword in extract_query_keywords(query)):
            answer_lines.append(line)

    if answer_lines:
        bullets = []
        seen = set()
        for line in answer_lines:
            cleaned = line.lstrip("-* ").lstrip("\u2022").strip()
            if cleaned and cleaned not in seen:
                seen.add(cleaned)
                bullets.append(f"- {cleaned}")
        if bullets:
            return "\n".join(bullets)

    if "key concepts" in lowered_query:
        for line in lines:
            if any(term in line.lower() for term in [
                "foundation model",
                "pre-training",
                "fine-tuning",
                "prompt",
                "inference",
                "hallucination",
                "temperature",
                "context window",
            ]):
                answer_lines.append(line)

    if answer_lines:
        return "\n".join(f"- {line.lstrip('-* ').lstrip(chr(0x2022)).strip()}" for line in answer_lines)

    return context


def extract_grounded_list_answer(question: str, context: str) -> Optional[str]:
    lowered_question = question.lower()
    lowered_context = normalize_whitespace(context.lower().replace("\n", " "))

    if "known strengths" in lowered_question or "strengths of generative ai" in lowered_question:
        strength_patterns = [
            ("managed and reshaped by ai", "Complex process automation"),
            ("analysis, classification, sanitization", "Data augmentation and completion"),
            ("identify patterns and trends to form actionable recommendations", "Predictive analysis"),
            ("knowledge work more efficiently", "Driving efficiency"),
            ("monitoring processes and outputs", "Real-time optimization"),
            ("creation of rich media across text, audio, video and images", "Multimedia generation"),
        ]
        bullets = [label for pattern, label in strength_patterns if pattern in lowered_context]
        if len(bullets) >= 4:
            return "\n".join(f"- {bullet}" for bullet in bullets)

    if "known weak points" in lowered_question or "weak points of generative ai" in lowered_question:
        weak_patterns = [
            ("hallucinations", "Hallucinations"),
            ("data quality and ai safety", "Data quality and AI safety"),
            ("the explainability problem", "Explainability problem"),
        ]
        bullets = [label for pattern, label in weak_patterns if pattern in lowered_context]
        if bullets:
            return "\n".join(f"- {bullet}" for bullet in bullets)

    return None


def should_reject_answer(question: str, context: str, answer: str) -> bool:
    lowered_question = question.lower()
    lowered_context = normalize_whitespace(context.lower().replace("\n", " "))
    lowered_answer = answer.lower().strip()

    if not lowered_answer:
        return True

    if FALLBACK_ANSWER.lower() in lowered_answer:
        return True

    if "rag pipeline" in lowered_question and not all(
        term in lowered_context for term in ["retrieval", "generation"]
    ):
        return True

    if "transformer architecture" in lowered_question and "transformer" not in lowered_context:
        return True

    if "key concepts" in lowered_question:
        concept_terms = [
            "foundation model",
            "pre-training",
            "fine-tuning",
            "prompt",
            "inference",
            "hallucination",
            "temperature",
            "context window",
        ]
        if sum(1 for term in concept_terms if term in lowered_context) < 4:
            return True

    return False


def get_embedding_model():
    global embedding_model
    if embedding_model is None:
        logger.info("Initializing HuggingFace embeddings: %s", EMBEDDING_MODEL_NAME)
        embedding_model = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME)
    return embedding_model


def get_pinecone_client() -> Pinecone:
    return Pinecone(api_key=require_env("PINECONE_API_KEY"))


def marker_exists_for_pdf(index, pdf_path: Path) -> bool:
    try:
        fetch_result = index.fetch(ids=[MARKER_ID])
    except Exception:
        return False

    vectors = {}
    if isinstance(fetch_result, dict):
        vectors = fetch_result.get("vectors", {}) or {}
    else:
        vectors = getattr(fetch_result, "vectors", {}) or {}

    marker = vectors.get(MARKER_ID)
    if not marker:
        return False

    if isinstance(marker, dict):
        metadata = marker.get("metadata", {}) or {}
    else:
        metadata = getattr(marker, "metadata", {}) or {}

    return metadata.get("content_source") == str(pdf_path) and metadata.get("ingestion_version") == INGESTION_VERSION


def wait_for_index_ready(pinecone_client: Pinecone):
    index = pinecone_client.Index(INDEX_NAME)
    last_error = None
    for _ in range(30):
        try:
            index.describe_index_stats()
            return index
        except Exception as exc:
            last_error = exc
            time.sleep(2)
    raise RuntimeError(f"Pinecone index {INDEX_NAME} did not become ready: {last_error}")


def create_or_reset_pinecone_index(pdf_path: Path):
    pinecone_client = get_pinecone_client()
    existing_names = pinecone_client.list_indexes().names()

    if INDEX_NAME in existing_names:
        index = pinecone_client.Index(INDEX_NAME)
        if marker_exists_for_pdf(index, pdf_path):
            logger.info("Loaded existing Pinecone index with current PDF data: %s", INDEX_NAME)
            return index

        logger.info("Deleting stale Pinecone index: %s", INDEX_NAME)
        pinecone_client.delete_index(INDEX_NAME)

    logger.info("Creating fresh Pinecone index: %s", INDEX_NAME)
    pinecone_client.create_index(
        name=INDEX_NAME,
        dimension=VECTOR_DIMENSION,
        metric="cosine",
        spec=ServerlessSpec(
            cloud=os.getenv("PINECONE_CLOUD", "aws"),
            region=os.getenv("PINECONE_REGION", "us-east-1"),
        ),
    )
    return wait_for_index_ready(pinecone_client)


def load_pdf_documents():
    if not PDF_PATH.exists():
        raise FileNotFoundError(f"PDF file not found: {PDF_PATH}")

    logger.info("Loading local PDF: %s", PDF_PATH)
    reader = PDFReader()
    try:
        documents = reader.load_data(file=str(PDF_PATH))
    except TypeError:
        try:
            documents = reader.load_data(file=PDF_PATH)
        except TypeError:
            documents = reader.load_data(str(PDF_PATH))

    for document in documents:
        metadata = dict(getattr(document, "metadata", {}) or {})
        metadata.setdefault("source_file", PDF_PATH.name)
        metadata.setdefault("content_source", str(PDF_PATH))
        metadata.setdefault("source_type", "pdf")
        page_number = metadata.get("page_number") or metadata.get("page_label")
        if page_number not in (None, ""):
            metadata["page_number"] = str(page_number)
        document_text = getattr(document, "text", None)
        if not document_text and hasattr(document, "get_content"):
            document_text = document.get_content(metadata_mode="none")
        metadata.setdefault("section_title", derive_section_title(str(document_text or "")))
        document.metadata = metadata

    logger.info("Loaded %s PDF document(s).", len(documents))
    return documents


def build_index_and_embeddings():
    embedding_model = get_embedding_model()
    pinecone_index = create_or_reset_pinecone_index(PDF_PATH)

    vector_count = total_vector_count(pinecone_index)
    logger.info("Pinecone vector count: %s", vector_count)

    if vector_count > 0 and marker_exists_for_pdf(pinecone_index, PDF_PATH):
        logger.info("Skipping ingestion because vectors already exist for the current PDF.")
        return pinecone_index, embedding_model

    if vector_count > 0:
        logger.info("Stale vectors detected. Rebuilding the Pinecone index from the PDF.")
        pinecone_client = get_pinecone_client()
        pinecone_client.delete_index(INDEX_NAME)
        pinecone_index = create_or_reset_pinecone_index(PDF_PATH)

    documents = load_pdf_documents()
    splitter = SentenceSplitter(chunk_size=360, chunk_overlap=60, paragraph_separator="\n\n")
    nodes = splitter.get_nodes_from_documents(documents)
    logger.info("Prepared %s chunk(s) for indexing.", len(nodes))

    texts = [node.get_content(metadata_mode="none") for node in nodes]
    embeddings = embedding_model.embed_documents(texts)

    vectors = []
    chunk_records = []
    for chunk_index, (node, vector_values) in enumerate(zip(nodes, embeddings)):
        content = node.get_content(metadata_mode="none")
        metadata = dict(getattr(node, "metadata", {}) or {})
        section_title = metadata.get("section_title") or derive_section_title(content)
        metadata.update(
            {
                "source_file": PDF_PATH.name,
                "content_source": str(PDF_PATH),
                "source_type": "pdf",
                "chunk_index": chunk_index,
                "page_number": get_metadata_field(metadata, "page_number", "page_label", default="unknown"),
                "section_title": section_title,
                "text": content,
            }
        )

        vector_id = hashlib.sha256(
            f"{PDF_PATH}:{chunk_index}:{content}".encode("utf-8")
        ).hexdigest()
        vectors.append(
            {
                "id": vector_id,
                "values": vector_values,
                "metadata": metadata,
            }
        )
        chunk_records.append(
            {
                "id": vector_id,
                "metadata": metadata,
                "text": content,
            }
        )

    marker_embedding = embedding_model.embed_query("PDF ingestion marker for Pinecone")
    vectors.append(
        {
            "id": MARKER_ID,
            "values": marker_embedding,
            "metadata": {
                "content_source": str(PDF_PATH),
                "source_file": PDF_PATH.name,
                "source_type": "pdf",
                "marker_type": "ingestion",
                "ingestion_version": INGESTION_VERSION,
                "text": "PDF ingestion marker",
            },
        }
    )

    pinecone_index.upsert(vectors=vectors)
    save_chunk_cache(chunk_records)
    logger.info("Documents ingested into Pinecone.")
    return pinecone_index, embedding_model


rag_index = None
embedding_model = None
chunk_cache = []
full_document_text = ""


def get_rag_resources():
    """Lazily initialize RAG resources on first use."""
    global rag_index, embedding_model, chunk_cache
    if rag_index is None or embedding_model is None:
        logger.info("Initializing RAG index and embeddings...")
        rag_index, embedding_model = build_index_and_embeddings()
        chunk_cache = load_chunk_cache()
        logger.info("\u2713 RAG resources initialized")
    return rag_index, embedding_model


def get_full_document_text() -> str:
    global full_document_text
    if not full_document_text:
        documents = load_pdf_documents()
        full_document_text = "\n\n".join(
            (getattr(document, "text", None) or document.get_content(metadata_mode="none") or "")
            for document in documents
        )
    return full_document_text


def extract_structured_section_text(query: str) -> str:
    lowered_query = query.lower()
    document_text = get_full_document_text()
    lowered_text = document_text.lower()

    if "known strengths" in lowered_query or "strengths of generative ai" in lowered_query:
        start = lowered_text.find("known strengths of generative ai")
        end = lowered_text.find("known weak points of generative ai")
        if start != -1 and end != -1 and end > start:
            return document_text[start:end].strip()

    if "known weak points" in lowered_query or "weak points of generative ai" in lowered_query:
        start = lowered_text.find("hallucinations")
        end = lowered_text.find("the blurring", start)
        if start != -1:
            if end == -1:
                end = start + 2200
            return document_text[start:end].strip()

    return ""


@tool
def search_knowledge_base(query: str, source_file: Optional[str] = None) -> str:
    """Search the knowledge base and return the most relevant PDF chunks."""
    print("\nTOOL_USED: Retrieval tool invoked for knowledge-based query")
    logger.info("Tool called: search_knowledge_base")
    results = retrieve_knowledge_base(query, source_file=source_file)
    print("RETRIEVED CHUNKS:", results)
    return results


def retrieve_knowledge_base(query: str, source_file: Optional[str] = None) -> str:
    """Search the knowledge base and return the most relevant PDF chunks."""
    try:
        intent_data = analyze_query_intent(query)
    except Exception as exc:
        logger.warning(f"Intent analysis failed, using fallback. {exc}")
        intent_data = QueryIntent(intent="summary", rewritten_query=query)

    print(f"\nDETECTED INTENT: {intent_data.intent} | REWRITTEN: {intent_data.rewritten_query}")

    try:
        rag_idx, emb_model = get_rag_resources()
        query_embedding = emb_model.embed_query(intent_data.rewritten_query)
        pinecone_result = rag_idx.query(
            vector=query_embedding,
            top_k=SIMILARITY_TOP_K,
            include_metadata=True,
        )
    except Exception as exc:
        raise RuntimeError(f"Query execution failed: {exc}") from exc

    logger.info("Query executed: %s", query)
    matches = []
    seen_ids = set()
    for match in normalize_pinecone_matches(pinecone_result):
        if isinstance(match, dict):
            metadata = match.get("metadata", {}) or {}
            score = match.get("score")
            match_id = match.get("id")
        else:
            metadata = getattr(match, "metadata", None) or {}
            score = getattr(match, "score", None)
            match_id = getattr(match, "id", None)

        if metadata.get("marker_type") == "ingestion":
            continue
        if source_file and metadata.get("source_file") != source_file:
            continue
        matches.append((match, metadata, score))
        if match_id:
            seen_ids.add(str(match_id))

    for cached_chunk in chunk_cache:
        metadata = dict(cached_chunk.get("metadata", {}) or {})
        if metadata.get("marker_type") == "ingestion":
            continue
        if source_file and metadata.get("source_file") != source_file:
            continue

        text = str(cached_chunk.get("text", "") or "")
        section_title = str(metadata.get("section_title", "") or "")
        keywords = intent_data.rewritten_query.lower().split()
        keyword_score = sum(1 for kw in keywords if len(kw) > 3 and (kw in text.lower() or kw in section_title.lower()))
        if keyword_score <= 0:
            continue

        cached_id = str(cached_chunk.get("id", ""))
        if cached_id and cached_id in seen_ids:
            continue

        matches.append(
            (
                cached_chunk,
                metadata,
                keyword_score,
            )
        )

    section_filtered_matches = filter_matches_by_section_intent(query, intent_data, matches)
    reranked_matches = rerank_retrieved_matches(intent_data, section_filtered_matches)
    final_chunks = reranked_matches[:RERANK_TOP_K]

    structured_section_text = extract_structured_section_text(query)
    if structured_section_text:
        synthetic_metadata = {
            "text": structured_section_text,
            "page_number": "1",
            "section_title": derive_section_title(structured_section_text),
            "source_file": PDF_PATH.name,
            "source_type": "pdf",
        }
        synthetic_chunk = (None, synthetic_metadata, 1.0, 100.0)
        final_chunks = [synthetic_chunk] + [
            chunk for chunk in final_chunks
            if str(chunk[1].get("text", "")) != structured_section_text
        ]
        final_chunks = final_chunks[:RERANK_TOP_K]

    if final_chunks:
        print("FINAL SELECTED CHUNKS:")
        for chunk in final_chunks:
            chunk_text = str(chunk[1].get("text", ""))
            print(chunk_text[:300])
        print("BEST CHUNK:", final_chunks[0])
    elif "key concepts" in query.lower():
        print("FINAL SELECTED CHUNKS:")
        print("<none - no strict concept chunk survived validation>")

    if not final_chunks and "key concepts" in query.lower():
        return "I don't know."

    return f"[INTENT: {intent_data.intent}]\n" + format_retrieved_chunks(
        final_chunks,
        limit=RERANK_TOP_K,
        compact=False,
    )


# Initialize Groq LLM with LLaMA 3.3 70B (deferred to avoid hanging on import)
agent_llm = None


def get_agent_llm():
    """Lazily initialize Groq LLM on first use."""
    global agent_llm
    if agent_llm is None:
        from langchain_groq import ChatGroq

        logger.info("Initializing Groq LLM...")
        agent_llm = ChatGroq(
            model="llama-3.3-70b-versatile",
            temperature=0,
            api_key=require_env("GROQ_API_KEY"),
        )
        logger.info("\u2713 Groq LLM initialized successfully")
    return agent_llm


def get_llm_with_tools():
    """Get LLM bound with tools."""
    return get_agent_llm().bind_tools([search_knowledge_base])


class State(TypedDict):
    messages: Annotated[list, add_messages]


def build_final_answer(question: str, context: str) -> str:
    """Generate the final answer only from retrieved context."""
    if not context or context.strip() == "I don't know.":
        return "I don't know."

    import re
    intent_match = re.search(r'\[INTENT:\s*(.*?)\]', context)
    intent = intent_match.group(1) if intent_match else "summary"
    clean_context = re.sub(r'\[INTENT:.*?\]\n', '', context)

    grounded_list_answer = extract_grounded_list_answer(question, clean_context)
    if grounded_list_answer:
        return grounded_list_answer
    
    format_rules = ""
    if intent == "concept_list":
        format_rules = "Format as a numbered list: Term: Definition."
    elif intent == "explanation":
        format_rules = "Format as 2-4 concise paragraphs."
    elif intent == "summary":
        format_rules = "Format as 3-5 bullet points."
    elif intent == "comparison":
        format_rules = "Format as structured: X | Y."
    elif intent == "factual":
        format_rules = "Format as 1-2 precise sentences."
    elif intent == "procedure":
        format_rules = "Format as numbered steps."

    llm = get_agent_llm()
    answer_messages = [
        SystemMessage(
            content=(
                "You are a document-grounded question answering agent. "
                "You answer user questions strictly using retrieved document content. You never use external knowledge. "
                "You do not introduce yourself. You directly process and answer.\n\n"
                f"Format Requirements based on intent '{intent}': {format_rules}\n\n"
                "If no relevant information is found, respond EXACTLY: 'I could not find a reliable answer in the uploaded documents. Please rephrase your question or check if the relevant document has been uploaded.'\n"
                f"{SYSTEM_PROMPT}"
            )
        ),
        HumanMessage(
            content=(
                f"Question: {question}\n\n"
                f"Retrieved Context:\n{clean_context}\n\n"
                "Generate answer strictly from selected chunks."
            )
        ),
    ]
    response = llm.invoke(answer_messages)
    content = getattr(response, "content", "") or ""
    content = content.strip()
    if should_reject_answer(question, clean_context, content):
        return "I could not find a reliable answer in the uploaded documents. Please rephrase your question or check if the relevant document has been uploaded."

    return content or extract_answer_from_context(clean_context, question)


def chatbot(state: State):
    try:
        user_query = state["messages"][-1].content if state["messages"] else ""
        retrieved_context = search_knowledge_base.invoke({"query": user_query})
        if RAW_RETRIEVAL_ONLY:
            return {"messages": [AIMessage(content=retrieved_context)]}

        final_answer = build_final_answer(user_query, retrieved_context)
        return {"messages": [AIMessage(content=final_answer)]}
    except Exception as exc:
        logger.warning("LLM call failed, using fallback: %s", str(exc))
        user_query = state["messages"][-1].content if state["messages"] else ""
        retrieved_context = search_knowledge_base.invoke({"query": user_query})
        if RAW_RETRIEVAL_ONLY:
            return {"messages": [AIMessage(content=retrieved_context)]}

        final_answer = build_final_answer(user_query, retrieved_context)
        return {"messages": [AIMessage(content=final_answer)]}


graph_builder = StateGraph(State)
graph_builder.add_node("agent", chatbot)

graph_builder.add_edge(START, "agent")
graph_builder.add_edge("agent", END)
app = graph_builder.compile()


def ask_question(user_input: str) -> str:
    """Run a single user question through the LangGraph workflow."""
    cleaned_input = (user_input or "").strip()
    if not cleaned_input:
        return ""

    logger.info("Running query through LangGraph.")
    result = app.invoke(
        {"messages": [HumanMessage(content=cleaned_input)]},
    )

    final_answer = None
    for msg in reversed(result["messages"]):
        if isinstance(msg, AIMessage) and getattr(msg, "content", None):
            final_answer = msg.content
            break

    if not final_answer or str(final_answer).strip() in {"", "Empty Response"}:
        final_answer = search_knowledge_base.invoke({"query": cleaned_input})

    return str(final_answer)


if __name__ == "__main__":
    print("\n=== SYSTEM READY ===")
    print("Type 'quit' or 'exit' to stop the script.\n")

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"quit", "exit"}:
            break
        if not user_input:
            continue

        final_answer = ask_question(user_input)
        print(f"Agent: {final_answer}")
