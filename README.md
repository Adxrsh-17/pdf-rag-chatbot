# RAG Chatbot

A document-grounded RAG chatbot built over a local PDF knowledge base. The system ingests the handbook, creates embeddings with HuggingFace MiniLM, stores vectors in Pinecone, retrieves relevant chunks, and generates answers through a LangGraph-driven flow using Groq.

## What It Does

- Answers questions only from the uploaded PDF
- Uses a retrieval tool for every knowledge query
- Applies section-aware retrieval for structured prompts such as strengths and weak points
- Rejects unsupported or out-of-document questions instead of hallucinating

## Source Document

Current document:

- `generative-ai-handbook.pdf`

## Pipeline

1. **Document loading**  
   The PDF is loaded locally with `PDFReader`.

2. **Chunking**  
   Text is split into overlapping chunks with `SentenceSplitter`.

3. **Embeddings**  
   Each chunk is embedded with `sentence-transformers/all-MiniLM-L6-v2`.

4. **Vector storage**  
   Embeddings and chunk metadata are stored in Pinecone.

5. **Retrieval**  
   The user query is rewritten for search, embedded, and used for Pinecone similarity retrieval.

6. **Post-retrieval filtering**  
   Retrieved chunks are filtered and reranked using lightweight section-aware rules. This helps the chatbot target the correct section for prompts like:
   - `known strengths`
   - `weak points`
   - `concepts`
   - `steps` or `process`

7. **Answer generation**  
   The final answer is generated only from retrieved context. If the answer is not supported by the document, the chatbot returns a rejection message.

## Tool Usage

The chatbot uses a retrieval tool named `search_knowledge_base`.

Why this matters:

- it enforces true RAG behavior
- it prevents direct free-form answering without retrieval
- it makes knowledge queries traceable during debugging

When a knowledge query is processed, the tool is invoked first, then the returned chunks are passed into the answer step.

## Current Strengths

- Pinecone-backed retrieval
- grounded answering
- safe rejection of unsupported queries
- section-aware handling for handbook sections such as:
  - known strengths of generative AI
  - known weak points of generative AI
- factual lookup support for content present in the document

## Current Scope

This chatbot is only as complete as the source document it is built on.

That means:

- if the PDF contains the answer, the chatbot can retrieve and answer it
- if the PDF does not contain the answer, the chatbot should reject it

Some technical topics may still be rejected if they are not present in the handbook, even if they are valid AI topics in general.

## Setup

1. Create a `.env` file from `.env.example`
2. Add your API keys
3. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

4. Run the chatbot

```powershell
python app.py
```

## Environment Variables

- `GROQ_API_KEY`
- `PINECONE_API_KEY`
- `PINECONE_INDEX_NAME`
- `PINECONE_CLOUD`
- `PINECONE_REGION`
- `RAG_PDF_PATH` (optional override for the local PDF path)

## Example Queries

- `What are the known strengths of generative AI?`
- `What are the known weak points of generative AI?`
- `When did the Dartmouth Workshop launch the era of AI?`
- `Who is the CEO of Tesla?`

## Expected Behavior

- Answers come from retrieved document content only
- Out-of-document questions are rejected
- Pinecone is reused when the current PDF is already indexed
- The index is rebuilt if the stored data no longer matches the current PDF

## Notes

- The system is optimized for the current handbook and similar document-grounded Q&A workflows.
- To support more topics, add more source documents and re-ingest them into the knowledge base.
