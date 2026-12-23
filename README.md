# RAG Chunking Strategies Comparison Lab

A comprehensive tool for comparing 5 different chunking strategies for Retrieval-Augmented Generation (RAG) systems.

## 🎯 Overview

This lab allows you to:
- **F1**: Upload up to 5 PDF documents and extract metadata (pages, characters)
- **F2**: Parse and chunk documents using 5 different strategies
- **F3**: Inspect chunks with detailed statistics
- **F4**: Compare answers from all strategies side-by-side
- **F5**: Index chunks into Pinecone vector database
- **F6**: Retrieve and generate answers using RAG
- **F7**: Score answers using a custom rubric
- **F8**: Export results as CSV and summary matrix

## 🏗️ Architecture

### Tech Stack
- **Frontend**: Streamlit
- **Chunking**: Python (custom implementations)
- **Embeddings**: Google Gemini Embedding API (models/embedding-001)
- **LLM**: Claude Haiku 5.5 (Anthropic)
- **Vector DB**: Pinecone (with in-memory fallback)
- **Language**: Python 3.8+

### Core Components

1. **chunking_strategies.py**
   - 5 chunking strategies with consistent interface
   - Fixed-Size, Recursive, Semantic, LLM-Based, Structure-Based
   - Cost tracking (time, API calls)

2. **rag_pipeline.py**
   - Pinecone integration
   - Embedding and retrieval
   - Answer generation with Gemini

3. **utils.py**
   - PDF parsing and extraction
   - Chunk statistics
   - Export functionality

4. **main.py**
   - Streamlit UI
   - Tab-based workflow
   - Results visualization

## 🚀 Setup & Installation

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Get API Keys

**Gemini API** (required - for embeddings):
1. Go to https://ai.google.dev/
2. Click "Get API Key"
3. Create a new API key
4. Copy and paste in Streamlit sidebar

**Claude API** (required - for LLM):
1. Go to https://console.anthropic.com/
2. Sign up or log in
3. Go to API keys section
4. Create a new API key
5. Copy and paste in Streamlit sidebar

**Pinecone API** (optional, recommended):
1. Go to https://www.pinecone.io/
2. Sign up and create project
3. Get API key from dashboard
4. Paste in Streamlit sidebar

### 3. Run the App
```bash
streamlit run main.py
```

Then open http://localhost:8501 in your browser.

## 📋 Chunking Strategies

### 1. Fixed-Size Chunking
- **Description**: Splits text into fixed-size chunks with configurable overlap
- **Config**: 400 chars/chunk, 50 char overlap
- **Cost**: Low - no API calls, O(n) time
- **Best for**: Baseline comparisons, stable document structure

### 2. Recursive Chunking
- **Description**: Recursively splits on meaningful boundaries (paragraph, sentence)
- **Config**: 400 char target size, hierarchical splitting
- **Cost**: Low - no API calls, O(n) time
- **Best for**: Documents with clear structure (sections, paragraphs)

### 3. Semantic Chunking
- **Description**: Groups sentences by semantic similarity using embeddings
- **Config**: 0.5 similarity threshold, groups similar sentences
- **Cost**: Medium - 1 embedding call per batch
- **Best for**: Topically coherent chunks, complex documents

### 4. LLM-Based Chunking
- **Description**: Uses Gemini to intelligently create self-contained chunks
- **Config**: Follows prompt rules (single idea, 300-600 chars, preserve structure)
- **Cost**: High - 1 LLM call per document
- **Best for**: Highest quality chunks, complex reasoning

### 5. Structure-Based Chunking
- **Description**: Preserves document structure (headings, sections)
- **Config**: Respects section boundaries, includes heading with content
- **Cost**: Low - no API calls
- **Best for**: Documents with clear heading hierarchy

## ⚙️ Configuration

All strategies use the same **fixed configuration** for fair comparison:

```
Embedding Model:  models/embedding-001 (Gemini)
Chat Model:       claude-haiku-5-5-20251001 (Anthropic)
Vector DB:        Pinecone
Top-K:            3 chunks retrieved
Temperature:      0 (deterministic)
```

### Answer Prompt (F6, Fixed)
```
You are answering questions about a single document. Use ONLY the context below. 
If the context does not contain the answer, say "Not found in the retrieved context." 
Quote numbers exactly as written.

Context:
{retrieved_chunks}

Question: {question}

Answer:
```

## 💰 Cost Tracking

For each document and strategy, the tool logs:
- **Chunking Time** (ms)
- **Embedding Calls** (for Semantic & LLM strategies)
- **LLM Calls** (for LLM-Based strategy)

**Example**:
```
Fixed-Size:         0.5ms, 0 calls
Recursive:          2ms, 0 calls
Semantic:           150ms, 1 embedding call
LLM-Based:          5000ms, 1 LLM call
Structure-Based:    8ms, 0 calls
```

## 📊 Workflow

1. **Upload** (Tab 1): Add up to 5 PDFs
2. **Chunk** (Tab 2): Run all 5 strategies on all documents (25 total)
3. **Inspect** (Tab 3): View chunk statistics and content
4. **Compare** (Tab 4): Ask questions, see answers from all strategies
5. **Score** (Tab 4): Rate each answer (0-5)
6. **Export** (Tab 5): Download CSV + 5×5 matrix

## 📤 Export Formats

### CSV Export
Columns:
- Document, Strategy, Question
- Answer, Retrieved_Chunk_1-3, Score_1-3
- Evaluator_Score

### Summary Matrix (5×5)
- **Rows**: Documents (up to 5)
- **Columns**: Strategies (5)
- **Values**: Average evaluation score per strategy/document

## 🔧 Advanced: Improving LLM Chunking Prompt

The LLM chunking prompt (in `chunking_strategies.py`, `LLMChunking.chunk()`) can be improved:

Default:
```
Split the document below into chunks for a retrieval system. Rules:
1. Each chunk must be self-contained: replace pronouns...
2. Keep each chunk to a single idea, 300-600 characters...
[... etc ...]
```

To customize:
1. Edit the `prompt` string in `chunking_strategies.py:LLMChunking.chunk()`
2. Re-run chunking in Tab 2
3. Document changes in your analysis

## ⚠️ Troubleshooting

### "No API Key" Error
- Ensure Gemini API key is pasted in sidebar
- For Pinecone, using in-memory store is a fallback

### "Embedding failed" 
- Check Gemini API quota
- Verify API key is correct
- Large documents may need chunking first

### "LLM-Based chunking error"
- Document may be too long; first 8000 chars are used
- Check Gemini API rate limits
- Try gemini-1.5-pro if flash fails

### Slow Semantic Chunking
- Normal for large documents (1+ embedding call per batch)
- Consider reducing batch size in `rag_pipeline.py`

## 📚 References

- [Pinecone Docs](https://docs.pinecone.io/)
- [Gemini API](https://ai.google.dev/)
- [Claude API Docs](https://docs.anthropic.com/)
- [Streamlit Docs](https://docs.streamlit.io/)
- [RAG Patterns](https://www.oreilly.com/library/view/generative-ai-with/9781098150952/)

## 📝 License

This tool is provided for educational and research purposes.
