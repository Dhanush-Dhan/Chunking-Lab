# ⚡ Quick Start Guide

## 1️⃣ Install Dependencies (1 min)

```bash
cd "/Users/s.dhanush/Chunking Stratagy lab"
pip install -r requirements.txt
```

## 2️⃣ Get API Keys (5 min)

### Gemini API (Required - for embeddings)
1. Go to https://ai.google.dev/
2. Click **"Get API Key"**
3. Create a new API key and copy it
4. Keep it safe - you'll paste it in the app

### Claude API (Required - for LLM)
1. Go to https://console.anthropic.com/
2. Sign up or log in
3. Go to **API keys** section
4. Create a new API key and copy it
5. Keep it safe - you'll paste it in the app

### Pinecone API (Optional but Recommended)
1. Go to https://www.pinecone.io/
2. Sign up for free tier
3. Create a project (e.g., "chunking-lab")
4. Copy API key from dashboard
5. Keep index name (default: "chunking-comparison")

*Note: Without Pinecone, the app uses an in-memory vector store (slower but works)*

## 3️⃣ Run the App (1 min)

```bash
streamlit run main.py
```

Browser opens automatically to http://localhost:8501

## 4️⃣ Use the App (10-15 min for full workflow)

### Tab 1: Upload 📤
1. Upload 1-5 PDF files
2. See file names, page counts, character counts

### Tab 2: Chunk 🔪
1. Click **"Run All Chunking Strategies"**
2. App runs 5 strategies on all documents (25 total)
3. See execution time and chunk statistics for each

### Tab 3: Inspector 🔎
1. Select a document and strategy
2. See chunk statistics
3. Scroll through all chunks

### Tab 4: Compare 🎯
1. Select document
2. Type a question (e.g., "What is the main topic?")
3. Click **"Get Answers from All Strategies"**
4. See 5 columns - one per strategy:
   - Generated answer
   - Top 3 retrieved chunks with scores
5. Rate each answer (0-5 slider)

### Tab 5: Export 📊
1. Click **"Download Results as CSV"**
   - All Q&A, chunks, and scores
2. Click **"Generate Summary Matrix"**
   - 5×5 heatmap: documents × strategies
   - Shows average scores

## 📊 What You'll Learn

**After going through all 5 strategies, you'll see:**
- Which chunking method gives the best RAG answers
- Trade-offs between quality vs. speed vs. cost
- How structure matters for retrieval
- When semantic vs. fixed-size wins

## 🎓 Example Flow

1. **Upload** example PDF
2. **Chunk** with all 5 strategies
3. **Ask questions** like:
   - "What is the summary?"
   - "What are the key points?"
   - "Who is mentioned?"
4. **Score answers** on a scale
5. **Export** and analyze the matrix

## ⚙️ Configuration Summary

| Setting | Value | Reason |
|---------|-------|--------|
| Embedding | Gemini | Same across all strategies |
| Chat Model | Claude Haiku 5.5 | Deterministic (temp=0) |
| Top-K | 3 chunks | Fixed retrieval |
| Temperature | 0 | Reproducible results |
| Vector DB | Pinecone | Scalable (or in-memory) |

✅ Only chunking changes between runs - fair comparison!

## 🆘 Troubleshooting

**"Module not found" error:**
```bash
pip install -r requirements.txt
```

**"API Key invalid":**
- Copy-paste key carefully (no spaces)
- Check key hasn't expired
- Verify you have API access in Google/Pinecone console

**App is slow:**
- Semantic/LLM chunking are slower (by design - API calls)
- In-memory vector store is slower than Pinecone
- Large PDFs take longer

**No results showing:**
- Ensure you completed Tab 2 (Chunking) first
- Check Gemini API key is set
- Try a simpler question

## 📚 Next Steps

1. Try different PDFs
2. Modify chunking params in `chunking_strategies.py`
3. Change the LLM prompt in `config.py`
4. Add more evaluation questions
5. Export and analyze results in spreadsheet

---

**Questions?** Check README.md for detailed docs.
