import streamlit as st
import os
import json
from io import BytesIO
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from pathlib import Path

from chunking_strategies import (
    FixedSizeChunking, RecursiveChunking, SemanticChunking,
    LLMChunking, StructureBasedChunking
)
from rag_pipeline import RAGPipeline, InMemoryVectorStore
from utils import extract_pdf_info, extract_pdf_structure, calculate_chunk_stats, save_results_to_csv, create_summary_matrix


st.set_page_config(page_title="RAG Chunking Comparison", layout="wide")
st.title("🔍 RAG Chunking Strategies Comparison Lab")

if "initialized" not in st.session_state:
    st.session_state.initialized = True
    st.session_state.uploaded_pdfs = {}
    st.session_state.chunks_data = {}
    st.session_state.rag_results = {}
    st.session_state.vector_store = InMemoryVectorStore()
    st.session_state.settings = {
        "embedding_model": "models/embedding-001",
        "chat_model": "claude-haiku-5-5-20251001",
        "k": 3,
        "temperature": 0
    }


st.sidebar.header("⚙️ Configuration")

with st.sidebar.expander("API Keys", expanded=False):
    gemini_key = st.text_input("Gemini API Key (for embeddings)", type="password", help="Get from https://ai.google.dev/")
    claude_key = st.text_input("Claude API Key (for LLM)", type="password", help="Get from https://console.anthropic.com/")
    pinecone_key = st.text_input("Pinecone API Key (optional)", type="password", help="Get from https://www.pinecone.io/")

    if gemini_key:
        if len(gemini_key) < 10:
            st.warning("⚠️ Gemini key seems too short")
        else:
            st.session_state.gemini_key = gemini_key
    if claude_key:
        if len(claude_key) < 10:
            st.warning("⚠️ Claude key seems too short")
        else:
            st.session_state.claude_key = claude_key
    if pinecone_key:
        st.session_state.pinecone_key = pinecone_key

with st.sidebar.expander("Settings", expanded=False):
    st.session_state.settings["embedding_model"] = st.selectbox(
        "Embedding Model",
        ["models/embedding-001"],
        help="Gemini embedding model"
    )
    st.session_state.settings["chat_model"] = st.selectbox(
        "Chat Model",
        ["claude-haiku-5-5-20251001"],
        help="Claude Haiku 5.5"
    )
    st.session_state.settings["k"] = st.slider("Top-K Chunks", 1, 5, 3)
    st.session_state.settings["temperature"] = st.slider("Temperature", 0.0, 1.0, 0.0)

st.sidebar.markdown("""
---
**Settings Applied:**
- Embedding: Gemini Embedding
- Vector DB: Pinecone (In-Memory Fallback)
- Temperature: 0 (deterministic)
- k: 3 chunks retrieved
""")


tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["📤 Upload", "🔪 Chunking", "🔎 Inspector", "🎯 Compare", "📊 Export"]
)


with tab1:
    st.header("F1: Upload PDFs")

    uploaded_files = st.file_uploader(
        "Upload up to 5 PDF files",
        type="pdf",
        accept_multiple_files=True
    )

    if uploaded_files:
        col1, col2, col3 = st.columns(3)

        for idx, file in enumerate(uploaded_files[:5]):
            if file.name not in st.session_state.uploaded_pdfs:
                try:
                    text, page_count, char_count, pdf_bytes = extract_pdf_info(file)
                    st.session_state.uploaded_pdfs[file.name] = {
                        "text": text,
                        "page_count": page_count,
                        "char_count": char_count,
                        "pdf_bytes": pdf_bytes
                    }
                except Exception as e:
                    st.error(f"Error processing {file.name}: {e}")

        st.markdown("### Uploaded Files")
        for doc_name, doc_data in st.session_state.uploaded_pdfs.items():
            with st.container(border=True):
                col1, col2, col3 = st.columns(3)
                col1.metric("📄 File", doc_name)
                col2.metric("📄 Pages", doc_data["page_count"])
                col3.metric("📝 Characters", f"{doc_data['char_count']:,}")

        if len(st.session_state.uploaded_pdfs) > 0:
            st.success(f"✅ Loaded {len(st.session_state.uploaded_pdfs)} document(s)")


with tab2:
    st.header("F3: Chunk Documents with 5 Strategies")

    if not st.session_state.uploaded_pdfs:
        st.warning("⚠️ Please upload PDFs first")
    else:
        if not hasattr(st.session_state, 'claude_key'):
            st.error("❌ Please provide Claude API Key in sidebar")
        else:
            strategies = [
                FixedSizeChunking(chunk_size=400, overlap=50),
                RecursiveChunking(chunk_size=400),
                SemanticChunking(),
                LLMChunking(claude_api_key=st.session_state.claude_key),
                StructureBasedChunking()
            ]

            if st.button("▶️ Run All Chunking Strategies"):
                with st.spinner("Chunking documents..."):
                    progress_bar = st.progress(0)

                    for doc_idx, (doc_name, doc_data) in enumerate(st.session_state.uploaded_pdfs.items()):
                        text = doc_data["text"]
                        structure = extract_pdf_structure(doc_data["pdf_bytes"])

                        st.session_state.chunks_data[doc_name] = {}

                        for strategy_idx, strategy in enumerate(strategies):
                            chunks, metadata = strategy.chunk(text, structure)

                            stats = calculate_chunk_stats(chunks)

                            st.session_state.chunks_data[doc_name][strategy.name] = {
                                "chunks": chunks,
                                "stats": stats,
                                "metadata": metadata
                            }

                            progress = (doc_idx * len(strategies) + strategy_idx + 1) / (len(st.session_state.uploaded_pdfs) * len(strategies))
                            progress_bar.progress(progress)

                st.success("✅ Chunking complete!")

                st.markdown("### Chunking Results Summary")

                for doc_name, strategies_data in st.session_state.chunks_data.items():
                    st.subheader(doc_name)

                    cols = st.columns(5)
                    for col, (strategy_name, strategy_data) in zip(cols, strategies_data.items()):
                        with col:
                            stats = strategy_data["stats"]
                            with st.container(border=True):
                                st.metric("Strategy", strategy_name, delta=None)
                                st.metric("Chunks", stats["num_chunks"])
                                st.metric("Avg Length", f"{stats['avg_length']}")
                                st.metric("Max Length", f"{stats['max_length']}")
                                st.metric("⏱️ Time", f"{strategy_data['metadata']['time_ms']:.1f}ms")
                                if strategy_data['metadata']['api_calls'] > 0:
                                    st.metric("API Calls", strategy_data['metadata']['api_calls'])


with tab3:
    st.header("F4: Chunk Inspector")

    if not st.session_state.chunks_data:
        st.warning("⚠️ Please run chunking first")
    else:
        col1, col2 = st.columns(2)

        with col1:
            selected_doc = st.selectbox(
                "Select Document",
                list(st.session_state.chunks_data.keys())
            )

        with col2:
            selected_strategy = st.selectbox(
                "Select Strategy",
                list(st.session_state.chunks_data[selected_doc].keys())
            )

        strategy_data = st.session_state.chunks_data[selected_doc][selected_strategy]
        chunks = strategy_data["chunks"]
        stats = strategy_data["stats"]

        st.subheader(f"📊 Statistics: {selected_doc} → {selected_strategy}")

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Chunks", stats["num_chunks"])
        col2.metric("Avg Length", f"{stats['avg_length']} chars")
        col3.metric("Max Length", f"{stats['max_length']} chars")
        col4.metric("Min Length", f"{stats['min_length']} chars")

        st.subheader("📋 Chunks")

        for i, chunk in enumerate(chunks[:50]):
            with st.expander(f"Chunk {i+1} ({len(chunk)} chars)"):
                st.text(chunk)

        if len(chunks) > 50:
            st.info(f"Showing first 50 of {len(chunks)} chunks")


with tab4:
    st.header("F6: Compare Strategies with RAG")

    if not st.session_state.chunks_data:
        st.warning("⚠️ Please run chunking first")
    elif not st.session_state.gemini_key:
        st.error("❌ Please provide Gemini API Key for embeddings in sidebar")
    elif not hasattr(st.session_state, 'claude_key'):
        st.error("❌ Please provide Claude API Key for LLM in sidebar")
    else:
        col1, col2 = st.columns(2)

        with col1:
            selected_doc = st.selectbox(
                "Select Document",
                list(st.session_state.chunks_data.keys()),
                key="compare_doc"
            )

        with col2:
            question = st.text_input("Ask a question about the document")

        if st.button("🔍 Get Answers from All Strategies"):
            if not question:
                st.error("Please enter a question")
            else:
                with st.spinner("🔍 Embedding question..."):
                    import google.generativeai as genai
                    from anthropic import Anthropic
                    import time

                    genai.configure(api_key=st.session_state.gemini_key)
                    claude_client = Anthropic(api_key=st.session_state.claude_key)

                    # Embed question ONCE - reuse for all strategies (with retry)
                    query_emb = None
                    retry_count = 0
                    while query_emb is None and retry_count < 3:
                        try:
                            embedding_response = genai.embed_content(
                                model="models/embedding-001",
                                content=[question],
                                task_type="retrieval_query"
                            )
                            query_emb = embedding_response["embedding"][0]
                        except Exception as e:
                            retry_count += 1
                            st.warning(f"⚠️ Embedding error (attempt {retry_count}/3): {str(e)[:100]}")
                            if retry_count < 3:
                                time.sleep(2 ** retry_count)  # Exponential backoff
                            else:
                                st.error(f"❌ Failed to embed question after 3 retries. Check your Gemini API key.")
                                st.stop()

                    results = {}

                with st.spinner("⏳ Retrieving answers from all strategies..."):
                    for strategy_name, strategy_data in st.session_state.chunks_data[selected_doc].items():
                        chunks = strategy_data["chunks"]

                        try:
                            # In-memory retrieval
                            top_3 = []
                            if len(chunks) > 0:
                                embedding_embeddings = []
                                for i in range(0, len(chunks), 20):  # Larger batches = faster
                                    batch = chunks[i:i+20]
                                    batch_emb = None
                                    retry = 0
                                    while batch_emb is None and retry < 2:
                                        try:
                                            batch_emb = genai.embed_content(
                                                model="models/embedding-001",
                                                content=batch,
                                                task_type="retrieval_document"
                                            )["embedding"]
                                        except Exception as embed_err:
                                            retry += 1
                                            if retry < 2:
                                                time.sleep(1)
                                            else:
                                                raise embed_err
                                    embedding_embeddings.extend(batch_emb)

                                similarities = []
                                for i, chunk_emb in enumerate(embedding_embeddings):
                                    sim = sum(a*b for a, b in zip(query_emb, chunk_emb)) / (sum(a**2 for a in query_emb)**0.5 * sum(b**2 for b in chunk_emb)**0.5 + 1e-8)
                                    similarities.append((i, sim, chunks[i]))

                                top_3 = [(c[2], c[1]) for c in sorted(similarities, key=lambda x: x[1], reverse=True)[:3]]

                            context = "\n\n".join([c[0] for c in top_3])

                            answer_prompt = f"""You are answering questions about a single document. Use ONLY the context below. If the context does not contain the answer, say "Not found in the retrieved context." Quote numbers exactly as written.

Context:
{context}

Question: {question}

Answer:"""

                            response = claude_client.messages.create(
                                model=st.session_state.settings["chat_model"],
                                max_tokens=1024,
                                temperature=0,
                                messages=[
                                    {"role": "user", "content": answer_prompt}
                                ]
                            )

                            results[strategy_name] = {
                                "answer": response.content[0].text,
                                "chunks": [c[0][:100] for c in top_3],
                                "scores": [f"{c[1]:.3f}" for c in top_3]
                            }
                        except Exception as e:
                            results[strategy_name] = {
                                "answer": f"Error: {e}",
                                "chunks": [],
                                "scores": []
                            }

                st.session_state.rag_results[selected_doc] = st.session_state.rag_results.get(selected_doc, {})
                st.session_state.rag_results[selected_doc][question] = results

                cols = st.columns(5)
                strategies = ["Fixed-Size", "Recursive", "Semantic", "LLM-Based", "Structure-Based"]

                for col, strategy in zip(cols, strategies):
                    with col:
                        with st.container(border=True):
                            st.subheader(strategy)

                            if strategy in results:
                                result = results[strategy]
                                st.markdown("**Answer:**")
                                st.write(result["answer"][:300] + "..." if len(result["answer"]) > 300 else result["answer"])

                                st.markdown("**Top 3 Chunks:**")
                                for i, (chunk, score) in enumerate(zip(result["chunks"], result["scores"])):
                                    st.markdown(f"**{i+1}. (Score: {score})**")
                                    st.text(chunk)

                                score = st.slider(
                                    "Rate this answer",
                                    0, 5, 3,
                                    key=f"{strategy}_{selected_doc}_{question}"
                                )
                                st.session_state.rag_results[selected_doc][question][strategy]["eval_score"] = score


with tab5:
    st.header("F8: Export Results")

    if not st.session_state.rag_results:
        st.warning("⚠️ No comparison results to export yet")
    else:
        col1, col2 = st.columns(2)

        with col1:
            if st.button("📥 Download Results as CSV"):
                csv_path = "/tmp/rag_comparison_results.csv"
                save_results_to_csv(st.session_state.rag_results, csv_path)

                with open(csv_path, "rb") as f:
                    st.download_button(
                        label="📊 results.csv",
                        data=f,
                        file_name="rag_comparison_results.csv",
                        mime="text/csv"
                    )

        with col2:
            if st.button("📊 Generate Summary Matrix"):
                summary = create_summary_matrix(st.session_state.rag_results)

                df = pd.DataFrame(
                    summary["matrix"],
                    index=summary["documents"],
                    columns=summary["strategies"]
                )

                st.markdown("### 5×5 Comparison Matrix (Average Scores)")
                st.dataframe(df, use_container_width=True)

                fig = go.Figure(data=go.Heatmap(
                    z=summary["matrix"],
                    x=summary["strategies"],
                    y=summary["documents"],
                    colorscale="RdYlGn"
                ))
                fig.update_layout(title="Strategy Performance Heatmap")
                st.plotly_chart(fig, use_container_width=True)

        st.markdown("---")
        st.subheader("📋 All Results")

        for doc_name, doc_results in st.session_state.rag_results.items():
            with st.expander(f"📄 {doc_name}"):
                for question, strategy_results in doc_results.items():
                    st.markdown(f"**Q: {question}**")

                    result_df = []
                    for strategy, result in strategy_results.items():
                        result_df.append({
                            "Strategy": strategy,
                            "Answer": result.get("answer", "")[:100],
                            "Score": result.get("eval_score", "-")
                        })

                    st.dataframe(pd.DataFrame(result_df), use_container_width=True)


st.markdown("""
---
### 📖 About This Lab

This tool compares 5 chunking strategies for RAG systems:
1. **Fixed-Size**: Simple fixed chunks with overlap
2. **Recursive**: Respects document structure
3. **Semantic**: Uses embeddings to group similar sentences
4. **LLM-Based**: Uses Gemini to intelligently chunk
5. **Structure-Based**: Preserves headings and sections

**Configuration:**
- Embedding: Gemini Embedding (models/embedding-001)
- Chat: Gemini 1.5 Flash
- Vector DB: Pinecone (In-Memory fallback)
- k: 3 chunks retrieved
- Temperature: 0 (deterministic)
""")
