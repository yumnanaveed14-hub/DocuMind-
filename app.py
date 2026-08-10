"""
app.py — DocuMind: Intelligent PDF Question Answering System (Streamlit)
"""

import streamlit as st
import fitz  # PyMuPDF
from rag_engine import RAGEngine

st.set_page_config(page_title="DocuMind", page_icon=">", layout="wide")

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* MAIN BACKGROUND */
.stApp {
    background-color: #F8FAFC;
}

/* SIDEBAR */
[data-testid="stSidebar"] {
    background-color: #EFF6FF;
}

/* FILE UPLOADER BOX */
[data-testid="stFileUploader"] {
    background-color: #EADCF8 !important;
    border: 2px dashed #9F7AEA !important;
    border-radius: 12px !important;
    padding: 12px !important;
}

/* DRAG & DROP TEXT */
[data-testid="stFileUploader"] * {
    color: #cdd6f4 !important;
}

/* UPLOAD LIMIT TEXT */
[data-testid="stFileUploaderDropzoneInstructions"] {
    color: #cdd6f4 !important;
    font-weight: 500;
}

/* BROWSE FILE BUTTON */
[data-testid="stBaseButton-secondary"] {
    background-color: #9F7AEA !important;
    color: white !important;
    border-radius: 8px !important;
    border: none !important;
}

/* INNER BLACK DROPZONE FIX */
[data-testid="stFileUploaderDropzone"] {
    background-color: #F3E8FF !important;
    border: 2px dashed #9F7AEA !important;
    border-radius: 14px !important;
    padding: 25px 15px !important;
}

/* TEXT INSIDE DROPZONE */
[data-testid="stFileUploaderDropzone"] * {
    color: #2D1B3D !important;
    font-weight: 500;
}

/* HOVER EFFECT */
[data-testid="stFileUploaderDropzone"]:hover {
    background-color: #E9D8FD !important;
    border-color: #805AD5 !important;
}

/* BROWSE FILE BUTTON */
[data-testid="stFileUploaderDropzone"] button {
    background-color: #9F7AEA !important;
    color: white !important;
    border-radius: 10px !important;
    border: none !important;
    font-weight: 600 !important;
    padding: 8px 18px !important;
}
            
/* SIDEBAR TEXT */
[data-testid="stSidebar"] * {
    color: #2D1B3D !important;
}

/* BUTTONS */
.stButton > button {
    background-color: #9F7AEA !important;
    color: white !important;
    border-radius: 10px !important;
    border: none !important;
    font-weight: 600 !important;
}

/* USER CHAT BUBBLE */
.user-bubble {
    background: #9F7AEA;
    color: white;
    padding: 12px 16px;
    border-radius: 18px 18px 4px 18px;
    margin: 6px 0 6px auto;
    max-width: 75%;
    font-size: 0.93rem;
    line-height: 1.6;
}

/* BOT CHAT BUBBLE */
.bot-bubble {
    background: #F3E8FF;
    color: #2D1B3D;
    padding: 12px 16px;
    border-radius: 18px 18px 18px 4px;
    margin: 6px auto 6px 0;
    max-width: 80%;
    font-size: 0.93rem;
    line-height: 1.6;
    border: 1px solid #D6BCFA;
}

/* LABELS */
.label-user {
    font-size: 0.7rem;
    font-weight: 600;
    color: #6B46C1;
    text-align: right;
}

.label-bot {
    font-size: 0.7rem;
    font-weight: 600;
    color: #553C9A;
}

/* SOURCE BOX */
.source-box {
    background: #F8F0FF;
    border-left: 4px solid #9F7AEA;
    border-radius: 8px;
    padding: 10px 14px;
    margin: 6px 0;
    font-size: 0.85rem;
    color: #2D1B3D;
}

/* WELCOME CARD */
.welcome-card {
    background: #F8F0FF;
    border-radius: 16px;
    padding: 50px 32px;
    text-align: center;
    box-shadow: 0 2px 12px rgba(0,0,0,0.08);
    margin-top: 30px;
    color: #2D1B3D;
}

/* MAIN TEXT */
h1, h2, h3, h4, h5, h6, p, div {
    color: #2D1B3D;
}

</style>
""", unsafe_allow_html=True)

# Session state
if "rag"      not in st.session_state: st.session_state.rag      = None
if "history"  not in st.session_state: st.session_state.history  = []
if "ready"    not in st.session_state: st.session_state.ready    = False
if "pdf_name" not in st.session_state: st.session_state.pdf_name = None

def extract_text_from_pdf(uploaded_file):
    pdf_bytes = uploaded_file.read()
    doc       = fitz.open(stream=pdf_bytes, filetype="pdf")
    text      = "".join(page.get_text() for page in doc)
    doc.close()
    return text.strip()

# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## DocuMind")
    st.markdown("---")

    st.markdown("###  Upload Your PDF")
    st.caption("Upload any PDF — the chatbot answers questions from it.")

    uploaded_pdf = st.file_uploader("Choose a PDF", type=["pdf"], label_visibility="collapsed")

    if uploaded_pdf and uploaded_pdf.name != st.session_state.pdf_name:
        with st.spinner(" Reading PDF and building index..."):
            try:
                text = extract_text_from_pdf(uploaded_pdf)
                if not text.strip():
                    st.error("Could not extract text. PDF may be image-based.")
                else:
                    engine = RAGEngine(chunk_size=200, top_k=3)
                    n      = engine.build_index(text)
                    st.session_state.rag      = engine
                    st.session_state.ready    = True
                    st.session_state.history  = []
                    st.session_state.pdf_name = uploaded_pdf.name
                    st.success(f"✅ Ready! {n} chunks indexed.")
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")

    if st.session_state.ready and st.session_state.rag:
        st.markdown("---")
        st.markdown("### 📊 Stats")
        c1, c2 = st.columns(2)
        c1.metric("Chunks",   st.session_state.rag.num_chunks)
        c2.metric("Messages", len(st.session_state.history))
        st.info(f"📄 **{st.session_state.pdf_name}**")

    if st.session_state.history:
        st.markdown("---")
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.history = []
            st.rerun()

    st.markdown("---")
    st.caption("Built with Groq · FAISS · sentence-transformers · Streamlit")

# ── MAIN AREA ─────────────────────────────────────────────────────────────────
st.markdown("# DocuMind")
st.markdown("Intelligent PDF Question Answering System.")
st.markdown("Upload a PDF → Ask questions → Get answers from your document.")
st.markdown("---")

if not st.session_state.ready:
    st.markdown("""
    <div class="welcome-card">
        <div style="font-size:3.5rem; margin-bottom:16px;">📄</div>
        <h3 style="color:#1e1e2e; margin-bottom:10px;">Upload a PDF to get started</h3>
        <p style="color:#64748b; font-size:0.95rem; max-width:420px; margin:auto;">
            Use the <strong>sidebar on the left</strong> to upload any PDF.<br><br>
            The chatbot will read your document and answer any questions —
            strictly from your PDF content. No outside knowledge used.
        </p>
        <div style="margin-top:28px; padding:16px; background:#f1f5f9;
                    border-radius:10px; display:inline-block; text-align:left;">
            <p style="color:#475569; font-size:0.85rem; margin:0;">
                📌 <strong>Good PDFs to try:</strong><br>
                • Lecture notes or slides exported as PDF<br>
                • A research paper or article<br>
                • A textbook chapter<br>
                • Any document you want to chat with
            </p>
        </div>
    </div>
    """, unsafe_allow_html=True)
else:
    for msg in st.session_state.history:
        if msg["role"] == "user":
            st.markdown(f"""
            <div class="label-user">You</div>
            <div class="user-bubble">{msg["content"]}</div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="label-bot">🤖 Assistant</div>
            <div class="bot-bubble">{msg["content"]}</div>
            """, unsafe_allow_html=True)
            if msg.get("sources"):
                with st.expander(f"📎 View {len(msg['sources'])} source passage(s) from PDF"):
                    for i, src in enumerate(msg["sources"], 1):
                        preview = src[:350] + ("..." if len(src) > 350 else "")
                        st.markdown(f'<div class="source-box"><strong>Passage {i}:</strong><br>{preview}</div>',
                                    unsafe_allow_html=True)

    user_input = st.chat_input(f"Ask anything about '{st.session_state.pdf_name}'...")
    if user_input:
        st.session_state.history.append({"role": "user", "content": user_input})
        with st.spinner("🔍 Searching document and generating answer..."):
            try:
                answer, sources = st.session_state.rag.ask(
                    question=user_input,
                    chat_history=st.session_state.history[:-1]
                )
                st.session_state.history.append({
                    "role": "assistant", "content": answer, "sources": sources
                })
            except Exception as e:
                st.session_state.history.append({
                    "role": "assistant",
                    "content": f"⚠️ Error: {str(e)}",
                    "sources": []
                })
        st.rerun()
