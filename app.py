import streamlit as st
from dotenv import load_dotenv
load_dotenv()

from utils.audio_processor import process_input
from core.transcriber import transcribe_all
from core.summarize import summarize, generate_title
from core.extractor import extract_action_items, extract_key_decisions, extract_questions
from core.rag_engine import build_rag_chain, ask_question
import os

WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")

st.set_page_config(page_title="AI Video Assistant", page_icon="🎬", layout="wide")


def run_pipeline(source: str, language: str = "english") -> dict:
    status = st.status("Starting AI Video Assistant...", expanded=True)

    status.write("📥 Processing input source...")
    chunks = process_input(source)

    status.write("🎙️ Transcribing audio...")
    transcript = transcribe_all(chunks, translate=(language.lower() != "english"))

    status.write("✍️ Generating title...")
    title = generate_title(transcript)

    status.write("📋 Summarizing content...")
    summary = summarize(transcript)

    status.write("✅ Extracting action items...")
    action_items = extract_action_items(transcript)

    status.write("🔑 Extracting key decisions...")
    decisions = extract_key_decisions(transcript)

    status.write("❓ Extracting open questions...")
    questions = extract_questions(transcript)

    status.write("🔗 Building RAG chain...")
    rag_chain = build_rag_chain(transcript)

    status.update(label="Done!", state="complete", expanded=False)

    return {
        "transcript": transcript,
        "title": title,
        "summary": summary,
        "action_items": action_items,
        "key_decisions": decisions,
        "open_questions": questions,
        "rag_chain": rag_chain,
    }


def init_session_state():
    defaults = {
        "result": None,
        "chat_history": [],
        "processed_source": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_session_state()

with st.sidebar:
    st.title("🎬 AI Video Assistant")
    st.caption(f"Whisper model: `{WHISPER_MODEL}`")
    st.divider()

    source = st.text_input(
        "YouTube URL or local file path",
        placeholder="https://youtube.com/watch?v=... or /path/to/file.mp4",
    )
    language = st.selectbox("Language", ["english", "hinglish"])

    process_clicked = st.button("🚀 Process", type="primary", use_container_width=True)

    if st.session_state.result is not None:
        st.divider()
        if st.button("🔄 Reset", use_container_width=True):
            st.session_state.result = None
            st.session_state.chat_history = []
            st.session_state.processed_source = None
            st.rerun()

if process_clicked:
    if not source.strip():
        st.sidebar.error("Please enter a YouTube URL or file path.")
    else:
        try:
            with st.spinner("Running pipeline, this may take a while..."):
                result = run_pipeline(source.strip(), language)
            st.session_state.result = result
            st.session_state.processed_source = source.strip()
            st.session_state.chat_history = []
            st.rerun()
        except Exception as e:
            st.error(f"Pipeline failed: {e}")

result = st.session_state.result

if result is None:
    st.info("👈 Enter a YouTube URL or local file path in the sidebar and click **Process** to get started.")
else:
    st.header(f"📌 {result['title']}")
    st.caption(f"Source: `{st.session_state.processed_source}`")

    tab_summary, tab_items, tab_transcript, tab_chat = st.tabs(
        ["📋 Summary & Insights", "✅ Action Items", "📝 Transcript", "💬 Chat"]
    )

    with tab_summary:
        st.subheader("Summary")
        st.write(result["summary"])

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("🔑 Key Decisions")
            st.write(result["key_decisions"])
        with col2:
            st.subheader("❓ Open Questions")
            st.write(result["open_questions"])

    with tab_items:
        st.subheader("Action Items")
        st.write(result["action_items"])

    with tab_transcript:
        st.subheader("Full Transcript")
        st.text_area("Transcript", result["transcript"], height=500, label_visibility="collapsed")
        st.download_button(
            "⬇️ Download Transcript",
            result["transcript"],
            file_name="transcript.txt",
            mime="text/plain",
        )

    with tab_chat:
        st.subheader("Chat with your meeting")

        for role, msg in st.session_state.chat_history:
            with st.chat_message(role):
                st.write(msg)

        question = st.chat_input("Ask something about this meeting...")
        if question:
            st.session_state.chat_history.append(("user", question))
            with st.chat_message("user"):
                st.write(question)

            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    answer = ask_question(result["rag_chain"], question)
                st.write(answer)
            st.session_state.chat_history.append(("assistant", answer))