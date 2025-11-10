import os
import streamlit as st
from app.graph import run_query
from app.utils import safe_json
from app.config import QDRANT_PATH

st.set_page_config(page_title="AI RAG + Weather Agent", page_icon="☁️")

st.title("AI RAG + Weather Agent")

with st.sidebar:
    st.header("Status")
    if not os.path.exists(QDRANT_PATH):
        st.warning("Qdrant DB not found. Run ingestion to enable RAG.")
    st.markdown("Use queries like: 'What's the weather in London?' or 'Summarize section X from the PDF'.")
    st.divider()
    st.subheader("History")
    if "history" in st.session_state and st.session_state.history:
        for i, (role, msg) in enumerate(st.session_state.history[-10:], 1):
            st.write(f"{i}. {role}: {msg[:80]}{'…' if len(msg) > 80 else ''}")

if "history" not in st.session_state:
    st.session_state.history = []

user_input = st.chat_input("Ask about weather or your PDFs...")

for role, msg in st.session_state.history:
    with st.chat_message(role):
        st.markdown(msg)

if user_input:
    st.session_state.history.append(("user", user_input))
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            # Provide last up to 5 turns for follow-up disambiguation
            history_ctx = st.session_state.history[-5:]
            res = run_query(user_input, history=history_ctx)
            route = res.get("route")
            meta = res.get("meta", {})
            result = res.get("result")
            
            if route == "weather":
                if isinstance(result, dict) and "error" in result:
                    st.error(result["error"])
                    out = result.get("error")
                else:
                    # Prefer natural language answer if provided
                    answer_text = result.get("answer") if isinstance(result, dict) else None
                    if answer_text:
                        st.markdown(answer_text)
                        details = result.get("weather") if isinstance(result, dict) else None
                        if details:
                            with st.expander("Details (raw weather JSON)"):
                                st.code(safe_json(details), language="json")
                        out = answer_text
                    else:
                        st.success("Weather fetched")
                        out = safe_json(result)
            else:
                ans = result.get("answer", "") if isinstance(result, dict) else str(result)
                st.markdown(ans)
                sources = result.get("sources", []) if isinstance(result, dict) else []
                if sources:
                    with st.expander("Sources"):
                        for s in sources:
                            st.markdown(f"- Score {s.get('score'):.3f}")
                            st.write(s.get("text", "")[:500] + ("..." if len(s.get("text",""))>500 else ""))
            st.session_state.history.append(("assistant", out if route=="weather" else ans))
