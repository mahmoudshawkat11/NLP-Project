
import streamlit as st

import faq_bot as fb

st.set_page_config(page_title="AAST FAQ Chatbot", page_icon="🎓")


@st.cache_resource
def load():
    faqs, dev_q, _, dev_oos, _ = fb.load_data()
    index = fb.build_index(faqs, fb.BEST_PIPELINE)
    return faqs, index, fb.tune_threshold(index, dev_q, dev_oos, fb.BEST_PIPELINE)


faqs, index, tuned_thr = load()

st.title("🎓 University FAQ Chatbot")
st.caption("Ask about grading, exams, probation, registration and regulations. "
           "Built from scratch: preprocessing, TF-IDF and cosine similarity.")

with st.sidebar:
    st.header("Settings")
    thr = st.slider("Similarity threshold", 0.0, 0.9, float(tuned_thr), 0.01,
                    help="Below this score the bot says 'I don't know'. Default is tuned on the dev set.")
    st.write(f"Pipeline: `{fb.BEST_PIPELINE}` | FAQs: {len(faqs)}")
    if st.button("Clear chat"):
        st.session_state.history = []

if "history" not in st.session_state:
    st.session_state.history = []

for role, text in st.session_state.history:
    with st.chat_message(role):
        st.markdown(text)

question = st.chat_input("Type your question...")
if question:
    ranked = index.rank(fb.preprocess(question, fb.BEST_PIPELINE))
    score, i = ranked[0]
    if score < thr:
        topics = [faqs[j]["question"] for s, j in ranked[:3] if s > 0]
        reply = "I don't know the answer to that. Try asking about registration, exams or regulations."
        if topics:
            reply += "\n\nClosest topics:\n" + "\n".join(f"- {t}" for t in topics)
    else:
        reply = f"{faqs[i]['answer']}\n\n*Matched:* {faqs[i]['question']} (similarity {score:.2f})"
        if faqs[i].get("source", "").startswith("VERIFY"):
            reply += "\n\n⚠️ Please confirm this with student affairs."
    st.session_state.history += [("user", question), ("assistant", reply)]
    st.rerun()
