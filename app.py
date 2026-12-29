"""Run with streamlit run app.py."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import streamlit as st
from dotenv import load_dotenv
from langgraph.types import Command

from src.rag import Config, live_graph, load_pdf


def reset_document():
    for key in ("pages", "graph", "pending", "messages"):
        st.session_state.pop(key, None)


def read_upload(upload):
    with TemporaryDirectory() as folder:
        path = Path(folder) / "document.pdf"
        path.write_bytes(upload.getbuffer())
        return load_pdf(path)


def ask_pdf(question):
    if "graph" not in state:
        state.graph = live_graph(Config(), pages=state.pages)

    # نفس الرقم بيربط السؤال بقرار المستخدم لو احتجنا بحث على الويب.
    config = {"configurable": {"thread_id": str(uuid4())}}
    result = state.graph.invoke({"question": question}, config)
    if result.get("__interrupt__"):
        state.pending = {"question": question, "config": config}
    else:
        save_answer(question, result)


def resume_question(approved):
    pending = state.pending
    result = state.graph.invoke(Command(resume=approved), pending["config"])
    if not approved:
        result["answer"] = "الإجابة مش موجودة في الملف."
    elif not result["sources"]:
        result["answer"] = "ما قدرتش أوصل لإجابة موثّقة من الويب."
    save_answer(pending["question"], result)
    del state.pending


def save_answer(question, result):
    state.messages.append({
        "question": question,
        "answer": result["answer"],
        "origin": result["origin"],
        "sources": result["sources"],
    })


st.set_page_config(page_title="ConsentRAG | اسأل ملفك", page_icon="📄")
load_dotenv()
state = st.session_state
st.caption("ConsentRAG")
st.title("اسأل ملفك")
upload = st.file_uploader("ارفع ملف PDF نصّي أو مصوّر", type=["pdf"], on_change=reset_document)
if upload is None:
    st.stop()

if "pages" not in state:
    try:
        with st.spinner("باقرأ الملف وبستخرج النص…"):
            state.pages = read_upload(upload)
    except ValueError as exc:
        if "OCR" in str(exc):
            st.error("تعذّرت قراءة الصور. راجع ملفات اللغة في قسم OCR في README.")
        else:
            st.error("تعذّرت قراءة النص. جرّب ملف PDF واضح، فيه محتوى ومفتوح من غير كلمة سر.")
        st.stop()
    state.messages = []

with st.expander(f"معاينة النص المستخرج · عدد الصفحات المقروءة {len(state.pages)}"):
    st.text(state.pages[0]["text"][:1200])
st.caption("عند السؤال، بيتم إرسال النص لخدمات Google للفهرسة والإجابة. البحث على الويب محتاج موافقتك لكل سؤال.")

for message in state.messages:
    with st.chat_message("user"):
        st.text(message["question"])
    with st.chat_message("assistant"):
        st.markdown(message["answer"])
        if message["origin"] == "PDF":
            st.caption("من الملف · " + "، ".join(message["sources"]))
        elif message["origin"] == "web":
            st.caption("مصادر الويب")
            for link in message["sources"]:
                st.write(link)

# إمّا نكمّل سؤال مستني الموافقة، أو نستقبل سؤال جديد.
try:
    if "pending" in state:
        with st.chat_message("user"):
            st.text(state.pending["question"])
        st.info("الملف مفيهوش معلومات كفاية. تسمح بإرسال السؤال للبحث على الويب؟")
        yes, no = st.columns(2)
        approved = yes.button("ابحث على الويب", type="primary", width="stretch")
        declined = no.button("اكتفي بالملف", width="stretch")
        if not approved and not declined:
            st.stop()
        if approved and not os.getenv("TAVILY_API_KEY"):
            st.error("أضف TAVILY_API_KEY في ملف .env لتفعيل البحث.")
            st.stop()
        with st.spinner("بجهّز الإجابة…"):
            resume_question(approved)
    else:
        question = st.chat_input("اكتب سؤالك عن الملف")
        if not question or not question.strip():
            st.stop()
        if not os.getenv("GOOGLE_API_KEY"):
            st.error("أضف GOOGLE_API_KEY في ملف .env لتفعيل الأسئلة.")
            st.stop()
        with st.spinner("بجهّز الإجابة…"):
            ask_pdf(question.strip())
except Exception:
    st.error("تعذّر تجهيز الإجابة. راجع اتصال الإنترنت ومفاتيح الخدمة وإعدادات الموديل، وجرّب تاني.")
else:
    st.rerun()
