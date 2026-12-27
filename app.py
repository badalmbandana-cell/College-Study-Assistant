import os
import streamlit as st
import faiss
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
from groq import Groq

st.set_page_config(page_title="College Study Assistant")
st.title("🎓 College Study Assistant")

@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_model()

uploaded_file = st.file_uploader("Upload your PDF", type=["pdf"])

if uploaded_file is not None:
    reader = PdfReader(uploaded_file)
    pages = [
        {"page": i + 1, "text": page.extract_text() or ""}
        for i, page in enumerate(reader.pages)
    ]

    st.success(f"PDF loaded: {len(pages)} pages")

    if st.button("Prepare PDF"):
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=150
        )

        chunks = []
        for page in pages:
            for chunk in splitter.split_text(page["text"]):
                chunks.append({"text": chunk, "page": page["page"]})

        if chunks:
            embeddings = model.encode(
                [chunk["text"] for chunk in chunks],
                normalize_embeddings=True
            ).astype("float32")

            index = faiss.IndexFlatIP(embeddings.shape[1])
            index.add(embeddings)

            st.session_state.chunks = chunks
            st.session_state.index = index
            st.session_state.pdf_bytes = uploaded_file.getvalue()
            st.success("PDF is ready for questions!")
        else:
            st.warning("No readable text found in this PDF.")

    if (
        "index" in st.session_state
        and st.session_state.pdf_bytes == uploaded_file.getvalue()
    ):
        question = st.text_input("Ask a question about your notes")

        if st.button("Get Answer") and question.strip():
            query = model.encode(
                [question], normalize_embeddings=True
            ).astype("float32")

            chunks = st.session_state.chunks
            _, ids = st.session_state.index.search(
                query, min(3, len(chunks))
            )

            context = "\n\n".join(
                f"Page {chunks[i]['page']}: {chunks[i]['text']}"
                for i in ids[0]
            )

            client = Groq(api_key=os.environ["GROQ_API_KEY"])

            response = client.chat.completions.create(
                model="openai/gpt-oss-20b",
                messages=[
                    {
                        "role": "system",
                        "content": "Answer only from the provided notes. If the answer is not in the notes, say so."
                    },
                    {
                        "role": "user",
                        "content": f"Notes:\n{context}\n\nQuestion: {question}"
                    }
                ],
                max_completion_tokens=1000
            )

            st.write(response.choices[0].message.content)

# SUMMARY_SECTION

import json

if (
    uploaded_file is not None
    and "summary_parts" in st.session_state
    and st.session_state.summary_pdf == uploaded_file.getvalue()
):
    st.divider()
    st.subheader("MCQ Quiz Generator")

    if st.button("Generate Quiz"):
        notes = "\n\n".join(
            chunk["text"] for chunk in st.session_state.chunks
        )[:12000]

        try:
            with st.spinner("Generating quiz..."):
                client = Groq(api_key=os.environ["GROQ_API_KEY"])

                response = client.chat.completions.create(
                    model="openai/gpt-oss-20b",
                    messages=[{
                        "role": "user",
                        "content": (
                            "Create 5 MCQs using only the notes below. "
                            "Return a JSON object with a key 'questions' "
                            "containing a list of 5 objects. Each object "
                            "must have 'question', 'options' (a list of "
                            "4 strings), 'correct_answer' (exactly one "
                            "of the options), and 'explanation'.\n\n"
                            + notes
                        )
                    }],
                    response_format={"type": "json_object"},
                    max_completion_tokens=2000
                )

                quiz = json.loads(response.choices[0].message.content)
                st.session_state.quiz = quiz["questions"]
                st.session_state.quiz_pdf = uploaded_file.getvalue()

        except Exception as e:
            st.error(f"Quiz generation failed: {e}")

    if (
        "quiz" in st.session_state
        and st.session_state.quiz_pdf == uploaded_file.getvalue()
    ):
        for i, q in enumerate(st.session_state.quiz, start=1):
            st.write(f"**{i}. {q['question']}**")
            st.write(q["options"])

            with st.expander("Show answer"):
                st.write(q["correct_answer"])
                st.write(q["explanation"])

if (
    uploaded_file is not None
    and "index" in st.session_state
    and "chunks" in st.session_state
    and "pdf_bytes" in st.session_state
    and st.session_state.pdf_bytes == uploaded_file.getvalue()
):
    st.divider()
    st.subheader("Flashcard Generator")

    if st.button("Generate Flashcards"):
        notes = "\n\n".join(chunk["text"] for chunk in st.session_state.chunks)[:12000]

        try:
            with st.spinner("Generating flashcards..."):
                client = Groq(api_key=os.environ["GROQ_API_KEY"])

                response = client.chat.completions.create(
                    model="openai/gpt-oss-20b",
                    messages=[{
                        "role": "user",
                        "content": (
                            "Create 10 flashcards using only these notes. "
                            "Return a JSON object with a key 'cards'. "
                            "Each card must have a 'question' and an 'answer'. "
                            "Keep answers short.\n\n" + notes
                        )
                    }],
                    response_format={"type": "json_object"},
                    max_completion_tokens=2000
                )

                data = json.loads(response.choices[0].message.content)
                st.session_state.flashcards = data["cards"]
                st.session_state.flashcards_pdf = uploaded_file.getvalue()

        except Exception as e:
            st.error(f"Flashcard generation failed: {e}")

    if (
        "flashcards" in st.session_state
        and st.session_state.flashcards_pdf == uploaded_file.getvalue()
    ):

        cards = st.session_state.flashcards

        if cards:
            if "card_index" not in st.session_state:
                st.session_state.card_index = 0

            if st.session_state.card_index >= len(cards):
                st.session_state.card_index = 0

            i = st.session_state.card_index
            card = cards[i]

            st.write(f"Card {i + 1} of {len(cards)}")
            st.markdown(f"**Q: {card['question']}**")

            if st.button("Show Answer"):
                st.info(card["answer"])

            col1, col2 = st.columns(2)

            with col1:
                if st.button("Previous Card"):
                    st.session_state.card_index = (i - 1) % len(cards)
                    st.rerun()

            with col2:
                if st.button("Next Card"):
                    st.session_state.card_index = (i + 1) % len(cards)
                    st.rerun()


if (
    uploaded_file is not None
    and "summary_parts" in st.session_state
    and st.session_state.summary_pdf == uploaded_file.getvalue()
):
    st.divider()
    st.subheader("Download Study Notes")

    summary_text = "\n\n".join(st.session_state.summary_parts)

    st.download_button(
        label="Download Summary",
        data=summary_text,
        file_name="study_summary.txt",
        mime="text/plain"
    )

if (
    uploaded_file is not None
    and "quiz" in st.session_state
    and st.session_state.quiz_pdf == uploaded_file.getvalue()
):
    st.divider()
    st.subheader("Attempt Quiz")

    quiz = st.session_state.quiz

    with st.form("attempt_quiz"):
        answers = []

        for i, q in enumerate(quiz, start=1):
            st.write(f"**{i}. {q['question']}**")

            selected = st.radio(
                "Select an answer",
                q["options"],
                index=None,
                key=f"attempt_{i}"
            )

            answers.append(selected)

        submitted = st.form_submit_button("Submit Quiz")

    if submitted:
        if any(answer is None for answer in answers):
            st.warning("Pehle sabhi questions attempt karo.")
        else:
            score = sum(
                answer == q["correct_answer"]
                for answer, q in zip(answers, quiz)
            )

            st.success(f"Score: {score}/{len(quiz)}")

            for i, (answer, q) in enumerate(zip(answers, quiz), start=1):
                if answer == q["correct_answer"]:
                    st.write(f"Q{i}: Correct")
                else:
                    st.write(f"Q{i}: Incorrect")
                    st.write(f"Correct answer: {q['correct_answer']}")

                st.caption(q["explanation"])

if (
    uploaded_file is not None
    and "index" in st.session_state
    and st.session_state.pdf_bytes == uploaded_file.getvalue()
):
    st.divider()
    st.subheader("📝 Summary Generator")

    pdf_data = uploaded_file.getvalue()

    if st.session_state.get("resume_pdf") != pdf_data:
        st.session_state.resume_pdf = pdf_data
        st.session_state.resume_parts = []

    batches = []
    current = ""

    for chunk in st.session_state.chunks:
        text = chunk["text"]

        if current and len(current) + len(text) > 4000:
            batches.append(current)
            current = ""

        current += "\n\n" + text

    if current:
        batches.append(current)

    total = len(batches)
    completed = len(st.session_state.resume_parts)

    if total > 0:
        progress = st.progress(completed / total)
        status = st.empty()
        status.write(f"Completed: {completed}/{total}")

        if st.button("Generate / Resume Summary"):
            client = Groq(api_key=os.environ["GROQ_API_KEY"])

            try:
                for i in range(completed, total):
                    status.write(f"Processing batch {i+1}/{total}")

                    response = client.chat.completions.create(
                        model="openai/gpt-oss-20b",
                        messages=[{
                            "role": "user",
                            "content": (
                                "Summarize these notes in 4-6 bullet points. "
                                "Include important definitions and concepts.\n\n"
                                + batches[i]
                            )
                        }],
                        max_completion_tokens=400
                    )

                    summary = response.choices[0].message.content or ""

                    # Save immediately after each batch
                    st.session_state.resume_parts.append(summary)

                    progress.progress((i + 1) / total)
                    import time
                    time.sleep(7)

            except Exception as e:
                st.warning(
                    f"Stopped at {len(st.session_state.resume_parts)}/{total}. "
                    "Completed batches are saved in this session."
                )
                st.error(str(e))

        if len(st.session_state.resume_parts) == total:
            st.session_state.summary_parts = st.session_state.resume_parts
            st.session_state.summary_pdf = pdf_data
            st.success("Summary completed!")

if (
    uploaded_file is not None
    and "summary_parts" in st.session_state
    and st.session_state.summary_pdf == uploaded_file.getvalue()
):
    study_pack = "COLLEGE STUDY PACK\n\n"

    study_pack += "1. SUMMARY\n\n"
    study_pack += "\n\n".join(st.session_state.summary_parts)

    if (
        "quiz" in st.session_state
        and st.session_state.quiz_pdf == uploaded_file.getvalue()
    ):
        study_pack += "\n\n2. MCQ QUIZ\n\n"

        for i, q in enumerate(st.session_state.quiz, 1):
            study_pack += f"{i}. {q['question']}\n"

            for option in q["options"]:
                study_pack += f"   - {option}\n"

            study_pack += f"Answer: {q['correct_answer']}\n"
            study_pack += f"Explanation: {q['explanation']}\n\n"

    if (
        "flashcards" in st.session_state
        and st.session_state.flashcards_pdf == uploaded_file.getvalue()
    ):
        study_pack += "\n3. FLASHCARDS\n\n"

        for i, card in enumerate(st.session_state.flashcards, 1):
            study_pack += f"Card {i}\n"
            study_pack += f"Q: {card['question']}\n"
            study_pack += f"A: {card['answer']}\n\n"

    st.divider()
    st.download_button(
        label="Download Study Pack",
        data=study_pack,
        file_name="college_study_pack.txt",
        mime="text/plain"
    )

import hashlib

if (
    uploaded_file is not None
    and "flashcards" in st.session_state
    and st.session_state.flashcards_pdf == uploaded_file.getvalue()
):
    st.divider()
    st.subheader("Flashcard Revision Tracker")

    cards = st.session_state.flashcards
    pdf_id = hashlib.sha256(uploaded_file.getvalue()).hexdigest()

    reviewed = []

    for i, card in enumerate(cards):
        st.write(f"**Card {i + 1}: {card['question']}**")

        with st.expander("Reveal answer"):
            st.write(card["answer"])

        done = st.checkbox(
            "Mujhe ye yaad hai",
            key=f"review_{pdf_id}_{i}"
        )
        reviewed.append(done)

    total = len(cards)
    completed = sum(reviewed)

    if total > 0:
        st.progress(completed / total)
        st.write(f"Revised: {completed}/{total}")

        if completed == total:
            st.success("Saare flashcards revise ho gaye!")

if (
    uploaded_file is not None
    and "index" in st.session_state
    and st.session_state.pdf_bytes == uploaded_file.getvalue()
):
    st.divider()
    st.subheader("Search Notes")

    keyword = st.text_input(
        "Topic or keyword",
        placeholder="Example: Normalization",
        key="notes_search"
    )

    if st.button("Search PDF"):
        if not keyword.strip():
            st.warning("Pehle koi topic enter karo.")
        else:
            matches = []

            for chunk in st.session_state.chunks:
                if keyword.strip().lower() in chunk["text"].lower():
                    matches.append(chunk)

            if matches:
                st.success(f"{len(matches)} matching sections found.")

                for i, chunk in enumerate(matches, start=1):
                    with st.expander(f"Result {i} — Page {chunk['page']}"):
                        import re
                        highlighted = re.sub(
                            re.escape(keyword.strip()),
                            lambda m: f"**{m.group()}**",
                            chunk["text"],
                            flags=re.IGNORECASE
                        )
                        st.markdown(highlighted)
            else:
                st.info("Ye keyword notes mein nahi mila.")
