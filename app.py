
import streamlit as st
import pymupdf
import pytesseract
import shutil
from PIL import Image
from dotenv import load_dotenv
from google import genai

import io
import os
import re
import json
import time
import hashlib

# =========================================================
# 1. APPLICATION CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="AI PDF Study Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 AI PDF Study Assistant")

st.write(
    "Upload your study PDF, understand difficult concepts, "
    "ask questions, practice MCQs, and take optional mock tests."
)


# =========================================================
# 2. GEMINI CONFIGURATION
# =========================================================

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if api_key:
    client = genai.Client(api_key=api_key)
else:
    client = None

MODEL_NAME = "gemini-3.5-flash-lite"


# =========================================================
# 3. TESSERACT OCR CONFIGURATION
# =========================================================

tesseract_path = shutil.which("tesseract")

if tesseract_path:
    pytesseract.pytesseract.tesseract_cmd = tesseract_path
elif os.name == "nt":
    windows_tesseract_path = (
        r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    )

    if os.path.exists(windows_tesseract_path):
        pytesseract.pytesseract.tesseract_cmd = windows_tesseract_path
    else:
        raise FileNotFoundError("Tesseract OCR is not installed.")
else:
    raise FileNotFoundError("Tesseract OCR is not installed.")


# =========================================================
# 4. SESSION STATE INITIALIZATION
# =========================================================

def initialize_state():

    defaults = {
        "file_id": None,
        "pages": [],
        "summary": None,
        "pdf_answer": None,
        "last_question": None,
        "generated_mcqs": [],
        "mcq_pdf_id": None,
        "test_results": []
    }

    for key, value in defaults.items():

        if key not in st.session_state:
            st.session_state[key] = value


initialize_state()


# =========================================================
# 5. PDF TEXT EXTRACTION
# =========================================================

def extract_pdf_text(file_bytes):

    document = pymupdf.open(
        stream=file_bytes,
        filetype="pdf"
    )

    pages = []

    progress = st.progress(0)
    status = st.empty()

    total_pages = len(document)

    for page_number, page in enumerate(
        document,
        start=1
    ):

        status.write(
            f"Processing page {page_number} of {total_pages}..."
        )

        page_text = page.get_text(
            "text",
            sort=True
        )

        # OCR for scanned or image-based pages
        if len(page_text.strip()) < 150:

            pix = page.get_pixmap(
                matrix=pymupdf.Matrix(2, 2)
            )

            image = Image.open(
                io.BytesIO(pix.tobytes("png"))
            )

            try:

                page_text = pytesseract.image_to_string(
                    image,
                    lang="eng",
                    timeout=30
                )

            except Exception as error:

                st.warning(
                    f"OCR failed on page {page_number}: {error}"
                )

                page_text = ""

        pages.append({
            "page": page_number,
            "text": page_text
        })

        progress.progress(
            page_number / total_pages
        )

    document.close()

    status.success("PDF processing completed!")

    return pages


# =========================================================
# 6. GEMINI API FUNCTION WITH RETRIES
# =========================================================

def ask_gemini(prompt):

    if client is None:

        return (
            "Gemini API key not found. "
            "Please check your .env file."
        )

    for attempt in range(3):

        try:

            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=prompt
            )

            if response.text:
                return response.text

            return "Gemini did not return a response."

        except Exception as error:

            error_message = str(error)

            retryable = any(
                code in error_message
                for code in ["429", "500", "503"]
            )

            if retryable and attempt < 2:

                time.sleep(2 ** (attempt + 1))

            else:

                return (
                    f"Gemini error: {type(error).__name__}: "
                    f"{error}"
                )

    return "Unable to generate a response."


# =========================================================
# 7. CREATE PDF TEXT BATCHES
# =========================================================

def create_batches(pages, batch_size=3):

    batches = []

    for start in range(
        0,
        len(pages),
        batch_size
    ):

        batch = pages[start:start + batch_size]

        batch_text = "\n\n".join(
            f"PDF PAGE {item['page']}:\n{item['text']}"
            for item in batch
        )

        if batch_text.strip():
            batches.append(batch_text)

    return batches


# =========================================================
# 8. PDF SUMMARIZER
# =========================================================

def generate_summary(pages):

    batches = create_batches(
        pages,
        batch_size=3
    )

    if not batches:

        return "No readable content was extracted from the PDF."

    summaries = []

    progress = st.progress(0)
    status = st.empty()

    for index, batch in enumerate(batches):

        status.write(
            f"Preparing detailed notes: "
            f"Section {index + 1} of {len(batches)}..."
        )

        prompt = f"""
You are an expert university professor and study assistant.

Prepare detailed and comprehensive university study notes
from the following PDF content.

INSTRUCTIONS:

1. Cover all topics and subtopics in the supplied content.
2. Preserve the original headings and terminology.
3. Explain concepts in simple and understandable English.
4. Include important definitions.
5. Explain algorithms step by step wherever present.
6. Include formulas and pseudocode wherever available.
7. Explain examples and diagrams using available information.
8. Include advantages and disadvantages wherever mentioned.
9. Include comparisons and classifications wherever present.
10. Explain difficult concepts in more detail.
11. Do not skip important points.
12. Do not invent PDF content.
13. Use headings, subheadings, tables and bullet points.
14. Make the notes useful for university examinations.
15. End with a checklist of topics covered.

The notes should be comprehensive, not just a short summary.

PDF CONTENT:

{batch}
"""

        result = ask_gemini(prompt)

        summaries.append(
            f"## Section {index + 1}\n\n{result}"
        )

        progress.progress(
            (index + 1) / len(batches)
        )

    status.success("Study notes generated!")

    return "\n\n---\n\n".join(summaries)


# =========================================================
# 9. FIND RELEVANT PDF PAGES
# =========================================================

def find_relevant_pages(
    pages,
    question,
    limit=12
):

    stop_words = {
        "what", "why", "how", "the", "is", "are",
        "a", "an", "of", "in", "on", "to", "for",
        "and", "explain", "describe", "discuss",
        "with", "about", "from", "this", "that"
    }

    question_words = set(
        re.findall(
            r"[a-zA-Z0-9]+",
            question.lower()
        )
    ) - stop_words

    if not question_words:
        return pages[:limit]

    scored_pages = []

    for item in pages:

        page_words = set(
            re.findall(
                r"[a-zA-Z0-9]+",
                item["text"].lower()
            )
        )

        score = sum(
            1 for word in question_words
            if word in page_words
        )

        scored_pages.append(
            (score, item)
        )

    scored_pages.sort(
        key=lambda item: item[0],
        reverse=True
    )

    relevant_pages = [
        item
        for score, item in scored_pages[:limit]
        if score > 0
    ]

    return relevant_pages


# =========================================================
# 10. DETAILED PDF QUESTION ANSWERING
# =========================================================

def answer_pdf_question(pages, question):

    relevant_pages = find_relevant_pages(
        pages,
        question,
        limit=12
    )

    if not relevant_pages:

        context = (
            "No matching PDF pages were found for this question."
        )

    else:

        context = "\n\n".join(
            f"PDF PAGE {item['page']}:\n{item['text']}"
            for item in relevant_pages
        )

    prompt = f"""
You are an experienced university professor,
subject expert and personal study tutor.

Your responsibility is to help students understand
academic concepts clearly and completely.

STUDENT'S QUESTION:

{question}

UPLOADED PDF INFORMATION:

{context}

SOURCE RULES:

1. Use the uploaded PDF as the primary study source.
2. Preserve its terminology, definitions and important concepts.
3. You may supplement the PDF using accurate, established
   general knowledge when it improves understanding.
4. Clearly distinguish PDF-based information from
   additional explanations.
5. Do not pretend that outside information came from the PDF.
6. Do not invent statistics, references or citations.
7. If the PDF does not discuss the question, clearly mention
   that the explanation is based on general knowledge.

ANSWER STRUCTURE:

1. INTRODUCTION
   Introduce the topic and explain its meaning.

2. DEFINITION
   Give a clear and technically correct definition.

3. DETAILED EXPLANATION
   Explain every important part step by step.
   Break difficult concepts into smaller sections.
   Define technical terminology.

4. WHY IS IT IMPORTANT?
   Explain the purpose and importance of the concept.

5. WORKING OR PROCESS
   Explain how it works.
   Include algorithms, formulas, steps or pseudocode
   wherever appropriate.

6. EXAMPLES
   Provide at least two relevant examples whenever possible:
   - A simple educational example.
   - A practical or real-world example.

   Explain the examples step by step.

7. REAL-WORLD APPLICATIONS
   Explain where the concept is used in real life
   and in computer science.

8. ADVANTAGES AND LIMITATIONS
   Include these when relevant.

9. COMPARISON
   Compare related concepts when useful.

10. IMPORTANT EXAMINATION POINTS
    Highlight important definitions, formulas and facts.

11. CONCLUSION
    Provide a clear concluding explanation.

QUALITY REQUIREMENTS:

- Give a detailed and comprehensive answer.
- Do not give unnecessarily short explanations.
- Avoid repeating the same points.
- Use simple English without losing technical accuracy.
- Use headings, bullet points and numbered steps.
- Include relevant examples, not unrelated examples.
- Explain technical terms clearly.
- Do not force irrelevant sections into the answer.

The answer should help a university student understand
the concept, write an examination answer and apply
the concept in practical situations.

Now answer the student's question.
"""

    return ask_gemini(prompt)


# =========================================================
# 11. GENERATE MCQS IN STRUCTURED JSON FORMAT
# =========================================================

def generate_mcq_batch(
    batch_text,
    number_of_questions,
    starting_number
):

    prompt = f"""
You are an expert university examiner.

Generate exactly {number_of_questions} MCQs
based only on the supplied PDF content.

Each question must have:

- One clear question.
- Exactly four options.
- Exactly one correct option.
- One explanation for the correct answer.

Use a mixture of:
- Conceptual questions.
- Definition-based questions.
- Application-based questions.
- Understanding-based questions.

Avoid duplicate questions.

Return ONLY valid JSON.
Do not use Markdown code fences.

Use this exact JSON structure:

{{
  "questions": [
    {{
      "question": "Question text",
      "options": {{
        "A": "Option A",
        "B": "Option B",
        "C": "Option C",
        "D": "Option D"
      }},
      "correct_answer": "A",
      "explanation": "Explanation of the correct answer"
    }}
  ]
}}

PDF CONTENT:

{batch_text}
"""

    response_text = ask_gemini(prompt)

    if response_text.startswith("Gemini error:"):
        raise ValueError(response_text)

    # Remove possible Markdown code fences
    response_text = re.sub(
        r"^```(?:json)?\s*",
        "",
        response_text.strip(),
        flags=re.IGNORECASE
    )

    response_text = re.sub(
        r"\s*```$",
        "",
        response_text
    )

    # Extract JSON if extra text is returned
    start = response_text.find("{")
    end = response_text.rfind("}")

    if start == -1 or end == -1:
        raise ValueError(
            "Gemini did not return valid JSON."
        )

    data = json.loads(
        response_text[start:end + 1]
    )

    questions = data.get("questions", [])

    if len(questions) != number_of_questions:
        raise ValueError(
            "The generated question count was incorrect. "
            "Please try again."
        )

    validated_questions = []

    for question in questions:

        options = question.get("options", {})

        if not isinstance(options, dict):
            raise ValueError("Invalid MCQ options format.")

        if set(options.keys()) != {"A", "B", "C", "D"}:
            raise ValueError(
                "Each question must contain options A, B, C and D."
            )

        correct_answer = question.get("correct_answer")

        if correct_answer not in ["A", "B", "C", "D"]:
            raise ValueError(
                "An MCQ has an invalid correct answer."
            )

        question_text = question.get("question", "").strip()
        explanation = question.get("explanation", "").strip()

        if not question_text or not explanation:
            raise ValueError(
                "An MCQ is missing its question or explanation."
            )

        if any(
            not str(options[key]).strip()
            for key in ["A", "B", "C", "D"]
        ):
            raise ValueError(
                "An MCQ contains an empty option."
            )

        validated_questions.append({
            "question": question_text,
            "options": options,
            "correct_answer": correct_answer,
            "explanation": explanation
        })

    return validated_questions


# =========================================================
# 12. GENERATE REQUESTED NUMBER OF MCQS
# =========================================================

def generate_mcqs(pages, number_of_questions):

    batches = create_batches(
        pages,
        batch_size=5
    )

    if not batches:
        raise ValueError(
            "No readable content was extracted from the PDF."
        )

    batch_count = len(batches)

    # Distribute questions across batches
    question_counts = [
        number_of_questions // batch_count
        for _ in batches
    ]

    for index in range(
        number_of_questions % batch_count
    ):
        question_counts[index] += 1

    all_questions = []

    progress = st.progress(0)
    status = st.empty()

    for index, batch in enumerate(batches):

        required = question_counts[index]

        if required == 0:
            continue

        status.write(
            f"Generating questions: "
            f"{len(all_questions) + 1} "
            f"to {len(all_questions) + required}"
        )

        generated = generate_mcq_batch(
            batch,
            required,
            len(all_questions) + 1
        )

        all_questions.extend(generated)

        progress.progress(
            (index + 1) / len(batches)
        )

    status.success("MCQs generated successfully!")

    return all_questions


# =========================================================
# 13. DISPLAY A GENERATED MCQ
# =========================================================

def display_mcq(question, index, show_answer=False):

    st.markdown(
        f"**Question {index + 1}. {question['question']}**"
    )

    for option_key in ["A", "B", "C", "D"]:

        st.write(
            f"**{option_key}.** "
            f"{question['options'][option_key]}"
        )

    if show_answer:

        st.success(
            f"Correct Answer: "
            f"{question['correct_answer']}. "
            f"{question['options'][question['correct_answer']]}"
        )

        st.info(
            f"Explanation: {question['explanation']}"
        )


# =========================================================
# 14. PDF UPLOAD AND PROCESSING
# =========================================================

uploaded_file = st.file_uploader(
    "📄 Upload your study PDF",
    type=["pdf"]
)

if uploaded_file is not None:

    file_bytes = uploaded_file.getvalue()

    file_id = hashlib.sha256(
        file_bytes
    ).hexdigest()

    # Process only a newly uploaded PDF
    if st.session_state.file_id != file_id:

        st.session_state.file_id = file_id

        st.session_state.summary = None
        st.session_state.pdf_answer = None
        st.session_state.last_question = None
        st.session_state.generated_mcqs = []
        st.session_state.mcq_pdf_id = None
        st.session_state.test_results = []

        with st.spinner("Extracting PDF content..."):

            st.session_state.pages = extract_pdf_text(
                file_bytes
            )

    pages = st.session_state.pages

    pdf_text = "\n\n".join(
        f"PAGE {item['page']}:\n{item['text']}"
        for item in pages
    )

    st.success(
        f"PDF uploaded successfully! "
        f"Total pages: {len(pages)}"
    )

    with st.expander("View extracted PDF content"):

        st.text_area(
            "Extracted PDF text",
            pdf_text,
            height=300
        )


    # =====================================================
    # 15. SELECT A FEATURE
    # =====================================================

    st.divider()

    st.subheader("🎯 What would you like to do?")

    feature = st.radio(
        "Choose your learning option:",
        [
            "📝 Understand Concepts",
            "💬 Ask Questions",
            "📚 Practice MCQs",
            "📝 Take Mock Test",
            "📊 View Progress"
        ],
        horizontal=True
    )


    # =====================================================
    # 16. UNDERSTAND CONCEPTS
    # =====================================================

    if feature == "📝 Understand Concepts":

        st.subheader("📝 PDF Summarizer")

        st.write(
            "Generate detailed, topic-wise study notes "
            "from your uploaded PDF."
        )

        if st.button(
            "Generate Study Notes",
            type="primary"
        ):

            if client is None:

                st.error("Gemini API key is missing.")

            elif not pdf_text.strip():

                st.error(
                    "No readable text was extracted from the PDF."
                )

            else:

                with st.spinner(
                    "Preparing detailed study notes..."
                ):

                    st.session_state.summary = generate_summary(
                        pages
                    )

        if st.session_state.summary:

            st.divider()

            st.subheader("📖 Your Study Notes")

            st.markdown(
                st.session_state.summary
            )

            st.download_button(
                "Download Study Notes",
                data=st.session_state.summary,
                file_name="PDF_Study_Notes.md",
                mime="text/markdown"
            )


    # =====================================================
    # 17. ASK QUESTIONS
    # =====================================================

    elif feature == "💬 Ask Questions":

        st.subheader("💬 Ask Questions About Your PDF")

        st.write(
            "Enter your own question and receive a detailed "
            "explanation with relevant examples."
        )

        with st.form("question_form"):

            user_question = st.text_area(
                "Enter your question:",
                placeholder=(
                    "Explain the concept of algorithm "
                    "analysis in detail."
                ),
                height=120
            )

            submitted = st.form_submit_button(
                "Get Detailed Answer",
                type="primary"
            )

        if submitted:

            if not user_question.strip():

                st.warning("Please enter a question.")

            elif client is None:

                st.error("Gemini API key is missing.")

            else:

                with st.spinner(
                    "Preparing your detailed answer..."
                ):

                    answer = answer_pdf_question(
                        pages,
                        user_question
                    )

                    st.session_state.pdf_answer = answer
                    st.session_state.last_question = user_question

        if st.session_state.pdf_answer:

            st.divider()

            st.markdown(
                f"**Your question:** "
                f"{st.session_state.last_question}"
            )

            st.subheader("📖 Detailed Answer")

            st.markdown(
                st.session_state.pdf_answer
            )

            st.download_button(
                "Download Answer",
                data=st.session_state.pdf_answer,
                file_name="PDF_Question_Answer.md",
                mime="text/markdown"
            )


    # =====================================================
    # 18. PRACTICE MCQS
    # =====================================================

    elif feature == "📚 Practice MCQs":

        st.subheader("📚 Practice MCQs")

        st.write(
            "Generate practice questions from your PDF "
            "and check the correct answers with explanations."
        )

        number_of_questions = st.number_input(
            "Number of MCQs:",
            min_value=1,
            max_value=30,
            value=10,
            step=1,
            key="practice_mcq_count"
        )

        if st.button(
            "Generate Practice MCQs",
            type="primary"
        ):

            if client is None:

                st.error("Gemini API key is missing.")

            elif not pdf_text.strip():

                st.error("No readable PDF content is available.")

            else:

                try:

                    with st.spinner(
                        "Generating practice questions..."
                    ):

                        generated = generate_mcqs(
                            pages,
                            int(number_of_questions)
                        )

                        st.session_state.generated_mcqs = generated
                        st.session_state.mcq_pdf_id = file_id

                except Exception as error:

                    st.error(
                        f"Could not generate MCQs: {error}"
                    )

        if (
            st.session_state.generated_mcqs
            and st.session_state.mcq_pdf_id == file_id
        ):

            st.divider()

            st.subheader("Your Practice Questions")

            for index, question in enumerate(
                st.session_state.generated_mcqs
            ):

                with st.expander(
                    f"Question {index + 1}",
                    expanded=True
                ):

                    display_mcq(
                        question,
                        index,
                        show_answer=True
                    )

            download_text = json.dumps(
                st.session_state.generated_mcqs,
                indent=2
            )

            st.download_button(
                "Download Practice MCQs",
                data=download_text,
                file_name="Practice_MCQs.json",
                mime="application/json"
            )


    # =====================================================
    # 19. MOCK TEST
    # =====================================================

    elif feature == "📝 Take Mock Test":

        st.subheader("📝 Mock Test")

        st.write(
            "Take an optional examination-style test "
            "based on your uploaded PDF."
        )

        if not st.session_state.generated_mcqs:

            st.info(
                "First generate MCQs using the Practice MCQs "
                "option. You can then use those questions "
                "to take a mock test."
            )

        elif st.session_state.mcq_pdf_id != file_id:

            st.warning(
                "The available questions belong to another PDF. "
                "Generate new MCQs for this PDF first."
            )

        else:

            available_count = len(
                st.session_state.generated_mcqs
            )

            test_count = st.number_input(
                "Number of questions for the test:",
                min_value=1,
                max_value=available_count,
                value=min(10, available_count),
                step=1,
                key="mock_test_count"
            )

            if st.button(
                "Start Mock Test",
                type="primary"
            ):

                st.session_state.test_questions = (
                    st.session_state.generated_mcqs[:int(test_count)]
                )

                st.session_state.test_submitted = False
                st.session_state.test_answers = {}

            if st.session_state.get("test_questions"):

                questions = st.session_state.test_questions

                if not st.session_state.get("test_submitted", False):

                    st.markdown(
                        f"**Total Questions: {len(questions)}**"
                    )

                    st.caption(
                        "Choose one answer for each question. "
                        "Your score will be shown after submission."
                    )

                    with st.form("mock_test_form"):

                        for index, question in enumerate(questions):

                            st.markdown(
                                f"### Question {index + 1}"
                            )

                            st.write(question["question"])

                            answer = st.radio(
                                "Select your answer:",
                                options=["A", "B", "C", "D"],
                                format_func=lambda option, q=question: (
                                    f"{option}. {q['options'][option]}"
                                ),
                                key=f"test_answer_{index}",
                                index=None
                            )

                            st.divider()

                            st.session_state.test_answers[index] = answer

                        submitted = st.form_submit_button(
                            "Submit Mock Test",
                            type="primary"
                        )

                    if submitted:

                        answers = {
                            index: st.session_state.get(
                                f"test_answer_{index}"
                            )
                            for index in range(len(questions))
                        }

                        score = sum(
                            1
                            for index, question in enumerate(questions)
                            if answers[index] == question["correct_answer"]
                        )

                        percentage = (
                            score / len(questions)
                        ) * 100

                        st.session_state.test_answers = answers

                        st.session_state.test_score = score
                        st.session_state.test_percentage = percentage
                        st.session_state.test_submitted = True

                        st.session_state.test_results.append({
                            "test_number": len(
                                st.session_state.test_results
                            ) + 1,
                            "score": score,
                            "total": len(questions),
                            "percentage": round(percentage, 2)
                        })

                        st.rerun()

                else:

                    score = st.session_state.test_score
                    percentage = st.session_state.test_percentage

                    st.divider()

                    st.subheader("📊 Mock Test Results")

                    col1, col2, col3 = st.columns(3)

                    col1.metric(
                        "Score",
                        f"{score}/{len(questions)}"
                    )

                    col2.metric(
                        "Percentage",
                        f"{percentage:.2f}%"
                    )

                    col3.metric(
                        "Correct Answers",
                        score
                    )

                    if percentage >= 80:

                        st.success(
                            "Excellent performance! Keep it up."
                        )

                    elif percentage >= 50:

                        st.info(
                            "Good effort! Review the incorrect answers."
                        )

                    else:

                        st.warning(
                            "Keep practicing and revisit the study notes."
                        )

                    st.subheader("Answer Review")

                    for index, question in enumerate(questions):

                        selected = st.session_state.test_answers[index]
                        correct = question["correct_answer"]

                        with st.expander(
                            f"Question {index + 1}",
                            expanded=True
                        ):

                            st.write(question["question"])

                            st.write(
                                f"**Your answer:** "
                                f"{selected if selected else 'Not answered'}"
                            )

                            st.write(
                                f"**Correct answer:** {correct}"
                            )

                            if selected == correct:

                                st.success("Correct answer!")

                            else:

                                st.error("Incorrect answer.")

                            st.info(
                                question["explanation"]
                            )

                    if st.button(
                        "Take Another Mock Test"
                    ):

                        st.session_state.test_questions = []
                        st.session_state.test_answers = {}
                        st.session_state.test_submitted = False

                        st.rerun()


    # =====================================================
    # 20. SIMPLE PROGRESS TRACKING
    # =====================================================

    elif feature == "📊 View Progress":

        st.subheader("📊 Your Learning Progress")

        st.write(
            "Review the results of your mock tests "
            "during this application session."
        )

        results = st.session_state.test_results

        if not results:

            st.info(
                "You have not completed any mock tests yet."
            )

        else:

            total_tests = len(results)

            average_percentage = sum(
                item["percentage"]
                for item in results
            ) / total_tests

            best_score = max(
                item["percentage"]
                for item in results
            )

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Tests Completed",
                total_tests
            )

            col2.metric(
                "Average Score",
                f"{average_percentage:.2f}%"
            )

            col3.metric(
                "Best Score",
                f"{best_score:.2f}%"
            )

            st.subheader("Previous Test Results")

            st.dataframe(
                [
                    {
                        "Test": item["test_number"],
                        "Score": (
                            f"{item['score']}/{item['total']}"
                        ),
                        "Percentage": (
                            f"{item['percentage']:.2f}%"
                        )
                    }
                    for item in results
                ],
                use_container_width=True
            )


else:

    st.info(
        "Upload a PDF to start learning with your AI Study Assistant."
    )

    st.markdown(
        """
        ### What can you do with this application?

        - 📝 Generate detailed PDF study notes.
        - 💬 Ask your own questions and receive explanations.
        - 📚 Generate optional practice MCQs.
        - 📝 Take optional mock tests.
        - 📊 Review your mock-test progress.
        """
    )
