import io
import json
import time
from typing import List, Optional
import fitz  # PyMuPDF
import pandas as pd
from PIL import Image
from docx import Document
from pydantic import BaseModel, Field
from rapidfuzz import fuzz, process
import streamlit as st
from google import genai
from google.genai import types

# ==========================================
# 1. STRUCTURED OUTPUT SCHEMA (Rubric + FEAST)
# ==========================================
class FeastSuggestion(BaseModel):
    category: str = Field(description="One of: Feelings (心理), Expressions (神态), Actions (动作), Speech (语言), Thoughts (思想)")
    original_sentence: str = Field(description="Quote from student's essay where improvement can be made")
    improved_example: str = Field(description="Simple, kid-friendly Chinese rewrite showing how to add this FEAST element")
    tip: str = Field(description="Short, encouraging explanation in simple Chinese/English")

class CompositionEvaluation(BaseModel):
    detected_student_name: str = Field(description="Student name read from the top/header of the composition, or 'Unknown' if missing")
    transcribed_text: str = Field(description="Full accurate transcription of the handwritten or typed Chinese composition. Mark illegible words as [?].")
    content_score: int = Field(description="Score for Content (内容) strictly following the provided rubric")
    language_score: int = Field(description="Score for Language (表达) strictly following the provided rubric")
    total_score: int = Field(description="Sum of content_score and language_score")
    band_justification: str = Field(description="Brief justification citing which rubric band this essay falls into")
    strengths: List[str] = Field(description="2-3 simple positive points for the student")
    feast_feedback: List[FeastSuggestion] = Field(description="3-5 concrete FEAST suggestions tailored to the student's level")

# ==========================================
# 2. FILE EXTRACTION HELPERS (PDF / DOCX / IMG)
# ==========================================
def extract_images_from_pdf(pdf_bytes: bytes) -> List[Image.Image]:
    """Converts each page of a PDF into a high-res PIL Image for OCR."""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    images = []
    for page in doc:
        pix = page.get_pixmap(dpi=200)  # 200 DPI gives crisp Chinese strokes
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        images.append(img)
    return images

def extract_text_from_docx(docx_bytes: bytes) -> str:
    """Extracts text from a Microsoft Word (.docx) composition."""
    doc = Document(io.BytesIO(docx_bytes))
    return "\n".join([p.text for p in doc.paragraphs if p.text.strip()])

def match_student_name(detected_name: str, roster_df: pd.DataFrame) -> tuple:
    """Fuzzy-matches OCR-detected name against uploaded class namelist."""
    if roster_df is None or roster_df.empty or not detected_name or detected_name == "Unknown":
        return "Unmatched (Check Manually)", 0

    choices = {}
    for idx, row in roster_df.iterrows():
        c_name = str(row.get("Chinese_Name", "")).strip()
        e_name = str(row.get("English_Name", "")).strip()
        reg_no = str(row.get("Register_No", idx + 1)).strip()
        display_label = f"{reg_no}. {c_name} ({e_name})".strip()
        if c_name:
            choices[c_name] = display_label
        if e_name:
            choices[e_name] = display_label

    if not choices:
        return "Unmatched (Invalid Roster Columns)", 0

    best_match, score, _ = process.extractOne(
        detected_name, list(choices.keys()), scorer=fuzz.WRatio
    )
    if score >= 75:
        return choices[best_match], round(score)
    return f"Low Confidence: '{detected_name}'", round(score)

# ==========================================
# 3. AI GRADING ENGINE (GEMINI VISION + RUBRIC)
# ==========================================
def grade_composition(
    client: genai.Client,
    rubric_text: str,
    images: Optional[List[Image.Image]] = None,
    raw_text: Optional[str] = None,
) -> CompositionEvaluation:
    prompt = f"""
    You are an experienced, encouraging Singapore MOE Chinese Language teacher marking student compositions (作文).

    TASK:
    1. Read the student's name written at the top/header of the page.
    2. Accurately transcribe every Chinese character. Do not auto-correct the student's actual typos during transcription—transcribe faithfully what is written.
    3. Grade the composition STRICTLY according to the Marking Rubric below. Be realistic and calibrated—do not inflate marks.
    4. Provide simple, encouraging feedback using the FEAST framework:
       - Feelings (心理描写)
       - Expressions (神态描写)
       - Actions (动作描写)
       - Speech (语言描写)
       - Thoughts (思想/内心独白)
       Pick specific sentences from the student's work and show them simple, vivid examples of where and how they can add FEAST phrases.

    MARKING RUBRIC:
    {rubric_text}
    """

    contents = [prompt]
    if images:
        contents.extend(images)
    if raw_text:
        contents.append(f"\nSTUDENT COMPOSITION TEXT:\n{raw_text}")

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=contents,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=CompositionEvaluation,
            temperature=0.2,
        ),
    )
    return CompositionEvaluation.model_validate_json(response.text)

# ==========================================
# 4. STREAMLIT TEACHER PORTAL UI
# ==========================================
st.set_page_config(page_title="AI Chinese Compo Marker (FEAST)", layout="wide")
st.title("📝 AI Chinese Composition Marking System (FEAST)")

with st.sidebar:
    st.header("1. System Setup")
    api_key = st.text_input("Gemini API Key (Free from Google AI Studio)", type="password")
    free_tier_delay = st.checkbox("Free Tier Mode (adds 4s pause between batch files to avoid rate limits)", value=True)

    st.header("2. Upload Class Namelist")
    st.caption("Upload Excel (.xlsx) or CSV with columns: `Register_No`, `Chinese_Name`, `English_Name`")
    roster_file = st.file_uploader("Upload Namelist", type=["xlsx", "csv"])
    roster_df = None
    if roster_file:
        roster_df = pd.read_csv(roster_file) if roster_file.name.endswith(".csv") else pd.read_excel(roster_file)
        st.success(f"Loaded {len(roster_df)} students")

    st.header("3. Marking Rubric")
    default_rubric = """内容 (Content - 20 marks):
- Band 1 (17-20): 切题，内容充实，情节生动合理，首尾呼应。
- Band 2 (13-16): 切题，内容较具体，情节完整。
- Band 3 (9-12): 基本切题，内容较平淡，部分情节不够清楚。
- Band 4 (1-8): 离题或内容空洞，无法完整表达意思。

表达 (Language - 20 marks):
- Band 1 (17-20): 用词准确生动，善用好词好句与描写手法，句式通顺，极少错别字。
- Band 2 (13-16): 语句通顺，用词恰当，有少量描写，错别字少。
- Band 3 (9-12): 表达基本清楚，用词较简单，有部分病句或错别字。
- Band 4 (1-8): 语病多，错别字严重，影响理解。"""
    rubric_input = st.text_area("Paste or edit your rubric:", value=default_rubric, height=260)

st.subheader("Upload Compositions (Single or Batch)")
uploaded_files = st.file_uploader(
    "Upload Photos (.jpg, .png), PDFs (.pdf), or Word Docs (.docx)",
    type=["jpg", "jpeg", "png", "pdf", "docx"],
    accept_multiple_files=True,
)

if "results" not in st.session_state:
    st.session_state.results = []

if st.button("🚀 Start Marking", type="primary", disabled=not (api_key and uploaded_files)):
    client = genai.Client(api_key=api_key)
    st.session_state.results = []
    progress_bar = st.progress(0)
    status_text = st.empty()

    for idx, file in enumerate(uploaded_files):
        status_text.text(f"Marking ({idx + 1}/{len(uploaded_files)}): {file.name}...")
        file_bytes = file.read()
        ext = file.name.lower().split(".")[-1]

        try:
            if ext in ["jpg", "jpeg", "png"]:
                img = Image.open(io.BytesIO(file_bytes))
                eval_res = grade_composition(client, rubric_input, images=[img])
            elif ext == "pdf":
                pages = extract_images_from_pdf(file_bytes)
                eval_res = grade_composition(client, rubric_input, images=pages)
            elif ext == "docx":
                doc_text = extract_text_from_docx(file_bytes)
                eval_res = grade_composition(client, rubric_input, raw_text=doc_text)
            else:
                continue

            matched_student, confidence = match_student_name(eval_res.detected_student_name, roster_df)

            st.session_state.results.append({
                "File": file.name,
                "Matched Student": matched_student,
                "Name Match %": confidence,
                "OCR Name": eval_res.detected_student_name,
                "Content": eval_res.content_score,
                "Language": eval_res.language_score,
                "Total": eval_res.total_score,
                "Data": eval_res,
            })

            if free_tier_delay and idx < len(uploaded_files) - 1:
                time.sleep(4)

        except Exception as e:
            st.error(f"Error processing {file.name}: {e}")

        progress_bar.progress((idx + 1) / len(uploaded_files))

    status_text.success("✅ Batch marking complete!")

if st.session_state.results:
    st.divider()
    st.subheader("📊 Class Gradebook Summary")

    summary_df = pd.DataFrame([
        {k: v for k, v in r.items() if k != "Data"} for r in st.session_state.results
    ])
    st.dataframe(summary_df, use_container_width=True)

    csv_export = summary_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "📥 Download Marks (Excel/CSV)",
        data=csv_export,
        file_name="chinese_compo_marks.csv",
        mime="text/csv",
    )

    st.divider()
    st.subheader("🔍 Detailed Student Feedback & OCR Review")

    for idx, item in enumerate(st.session_state.results):
        data: CompositionEvaluation = item["Data"]
        with st.expander(f"{item['Matched Student']} — Total: {item['Total']} ({item['File']})"):
            col1, col2 = st.columns([1, 1])

            with col1:
                st.markdown("**📄 OCR Transcribed Text (Editable)**")
                st.text_area(
                    "Verify handwriting transcription:",
                    value=data.transcribed_text,
                    height=300,
                    key=f"ocr_{idx}",
                )
                st.info(f"**Rubric Justification:** {data.band_justification}")

            with col2:
                st.markdown(f"**Score Breakdown:** Content `{data.content_score}` | Language `{data.language_score}` | **Total `{data.total_score}`**")
                st.markdown("**🌟 Strengths (优点):**")
                for s in data.strengths:
                    st.write(f"- {s}")

                st.markdown("**✨ FEAST Improvement Suggestions:**")
                for f in data.feast_feedback:
                    st.markdown(f"""
                    * **[{f.category}]**
                      * *Original:* 「{f.original_sentence}」
                      * *Try adding:* 「**{f.improved_example}**」
                      * *Tip:* {f.tip}
                    """)
