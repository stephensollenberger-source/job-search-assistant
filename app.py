import io
import json
import os
import traceback
from pathlib import Path

import anthropic
import certifi
import httpx
import pdfplumber
import streamlit as st

RESUME_PATH = Path("saved_resume.txt")

ANALYSIS_SCHEMA = {
    "type": "object",
    "properties": {
        "match_score": {
            "type": "integer",
            "description": "Overall match percentage from 0 to 100",
        },
        "match_reasoning": {
            "type": "string",
            "description": "2-3 sentence explanation of the score",
        },
        "strengths": {
            "type": "array",
            "items": {"type": "string"},
            "description": "3-5 specific qualifications or experiences that align well",
        },
        "gaps": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Skills, experience, or requirements that are missing or weak",
        },
        "tailoring_suggestions": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Specific, actionable ways to tailor the resume and cover letter",
        },
    },
    "required": [
        "match_score",
        "match_reasoning",
        "strengths",
        "gaps",
        "tailoring_suggestions",
    ],
    "additionalProperties": False,
}


def extract_pdf_text(pdf_bytes: bytes) -> str:
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        pages = [page.extract_text() or "" for page in pdf.pages]
    return "\n\n".join(p for p in pages if p.strip())


def analyze_job_match(resume_text: str, job_description: str) -> dict:
    client = anthropic.Anthropic(
        http_client=httpx.Client(verify=certifi.where())
    )

    response = client.messages.create(
        model="claude-opus-4-7",
        max_tokens=2048,
        system=[
            {
                "type": "text",
                "text": (
                    "You are an expert career coach and recruiter. "
                    "You give honest, specific, and actionable feedback on how well a candidate's "
                    "resume matches a job description. Be direct about gaps — don't sugarcoat them.\n\n"
                    f"<resume>\n{resume_text}\n</resume>"
                ),
                "cache_control": {"type": "ephemeral"},
            }
        ],
        output_config={
            "format": {
                "type": "json_schema",
                "schema": ANALYSIS_SCHEMA,
            }
        },
        messages=[
            {
                "role": "user",
                "content": (
                    "Analyze how well my resume matches this job description. "
                    "Be specific — reference actual lines from both documents.\n\n"
                    f"<job_description>\n{job_description}\n</job_description>"
                ),
            }
        ],
    )

    text = next(b.text for b in response.content if b.type == "text")
    return json.loads(text)


# ── Page config ──────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Job Search Assistant",
    page_icon="💼",
    layout="wide",
)
st.title("💼 Job Search Assistant")
st.caption("Paste a job description to score your fit, surface gaps, and get tailoring advice.")

api_key = os.environ.get("ANTHROPIC_API_KEY", "")
if not api_key:
    st.error(
        "**ANTHROPIC_API_KEY not set.** "
        "Run the app with: `ANTHROPIC_API_KEY=your-key streamlit run app.py`"
    )
    st.stop()

with st.sidebar:
    with st.expander("Debug info"):
        st.caption(f"SDK version: {anthropic.__version__}")
        masked = api_key[:8] + "..." + api_key[-4:] if len(api_key) > 12 else "(too short)"
        st.caption(f"API key: `{masked}`")
        st.caption(f"Key length: {len(api_key)} chars")

# Load saved resume into session state once per session
if "resume_text" not in st.session_state:
    st.session_state.resume_text = (
        RESUME_PATH.read_text(encoding="utf-8") if RESUME_PATH.exists() else ""
    )

# ── Sidebar: resume management ───────────────────────────────────────────────

with st.sidebar:
    st.header("Your Resume")

    if st.session_state.resume_text:
        st.success("Resume loaded ✓")
        with st.expander("Preview extracted text"):
            preview = st.session_state.resume_text[:1200]
            if len(st.session_state.resume_text) > 1200:
                preview += "\n…"
            st.text(preview)
        st.caption(f"{len(st.session_state.resume_text):,} characters extracted")
    else:
        st.info("No resume yet — upload your PDF below.")

    uploaded = st.file_uploader(
        "Upload resume PDF",
        type="pdf",
        label_visibility="collapsed",
    )
    if uploaded:
        with st.spinner("Extracting text from PDF…"):
            text = extract_pdf_text(uploaded.read())
        if not text.strip():
            st.error("Couldn't extract text — the PDF may be image-only or scanned.")
        else:
            st.session_state.resume_text = text
            RESUME_PATH.write_text(text, encoding="utf-8")
            st.success("Resume saved — it'll persist across sessions.")
            st.rerun()

# ── Main area ────────────────────────────────────────────────────────────────

if not st.session_state.resume_text:
    st.info("Upload your resume PDF in the sidebar to get started.")
    st.stop()

job_desc = st.text_area(
    "Job description",
    height=300,
    placeholder="Paste the full job description here — the more complete, the better the analysis.",
    label_visibility="collapsed",
)

analyze_clicked = st.button(
    "Analyze match",
    type="primary",
    disabled=not job_desc.strip(),
    use_container_width=True,
)

if analyze_clicked and job_desc.strip():
    with st.spinner("Analyzing with Claude Opus 4.7…"):
        try:
            result = analyze_job_match(st.session_state.resume_text, job_desc)
        except anthropic.AuthenticationError as e:
            st.error(f"**Authentication failed** — API key is invalid or expired.\n\n`{e}`")
            st.stop()
        except anthropic.PermissionDeniedError as e:
            st.error(f"**Permission denied** — your key may not have access to this model.\n\n`{e}`")
            st.stop()
        except anthropic.RateLimitError as e:
            st.error(f"**Rate limited** — wait a moment and try again.\n\n`{e}`")
            st.stop()
        except anthropic.APIConnectionError as e:
            cause = e.__cause__
            st.error(
                f"**Connection error** — could not reach the Anthropic API.\n\n"
                f"`{type(e).__name__}: {e}`\n\n"
                f"**Underlying cause:** `{type(cause).__name__}: {cause}`"
            )
            with st.expander("Full traceback"):
                st.code(traceback.format_exc())
            st.stop()
        except anthropic.APIStatusError as e:
            st.error(
                f"**API error {e.status_code}** — {e.message}\n\n"
                f"`{type(e).__name__}`"
            )
            st.stop()
        except Exception as e:
            st.error(f"**Unexpected error** — `{type(e).__name__}: {e}`")
            with st.expander("Full traceback"):
                st.code(traceback.format_exc())
            st.stop()

    score = result["match_score"]
    emoji = "🟢" if score >= 70 else "🟡" if score >= 50 else "🔴"

    # Score header
    col_score, col_bar = st.columns([1, 3])
    with col_score:
        st.metric("Match score", f"{score} / 100")
    with col_bar:
        st.write("")
        st.progress(score / 100, text=f"{emoji} {score}%")

    st.markdown(f"> {result['match_reasoning']}")
    st.divider()

    # Strengths & Gaps
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("✅ Strengths")
        for item in result["strengths"]:
            st.markdown(f"- {item}")
    with col2:
        st.subheader("⚠️ Gaps")
        for item in result["gaps"]:
            st.markdown(f"- {item}")

    st.divider()

    # Tailoring suggestions
    st.subheader("📝 How to tailor your application")
    for i, tip in enumerate(result["tailoring_suggestions"], 1):
        st.markdown(f"**{i}.** {tip}")
