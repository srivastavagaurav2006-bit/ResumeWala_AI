import re
import io
import os
from typing import List, Dict, Tuple

import streamlit as st
import pandas as pd
from pypdf import PdfReader
from docx import Document
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="ResumeWala AI | Resume & JD Matcher", page_icon="🎯", layout="wide")


SKILL_BANK = {
    "Programming": ["python", "java", "javascript", "typescript", "c++", "c#", "go", "rust", "sql", "r"],
    "Web & Backend": ["html", "css", "react", "angular", "vue", "node.js", "express", "django", "flask", "fastapi", "spring", "rest api", "graphql"],
    "Data & AI": ["machine learning", "deep learning", "natural language processing", "nlp", "pytorch", "tensorflow", "scikit-learn", "pandas", "numpy", "data analysis", "data visualization", "llm", "generative ai", "computer vision", "opencv", "transformers"],
    "Cloud & DevOps": ["aws", "azure", "gcp", "docker", "kubernetes", "terraform", "jenkins", "github actions", "ci/cd", "linux"],
    "Databases": ["mysql", "postgresql", "mongodb", "redis", "sqlite", "oracle", "firebase"],
    "Cybersecurity": ["cybersecurity", "penetration testing", "owasp", "siem", "network security", "cryptography"],
    "Professional": ["communication", "leadership", "problem solving", "teamwork", "project management", "agile", "scrum"]
}
ALL_SKILLS = sorted({s for group in SKILL_BANK.values() for s in group}, key=len, reverse=True)

def extract_text(uploaded_file) -> str:
    name = uploaded_file.name.lower()
    data = uploaded_file.getvalue()
    if name.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(data))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if name.endswith(".docx"):
        doc = Document(io.BytesIO(data))
        parts = [p.text for p in doc.paragraphs]
        for table in doc.tables:
            for row in table.rows:
                parts.append(" | ".join(cell.text for cell in row.cells))
        return "\n".join(parts)
    if name.endswith(".txt"):
        return data.decode("utf-8", errors="ignore")
    raise ValueError("Unsupported file type. Upload PDF, DOCX, or TXT.")

def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()

def find_skills(text: str) -> List[str]:
    t = normalize(text)
    found = []
    for skill in ALL_SKILLS:
        pattern = r"(?<![a-z0-9+#.])" + re.escape(skill.lower()) + r"(?![a-z0-9+#.])"
        if re.search(pattern, t):
            found.append(skill)
    return sorted(set(found))

def semantic_proxy_score(resume: str, jd: str) -> float:
    # Transparent offline baseline: TF-IDF similarity, not a neural semantic model.
    try:
        matrix = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", max_features=12000).fit_transform([resume, jd])
        return float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0] * 100)
    except ValueError:
        return 0.0

def sentence_transformer_score(resume: str, jd: str):
    try:
        from sentence_transformers import SentenceTransformer
        model_name = "sentence-transformers/all-MiniLM-L6-v2"
        model = SentenceTransformer(model_name)
        emb = model.encode([resume[:12000], jd[:12000]], normalize_embeddings=True)
        return float((emb[0] @ emb[1]) * 100), None
    except Exception as e:
        return None, str(e)

def section_presence(text: str) -> Dict[str, bool]:
    t = normalize(text)
    labels = {
        "Summary / objective": ["summary", "objective", "profile"],
        "Skills": ["skills", "technical skills", "core competencies"],
        "Experience": ["experience", "employment", "work history"],
        "Projects": ["projects", "project experience"],
        "Education": ["education", "academic"],
        "Certifications": ["certification", "certifications", "licenses"]
    }
    return {k: any(x in t for x in vals) for k, vals in labels.items()}

def extract_jd_requirements(jd: str) -> List[str]:
    skills = find_skills(jd)
    return skills

def make_bullet_feedback(text: str) -> List[str]:
    lines = [re.sub(r"^[\s•\-*]+", "", x).strip() for x in text.splitlines()]
    bullets = [x for x in lines if len(x.split()) >= 5 and len(x) < 350]
    feedback = []
    if not bullets:
        return ["No clear achievement bullets were detected. Use concise bullets beginning with an action verb."]
    weak_verbs = ["worked on", "responsible for", "helped", "did", "involved in", "participated in"]
    for b in bullets[:12]:
        low = b.lower()
        if any(v in low for v in weak_verbs):
            feedback.append(f"Make this more outcome-focused: “{b[:150]}”. Start with a precise action verb and state the result.")
        elif not re.search(r"\d|%|₹|\$", b):
            feedback.append(f"Add measurable impact to: “{b[:150]}”. Include scale, time saved, accuracy, users, revenue, or performance where truthful.")
    if not feedback:
        feedback.append("Your detected bullets look reasonably action-oriented. Check that each one explains action, method, and measurable result.")
    return feedback[:6]

def build_recommendations(missing: List[str], sections: Dict[str, bool], feedback: List[str]) -> List[str]:
    recs = []
    if missing:
        recs.append("Prioritize the missing job skills you genuinely have or can learn: " + ", ".join(missing[:8]) + ". Add evidence through a project, course, or work example—do not claim skills you do not have.")
    for section, present in sections.items():
        if not present and section in ["Skills", "Experience", "Projects", "Education"]:
            recs.append(f"Consider adding a clearly labeled {section} section if it is relevant to your background.")
    recs.extend(feedback[:3])
    if not recs:
        recs.append("Tailor the top third of your resume to the role and keep all claims accurate and verifiable.")
    return recs[:8]

def score_resume(resume: str, jd: str, use_embeddings: bool):
    rskills, jskills = find_skills(resume), extract_jd_requirements(jd)
    matched = sorted(set(rskills) & set(jskills))
    missing = sorted(set(jskills) - set(rskills))
    skill_score = (len(matched) / len(jskills) * 100) if jskills else 0.0
    lexical = semantic_proxy_score(resume, jd)
    semantic = None
    embedding_note = None
    if use_embeddings:
        semantic, embedding_note = sentence_transformer_score(resume, jd)
    similarity = semantic if semantic is not None else lexical
    # Weighted score: explicit skill coverage is emphasized; text similarity is supporting evidence.
    overall = (0.65 * skill_score + 0.35 * similarity) if jskills else similarity
    return {
        "overall": round(max(0, min(100, overall)), 1),
        "skill_score": round(skill_score, 1),
        "similarity": round(similarity, 1),
        "similarity_type": "Sentence-Transformer embedding" if semantic is not None else "TF-IDF text similarity",
        "matched": matched, "missing": missing, "resume_skills": rskills,
        "jd_skills": jskills, "embedding_note": embedding_note
    }

# ---------------------------- UI ----------------------------
st.markdown("""
<style>
.main {background: #f7f8fc;}
.block-container {padding-top: 1.5rem; max-width: 1200px;}
.hero {padding: 1.35rem 1.6rem; border-radius: 18px; background: linear-gradient(115deg,#172554,#4338ca); color: white; margin-bottom: 1rem;}
.hero h1 {font-size: 2.15rem; margin: 0 0 .35rem 0;}
.hero p {margin: 0; opacity: .9;}
.small-note {color:#64748b;font-size:.88rem;}
.card {background:white;border:1px solid #e5e7eb;border-radius:14px;padding:1rem 1.1rem;}
</style>
<div class="hero">
<h1>🎯 ResumeWala AI</h1>
<p>Resume intelligence for job seekers and recruiters — match, diagnose, and improve.</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("⚙️ Analysis settings")
    use_embeddings = st.checkbox("Use neural sentence embeddings", value=False, help="Optional. Install requirements-embeddings.txt first. The first run downloads a small model.")
    st.caption("Default mode runs locally with TF-IDF. No resume is uploaded to a third-party AI service.")
    st.divider()
    st.markdown("**Privacy note**")
    st.caption("Files are processed in this app session. Avoid uploading sensitive personal information to a public deployment.")

tab1, tab2, tab3 = st.tabs(["🔎 Match a resume", "🧭 LinkedIn & profile context", "ℹ️ How scoring works"])

with tab1:
    left, right = st.columns([1, 1])
    with left:
        st.subheader("1. Add candidate resume")
        resume_file = st.file_uploader("Upload PDF, DOCX, or TXT", type=["pdf", "docx", "txt"], key="resume")
        resume_text_manual = st.text_area("Or paste resume text", height=230, placeholder="Paste resume text here...")
    with right:
        st.subheader("2. Add target job")
        jd_text = st.text_area("Paste the complete job description", height=300, placeholder="Paste responsibilities, required skills, qualifications, and experience...")
        st.text_input("Target role (optional)", placeholder="e.g. Junior Python Developer", key="role")

    if st.button("✨ Analyse match", type="primary", use_container_width=True):
        resume_text = resume_text_manual.strip()
        if resume_file:
            try:
                extracted = extract_text(resume_file)
                if extracted.strip():
                    resume_text = extracted
            except Exception as e:
                st.error(f"Could not read the uploaded file: {e}")
        if not resume_text:
            st.error("Upload a resume or paste resume text.")
        elif not jd_text.strip():
            st.error("Please paste a job description.")
        else:
            with st.spinner("Analysing resume against the job description..."):
                result = score_resume(resume_text, jd_text, use_embeddings)
                sections = section_presence(resume_text)
                bullet_feedback = make_bullet_feedback(resume_text)
                recommendations = build_recommendations(result["missing"], sections, bullet_feedback)
            st.session_state["analysis"] = {
                "result": result, "sections": sections, "bullet_feedback": bullet_feedback,
                "recommendations": recommendations, "resume_text": resume_text, "jd_text": jd_text
            }

    if "analysis" in st.session_state:
        a = st.session_state["analysis"]
        r = a["result"]
        st.divider()
        st.subheader("📊 Match report")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Overall match", f'{r["overall"]}%')
        m2.metric("Required skills covered", f'{r["skill_score"]}%')
        m3.metric("Text similarity", f'{r["similarity"]}%')
        m4.metric("Skills found in resume", len(r["resume_skills"]))
        st.progress(int(r["overall"]))
        st.caption(f"Similarity method: {r['similarity_type']}. This is a decision-support estimate, not a hiring decision or guarantee.")
        if r["embedding_note"]:
            st.warning("Neural embeddings could not be loaded; TF-IDF was used instead. " + r["embedding_note"][:250])

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### ✅ Matched skills")
            if r["matched"]:
                st.success(" · ".join(r["matched"]))
            else:
                st.info("No exact skills from the built-in skill dictionary were detected in both texts.")
        with c2:
            st.markdown("#### ⚠️ Skills to address")
            if r["missing"]:
                st.warning(" · ".join(r["missing"]))
            else:
                st.success("All detected job skills also appear in the resume.")
        with st.expander("See complete skill inventory"):
            st.write("**Detected in resume:**", ", ".join(r["resume_skills"]) or "None detected")
            st.write("**Detected in job description:**", ", ".join(r["jd_skills"]) or "None detected")
        st.markdown("#### 🧩 Resume section check")
        section_df = pd.DataFrame([{"Section": k, "Detected": "Present" if v else "Not detected"} for k, v in a["sections"].items()])
        st.dataframe(section_df, hide_index=True, use_container_width=True)
        st.markdown("#### ✍️ Bullet-point improvement opportunities")
        for item in a["bullet_feedback"]:
            st.write("• " + item)
        st.markdown("#### 🚀 Recommended next steps")
        for item in a["recommendations"]:
            st.write("• " + item)

        report = [
            "ResumeWala AI — RESUME MATCH REPORT",
            f"Overall match: {r['overall']}%",
            f"Skill coverage: {r['skill_score']}%",
            f"Text similarity: {r['similarity']}% ({r['similarity_type']})",
            "",
            "MATCHED SKILLS: " + (", ".join(r["matched"]) or "None detected"),
            "SKILLS TO ADDRESS: " + (", ".join(r["missing"]) or "None detected"),
            "",
            "RECOMMENDATIONS:"
        ] + ["- " + x for x in a["recommendations"]]
        st.download_button("⬇️ Download report (.txt)", "\n".join(report), file_name="ResumeWala_match_report.txt", mime="text/plain")

with tab2:
    st.subheader("LinkedIn and candidate context")
    st.info("LinkedIn does not provide unrestricted access to scrape member profiles. This prototype does not log in to LinkedIn, scrape profiles, or bypass its controls.")
    linkedin_url = st.text_input("Candidate LinkedIn profile URL (reference only)", placeholder="https://www.linkedin.com/in/your-profile/")
    linkedin_text = st.text_area("Paste profile text or exported profile details (optional)", height=190, placeholder="Paste headline, About, Experience, Skills, and Education text that you are authorized to use.")
    if st.button("Check profile completeness"):
        if not linkedin_url and not linkedin_text.strip():
            st.warning("Add a profile URL or paste profile text.")
        else:
            checks = {
                "Headline / target role": bool(re.search(r"headline|developer|engineer|analyst|manager", linkedin_text, re.I)),
                "About / summary": bool(re.search(r"about|summary|profile", linkedin_text, re.I)),
                "Experience evidence": bool(re.search(r"experience|worked|built|developed|led", linkedin_text, re.I)),
                "Skills evidence": bool(find_skills(linkedin_text)),
                "Education evidence": bool(re.search(r"education|university|college|degree", linkedin_text, re.I))
            }
            st.dataframe(pd.DataFrame([{"Profile element": k, "Detected": "Yes" if v else "Not detected"} for k,v in checks.items()]), hide_index=True, use_container_width=True)
            st.caption("This is a text completeness check, not a LinkedIn verification or endorsement.")
    st.markdown("**Suggested workflow:** Open the candidate's public profile yourself, confirm you have permission to use its contents, then paste relevant text here. Do not include private contact details unless necessary.")

with tab3:
    st.subheader("Transparent scoring")
    st.markdown("""
**Default score = 65% skill coverage + 35% TF-IDF text similarity.**

- **Skill coverage:** detected job-description skills also found in the resume ÷ all detected job-description skills.
- **TF-IDF similarity:** compares the importance-weighted terms and phrases in the two documents.
- **Optional neural embeddings:** if enabled and installed, a Sentence Transformers model compares sentence/document meaning more effectively than keyword overlap.
- **Gap analysis:** highlights detected JD skills absent from the resume.
- **Section check:** looks for common resume section headings.

**Important limitations:** The built-in skill dictionary is finite; abbreviations, synonyms, niche technologies, and context can be missed. A high score does not prove competence, and a low score does not mean a candidate is unsuitable. Review the original documents and assess candidates fairly. Do not use this score as the sole basis for hiring.
""")
    st.markdown("**LinkedIn integration:** use authorized exports or text supplied by the profile owner. Official API access depends on LinkedIn product approval and permissions; this app intentionally avoids scraping.")
    st.markdown("**Production hardening needed:** authentication, encrypted storage, retention/deletion controls, audit logs, bias testing, accessibility review, rate limits, and legal/privacy review before processing real candidate data.")

st.caption("ResumeWala AI prototype • Local-first analysis • Human review required")

# to run enter : python -m streamlit run app.py