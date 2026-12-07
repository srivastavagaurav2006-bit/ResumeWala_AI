# TalentFit AI — Resume & Job Description Matcher

A working Streamlit prototype for matching a resume to a job description.

## Features
- Upload PDF, DOCX, or TXT resumes, or paste resume text.
- Paste a job description.
- Detect skills from a built-in skill dictionary.
- Calculate a transparent weighted match score.
- Show matched and missing skills.
- Check common resume sections.
- Flag resume bullets that could use stronger action/result language.
- Download a plain-text report.
- Optional Sentence Transformers embedding mode.
- LinkedIn profile context tab for a URL reference and profile text pasted by an authorized user.

## Run locally

Requires Python 3.10 or newer.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit (usually http://localhost:8501).

## Optional neural semantic matching

The default version works offline with TF-IDF text similarity. To enable neural embeddings:

```bash
pip install -r requirements-embeddings.txt
```

Then open the app and tick **Use neural sentence embeddings** in the sidebar. The first run downloads `sentence-transformers/all-MiniLM-L6-v2`. If the model cannot be loaded, the app falls back to TF-IDF.

## LinkedIn note
This prototype does not scrape LinkedIn, automate login, or bypass access controls. LinkedIn profile data can only be included by pasting information you are authorized to use. Production API integration requires the relevant LinkedIn developer product approval, scopes, and compliance with LinkedIn terms.

## Scoring
Default overall score:
- 65% detected job-skill coverage
- 35% TF-IDF text similarity

If neural embeddings are enabled and load successfully, the similarity component uses the embedding score instead. The skill dictionary is intentionally inspectable in `app.py` and should be expanded for the roles you target.

## Important before real-world use
This is a prototype, not a validated hiring assessment. Do not use its score as the sole basis for screening or hiring. Validate the system for false positives/negatives and disparate impact. Add authentication, encryption, consent, retention/deletion controls, audit logging, monitoring, and legal/privacy review before deploying with real candidate data.
