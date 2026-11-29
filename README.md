# GapFinder AI

A rapid prototype of an AI-powered diagnostic study assistant. It uses local text extraction and TF-IDF retrieval to search uploaded PDF/TXT study material, builds a source-linked diagnostic quiz, classifies topics into Weak/Medium/Strong, proposes a revision plan, and offers a grounded tutor (Gemini optional).


## Run on Windows
1. Install Python 3.10+.
2. Open terminal in this folder.
3. Create and activate environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
4. Install:
   ```powershell
   pip install -r requirements.txt
   ```
5. Run:
   ```powershell
   streamlit run app.py
   ```
6. Login demo: `student@demo.com` / `demo123`

## Gemini (optional)
Paste a Gemini API key into the sidebar for grounded explanations in the tutor. Retrieval happens locally first and the retrieved text is passed as context. Without the key, uploads, retrieval, quiz, evaluation, gap report and revision planner still work.


## Notes / prototype limitations
- Quiz generation is lightweight, source-text-derived cloze questions. It is intended to demonstrate the end-to-end flow, not replace high-quality educational assessment.
- Topic labels are heuristic in this rapid prototype.
- Quiz attempts are saved to SQLite, while document chunks and quiz state are kept in the current session.
- This demo login is not production authentication.
