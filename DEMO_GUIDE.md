# 90-Second Demo Video Recording Guide (SuDu AI Pre-Task)

Use **Windows Game Bar (`Win + Alt + R`)** or **OBS Studio** and keep the recording crisp (~90 seconds, well under the **95 MB** upload limit).

## Before Recording (30-Second Setup)
1. Optional (recommended): Make sure your free Google Gemini API key is saved in `.env` (`GEMINI_API_KEY=...`) so the sidebar badge shows **`gemini`** in green (demo mode works cleanly too!).
2. Start the Streamlit app:
   ```powershell
   cd C:\Users\User\.gemini\antigravity\scratch\langgraph-research-assistant
   .\.venv\Scripts\Activate.ps1
   streamlit run app.py
   ```
3. Click **`＋ A fresh little chat`** in the sidebar so you start cleanly on the welcome screen with the `sudu` mascot and 3 pastel starter cards.

---

## Recording Script (~90 Seconds — Voice Optional!)

### Scene 1 — Multi-Step Query & Multi-Tool Calling (0:00 – 0:25)
- Click **`Run multi-tool research`** (the lavender starter card).
- Point your cursor at:
  - The 5-step pastel bar lighting up (**`Plan → Research → Tools → Check → Answer`**).
  - The cited answer (`[1]`, `[2]`) and **Sources** list at the bottom.
- Briefly open **`✦ Agent details`** to show both tools (`search_knowledge_base` + `web_search`) running inside the LangGraph trace, then close it.

### Scene 2 — State Persistence Across Refresh & Multi-Turn Memory (0:25 – 0:50)
- Press **`F5`** to refresh the browser — point out that your chat stays saved via **SQLite (`SqliteSaver`)**.
- Click **`✦ Follow up from memory`** below the chat.
- Point out the top bar: only **`Plan`** and **`Answer`** light up (the conditional edge `planner → responder` skipped redundant tool calls and answered directly from persisted state!).

### Scene 3 — Graceful Error Handling & Cyclic Recovery (0:50 – 1:20)
- Click **`✦ Test broken URL recovery`** below the chat (sends `https://nonexistent.invalid/report`).
- Point out:
  - No crash! The top bar shows **`Research ×2`**, **`Tools ×2`**, **`Check ×2`** (proving the `evaluator → researcher` cyclic fallback loop!).
  - Open **`✦ Agent details`** to show the caught `fetch_webpage` error and how `sudu` recovered cleanly via `search_knowledge_base`.

### Scene 4 — Quick Bonus Finish (1:20 – 1:30)
- Briefly switch to PowerShell and run `pytest -v` showing **`9 passed`**, then stop recording!

---

## Submitting to SuDu AI (Before Monday, 28 Dec 2026)
1. Create a **Public** GitHub repository (e.g. `langgraph-research-assistant`).
2. Push this folder (`.gitignore` already blocks `.venv/`, `.env`, and `data/`).
3. Paste your public GitHub URL and upload the MP4 video (under 95 MB) at your SuDu AI submission link.
