import os
import gradio as gr
import requests
import pandas as pd
from dotenv import load_dotenv
from agent import build_agent

load_dotenv()

API_URL = "https://agents-course-unit4-scoring.hf.space"


def run_and_submit(profile: gr.OAuthProfile | None):
    if not profile:
        return "Please log in to HuggingFace first.", None

    username = profile.username
    space_id = os.getenv("SPACE_ID", "")
    agent_code = f"https://huggingface.co/spaces/{space_id}/tree/main"

    # 1. Build agent
    try:
        agent = build_agent()
    except Exception as e:
        return f"Failed to initialize agent: {e}", None

    # 2. Fetch questions
    try:
        resp = requests.get(f"{API_URL}/questions", timeout=15)
        resp.raise_for_status()
        questions = resp.json()
    except Exception as e:
        return f"Failed to fetch questions: {e}", None

    if not questions:
        return "No questions returned from API.", None

    # 3. Run agent on each question
    results_log = []
    answers_payload = []

    for item in questions:
        task_id = item.get("task_id")
        question = item.get("question")
        if not task_id or question is None:
            continue

        print(f"\n{'='*50}")
        print(f"Task ID: {task_id}")
        print(f"Question: {question[:100]}...")

        try:
            # Pass task_id inside the question so agent can download files
            full_question = f"[TASK_ID: {task_id}]\n{question}"
            answer = agent(full_question)
            # Strip any accidental whitespace/newlines
            answer = str(answer).strip()
        except Exception as e:
            answer = f"ERROR: {e}"

        print(f"Answer: {answer}")
        answers_payload.append({"task_id": task_id, "submitted_answer": answer})
        results_log.append({
            "Task ID": task_id,
            "Question": question[:120],
            "Submitted Answer": answer
        })

    if not answers_payload:
        return "Agent produced no answers.", pd.DataFrame(results_log)

    # 4. Submit answers
    submission = {
        "username": username,
        "agent_code": agent_code,
        "answers": answers_payload
    }

    try:
        resp = requests.post(f"{API_URL}/submit", json=submission, timeout=60)
        resp.raise_for_status()
        result = resp.json()
        status = (
            f"Submission successful!\n"
            f"User: {result.get('username')}\n"
            f"Score: {result.get('score', 'N/A')}% "
            f"({result.get('correct_count', '?')}/{result.get('total_attempted', '?')} correct)\n"
            f"Message: {result.get('message', '')}"
        )
    except Exception as e:
        status = f"Submission failed: {e}"

    return status, pd.DataFrame(results_log)


# --- Gradio UI ---
with gr.Blocks(title="GAIA Agent — HF Certification") as demo:
    gr.Markdown("# GAIA Benchmark Agent")
    gr.Markdown(
        """
        This agent answers GAIA Level 1 benchmark questions to earn the 
        HuggingFace Agents Course Certificate.
        
        **Steps:**
        1. Log in with your HuggingFace account below
        2. Click **Run & Submit** — the agent will answer all 20 questions
        3. Your score will appear when done (need 30%+ to pass)
        """
    )

    gr.LoginButton()

    run_btn = gr.Button("Run Evaluation & Submit All Answers", variant="primary")
    status_out = gr.Textbox(label="Status / Score", lines=6, interactive=False)
    results_out = gr.DataFrame(label="Questions & Answers", wrap=True)

    run_btn.click(fn=run_and_submit, outputs=[status_out, results_out])

if __name__ == "__main__":
    demo.launch(debug=True, share=False)