import json
import os
import time

import gradio as gr
import pandas as pd
import requests
from dotenv import load_dotenv
from litellm.exceptions import (
    APIConnectionError,
    RateLimitError,
    ServiceUnavailableError,
    Timeout,
)
from smolagents import CodeAgent, DuckDuckGoSearchTool, LiteLLMModel, VisitWebpageTool

# --- Constants ---
load_dotenv()
DEFAULT_API_URL = "https://agents-course-unit4-scoring.hf.space"
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")

RESULTS_FILE = "gaia_results_checkpoint.json"


def _load_checkpoint():
    if os.path.exists(RESULTS_FILE) and os.path.getsize(RESULTS_FILE) > 0:
        try:
            with open(RESULTS_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except json.JSONDecodeError:
            print(
                f"[aviso] {RESULTS_FILE} está corrompido ou vazio, "
                f"iniciando checkpoint do zero."
            )
    return {}


def _save_checkpoint(data):
    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


# Cache das respostas geradas pelo agente
cached_answers = None
cached_agent_code = None
cached_username = None


# --------------------------------------------------------------------------
# Nota: com um provedor pago (DeepSeek) e limites de rate limit muito mais
# folgados, throttle proativo e truncamento de conteúdo deixam de ser
# necessários. Usamos as tools padrão do smolagents sem modificação.
# --------------------------------------------------------------------------


# --- Basic Agent Definition ---
class BasicAgent:
    def __init__(self):
        print("BasicAgent initialized.")

        system_prompt = """
You are an expert AI agent solving GAIA benchmark questions.

Think carefully.

Tools available: DuckDuckGoSearchTool, VisitWebpageTool
Use tools whenever needed.

If a calculation is required, use Python.

If information is missing, search the web.

When you finish, your FINAL ANSWER must contain ONLY the requested answer.

Never explain your reasoning.

Never say "The answer is".

Output only the final answer.

If the answer can be obtained directly, do not search.

Only use tools when they are necessary.

Never hallucinate.

When using the web, verify information before answering.

The final answer must exactly match the expected format.
"""

        model = LiteLLMModel(
            model_id="deepseek/deepseek-chat",
            api_key=DEEPSEEK_API_KEY,
        )

        self.agent = CodeAgent(
            tools=[DuckDuckGoSearchTool(), VisitWebpageTool()],
            model=model,
            instructions=system_prompt,
            additional_authorized_imports=[
                "numpy",
                "pandas",
                "math",
                "statistics",
                "re",
                "datetime",
            ],
        )

    def __call__(self, question: str) -> str:
        max_retries = 5
        for attempt in range(max_retries):
            try:
                return self.agent.run(question)
            except (
                RateLimitError,
                ServiceUnavailableError,
                APIConnectionError,
                Timeout,
            ) as e:
                wait = 2**attempt  # backoff exponencial: 1, 2, 4, 8, 16s
                print(
                    f"[{type(e).__name__}] erro transiente, tentativa {attempt + 1}/{max_retries}, "
                    f"aguardando {wait}s... ({e})"
                )
                time.sleep(wait)
        return "ERROR: rate limit persistente após várias tentativas"


def run_agent(profile: gr.OAuthProfile | None):
    global cached_answers, cached_agent_code, cached_username
    """
    Fetches all questions, runs the BasicAgent on them, submits all answers,
    and displays the results.
    """
    space_id = os.getenv("SPACE_ID")

    if profile:
        username = f"{profile.username}"
        print(f"User logged in: {username}")
    else:
        print("User not logged in.")
        return "Please Login to Hugging Face with the button.", None

    api_url = DEFAULT_API_URL
    questions_url = f"{api_url}/questions"

    # 1. Instantiate Agent
    try:
        agent = BasicAgent()
    except Exception as e:
        print(f"Error instantiating agent: {e}")
        return f"Error initializing agent: {e}", None

    agent_code = f"https://huggingface.co/spaces/{space_id}/tree/main"
    print(agent_code)

    # 2. Fetch Questions
    print(f"Fetching questions from: {questions_url}")
    try:
        response = requests.get(questions_url, timeout=15)
        response.raise_for_status()
        questions_data = response.json()
        if not questions_data:
            print("Fetched questions list is empty.")
            return "Fetched questions list is empty or invalid format.", None
        print(f"Fetched {len(questions_data)} questions.")
    except requests.exceptions.RequestException as e:
        print(f"Error fetching questions: {e}")
        return f"Error fetching questions: {e}", None
    except requests.exceptions.JSONDecodeError as e:
        print(f"Error decoding JSON response from questions endpoint: {e}")
        print(f"Response text: {response.text[:500]}")
        return f"Error decoding server response for questions: {e}", None
    except Exception as e:
        print(f"An unexpected error occurred fetching questions: {e}")
        return f"An unexpected error occurred fetching questions: {e}", None

    # 3. Run your Agent
    checkpoint = _load_checkpoint()  # retoma perguntas já respondidas, se houver
    results_log = []
    answers_payload = []
    print(f"Running agent on {len(questions_data)} questions...")
    for item in questions_data:
        task_id = item.get("task_id")
        question_text = item.get("question")
        if task_id is None or question_text is None:
            print(f"Skipping item with missing task_id or question: {item}")
            continue

        if task_id in checkpoint:
            print(f"[skip] task {task_id} já respondida em execução anterior.")
            submitted_answer = checkpoint[task_id]["submitted_answer"]
        else:
            try:
                submitted_answer = agent(question_text)
            except Exception as e:
                print(f"Error running agent on task {task_id}: {e}")
                submitted_answer = f"AGENT ERROR: {e}"

            # Salva no checkpoint IMEDIATAMENTE após cada resposta, para não
            # perder nada se o processo cair durante uma execução longa.
            checkpoint[task_id] = {
                "question": question_text,
                "submitted_answer": submitted_answer,
            }
            _save_checkpoint(checkpoint)

        answers_payload.append(
            {"task_id": task_id, "submitted_answer": submitted_answer}
        )
        results_log.append(
            {
                "Task ID": task_id,
                "Question": question_text,
                "Submitted Answer": submitted_answer,
            }
        )

    # Salva os resultados em cache
    cached_answers = answers_payload
    cached_agent_code = agent_code
    cached_username = username.strip()

    status_update = (
        f"Agent finished successfully!\n"
        f"{len(answers_payload)} answers generated and cached.\n"
        f"Click 'Submit Answers' when you want to submit them."
    )

    print(status_update)

    results_df = pd.DataFrame(results_log)

    return status_update, results_df


def submit_answers():
    global cached_answers, cached_agent_code, cached_username

    if cached_answers is None:
        return "No cached answers found. Run the agent first."

    submit_url = f"{DEFAULT_API_URL}/submit"

    submission_data = {
        "username": cached_username,
        "agent_code": cached_agent_code,
        "answers": cached_answers,
    }

    print(f"Submitting {len(cached_answers)} answers...")

    try:
        response = requests.post(submit_url, json=submission_data, timeout=60)
        response.raise_for_status()

        result_data = response.json()

        final_status = (
            f"Submission Successful!\n"
            f"User: {result_data.get('username')}\n"
            f"Overall Score: {result_data.get('score', 'N/A')}% "
            f"({result_data.get('correct_count', '?')}/"
            f"{result_data.get('total_attempted', '?')} correct)\n"
            f"Message: {result_data.get('message', 'No message received.')}"
        )

        return final_status

    except requests.exceptions.HTTPError as e:
        error_detail = f"Server responded with status {e.response.status_code}."
        try:
            error_json = e.response.json()
            error_detail += f" Detail: {error_json.get('detail', e.response.text)}"
        except requests.exceptions.JSONDecodeError:
            error_detail += f" Response: {e.response.text[:500]}"

        return f"Submission Failed: {error_detail}"

    except requests.exceptions.Timeout:
        return "Submission Failed: Request timed out."

    except requests.exceptions.RequestException as e:
        return f"Submission Failed: Network error - {e}"

    except Exception as e:
        return f"Unexpected error: {e}"


# --- Build Gradio Interface using Blocks ---
with gr.Blocks() as demo:
    gr.Markdown("# Basic Agent Evaluation Runner")
    gr.Markdown("""
        **Instructions:**

        1.  Please clone this space, then modify the code to define your agent's logic, the tools, the necessary packages, etc ...
        2.  Log in to your Hugging Face account using the button below. This uses your HF username for submission.
        3.  Click 'Run Evaluation & Submit All Answers' to fetch questions, run your agent, submit answers, and see the score.

        ---
        **Disclaimers:**
        Once clicking on the "submit button, it can take quite some time ( this is the time for the agent to go through all the questions).
        This space provides a basic setup and is intentionally sub-optimal to encourage you to develop your own, more robust solution. For instance for the delay process of the submit button, a solution could be to cache the answers and submit in a seperate action or even to answer the questions in async.
        """)

    gr.LoginButton()

    run_button = gr.Button("Run agent")
    submit_button = gr.Button("Submit Answers")

    status_output = gr.Textbox(
        label="Run Status / Submission Result", lines=5, interactive=False
    )
    results_table = gr.DataFrame(label="Questions and Agent Answers", wrap=True)

    run_button.click(fn=run_agent, outputs=[status_output, results_table])
    submit_button.click(fn=submit_answers, outputs=[status_output])

if __name__ == "__main__":
    print("\n" + "-" * 30 + " App Starting " + "-" * 30)
    space_host_startup = os.getenv("SPACE_HOST")
    space_id_startup = os.getenv("SPACE_ID")

    if space_host_startup:
        print(f"✅ SPACE_HOST found: {space_host_startup}")
        print(f"   Runtime URL should be: https://{space_host_startup}.hf.space")
    else:
        print("ℹ️  SPACE_HOST environment variable not found (running locally?).")

    if space_id_startup:
        print(f"✅ SPACE_ID found: {space_id_startup}")
        print(f"   Repo URL: https://huggingface.co/spaces/{space_id_startup}")
        print(
            f"   Repo Tree URL: https://huggingface.co/spaces/{space_id_startup}/tree/main"
        )
    else:
        print(
            "ℹ️  SPACE_ID environment variable not found (running locally?). Repo URL cannot be determined."
        )

    print("-" * (60 + len(" App Starting ")) + "\n")

    print("Launching Gradio Interface for Basic Agent Evaluation...")
    demo.launch(debug=True, share=False)
