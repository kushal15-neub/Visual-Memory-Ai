from pathlib import Path
from contextlib import redirect_stdout
import io

import pandas as pd

from src.retrieve_memory import retrieve_memories
from src.rag_pipeline import (
    generate_answer,
    get_deterministic_answer,
)

# ==========================================
# 1. PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. DEFINE LLM EVALUATION QUESTIONS
# ==========================================

tests = [
    {
        "name": "Laptop event sequence interpretation",
        "question": (
            "What can you infer from the sequence " "of laptop events in room_01?"
        ),
    },
    {
        "name": "Physical action evidence analysis",
        "question": (
            "Do the recorded room_01 laptop events prove "
            "that the laptop was physically picked up? "
            "Explain what the observations establish "
            "and what remains uncertain."
        ),
    },
    {
        "name": "Mouse temporal event interpretation",
        "question": (
            "What does the sequence of mouse observations " "in room_02 show over time?"
        ),
    },
]


# ==========================================
# 3. EVALUATE LLM-GENERATED ANSWERS
# ==========================================

results = []

print("\n==========================================")
print("          LLM ANSWER EVALUATION")
print("==========================================")

for test in tests:

    print("\n------------------------------------------")
    print("TEST:", test["name"])
    print("------------------------------------------")

    question = test["question"]

    # --------------------------------------
    # Step 1: Retrieve relevant memories
    # --------------------------------------

    try:

        with redirect_stdout(io.StringIO()):

            memories = retrieve_memories(
                question,
                top_k=5,
            )

    except Exception as error:

        print("Memory retrieval failed:", error)

        results.append(
            {
                "test_name": test["name"],
                "question": question,
                "retrieved_memories": 0,
                "llm_path_used": False,
                "answer_generated": False,
                "generated_answer": str(error),
            }
        )

        continue

    print("Retrieved memories:", len(memories))

    # --------------------------------------
    # Step 2: Check deterministic answer
    # --------------------------------------

    deterministic_answer = get_deterministic_answer(
        question,
        memories,
    )

    llm_path_used = deterministic_answer is None

    if not llm_path_used:

        print("Warning: This question used the deterministic path.")
        print("Deterministic answer:", deterministic_answer)

        answer = deterministic_answer

    else:

        print("LLM path confirmed.")
        print("Generating answer using Ollama...")

        # ----------------------------------
        # Step 3: Generate LLM answer
        # ----------------------------------

        try:

            answer = generate_answer(
                question,
                memories,
            )

        except Exception as error:

            answer = f"Answer generation failed: {error}"

    # --------------------------------------
    # Step 4: Check answer generation status
    # --------------------------------------

    answer_lower = str(answer).lower()

    error_indicators = [
        "ollama did not respond",
        "could not process ollama response",
        "answer generation failed",
        "timed out",
    ]

    answer_generated = bool(str(answer).strip()) and not any(
        indicator in answer_lower for indicator in error_indicators
    )

    # --------------------------------------
    # Step 5: Display result
    # --------------------------------------

    print("\nGenerated answer:")
    print(answer)

    print("\nLLM path used:", llm_path_used)
    print("Answer generated successfully:", answer_generated)

    # --------------------------------------
    # Step 6: Store result
    # --------------------------------------

    results.append(
        {
            "test_name": test["name"],
            "question": question,
            "retrieved_memories": len(memories),
            "llm_path_used": llm_path_used,
            "answer_generated": answer_generated,
            "generated_answer": answer,
        }
    )


# ==========================================
# 4. CREATE EVALUATION REPORT
# ==========================================

results_df = pd.DataFrame(results)

report_path = OUTPUT_DIR / "llm_evaluation.csv"

results_df.to_csv(
    report_path,
    index=False,
)


# ==========================================
# 5. DISPLAY FINAL SUMMARY
# ==========================================

print("\n==========================================")
print("          LLM EVALUATION SUMMARY")
print("==========================================")

print("Total tests:", len(results_df))

if not results_df.empty:

    llm_tests = int(results_df["llm_path_used"].sum())

    successful_answers = int(results_df["answer_generated"].sum())

    print("Tests using LLM path:", llm_tests)

    print(
        "Successfully generated answers:",
        f"{successful_answers}/{len(results_df)}",
    )

    print("\nManual review is required to assess:")
    print("- Factual correctness")
    print("- Chronological accuracy")
    print("- Completeness of event descriptions")
    print("- Whether unsupported assumptions were avoided")

print("\nEvaluation report saved to:")
print(report_path)

print("\nLLM evaluation completed.")
