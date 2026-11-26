from pathlib import Path
from contextlib import redirect_stdout
import io

import pandas as pd

from src.retrieve_memory import (
    get_all_memories,
    retrieve_memories,
)

from src.rag_pipeline import generate_answer

# ==========================================
# 1. PROJECT PATHS
# ==========================================

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD ALL STORED MEMORIES
# ==========================================

print("\nLoading stored memories...")

all_memories = get_all_memories()

print("Total available memories:", len(all_memories))


# ==========================================
# 3. DEFINE EVALUATION TESTS
# ==========================================

tests = [
    {
        "name": "Room 01 object retrieval",
        "question": "Which objects were detected in room_01?",
        "expected_filter": lambda m: (m["metadata"].get("video_id") == "room_01"),
        "expected_answer": ["book", "laptop"],
    },
    {
        "name": "Room 02 object retrieval",
        "question": "Which objects were detected in room_02?",
        "expected_filter": lambda m: (m["metadata"].get("video_id") == "room_02"),
        "expected_answer": [
            "book",
            "cell phone",
            "laptop",
            "mouse",
            "suitcase",
        ],
    },
    {
        "name": "Mouse location retrieval",
        "question": "Where was the mouse in room_02?",
        "expected_filter": lambda m: (
            m["metadata"].get("video_id") == "room_02"
            and m["metadata"].get("object") == "mouse"
        ),
        "expected_answer": ["top_center"],
    },
    {
        "name": "Suitcase first-seen retrieval",
        "question": "When was the suitcase first detected in room_02?",
        # Retrieve both suitcase event records.
        # The answer-generation function should identify
        # the first_seen event when answering the question.
        "expected_filter": lambda m: (
            m["metadata"].get("video_id") == "room_02"
            and m["metadata"].get("object") == "suitcase"
        ),
        "expected_answer": ["4.722"],
    },
    {
        "name": "Common objects across rooms",
        "question": "Which objects were detected in both rooms?",
        # Memories from both rooms are required
        # to compare their detected object categories.
        "expected_filter": lambda m: (
            m["metadata"].get("video_id")
            in [
                "room_01",
                "room_02",
            ]
        ),
        "expected_answer": ["book", "laptop"],
    },
    {
        "name": "Undetected object handling",
        "question": "Was a television detected in room_01?",
        "expected_filter": lambda m: (m["metadata"].get("video_id") == "room_01"),
        "expected_answer": ["no television detection record"],
    },
]


# ==========================================
# 4. EVALUATE RETRIEVAL AND ANSWERS
# ==========================================

results = []

for test in tests:

    print("\n======================================")
    print("TEST:", test["name"])
    print("======================================")

    question = test["question"]

    # --------------------------------------
    # Find expected relevant memories
    # --------------------------------------

    expected_memories = [
        memory for memory in all_memories if test["expected_filter"](memory)
    ]

    expected_ids = {memory["id"] for memory in expected_memories}

    # --------------------------------------
    # Retrieve memories from the RAG system
    # --------------------------------------

    # Suppress detailed retrieval output in this report.

    with redirect_stdout(io.StringIO()):

        retrieved_memories = retrieve_memories(
            question,
            top_k=5,
        )

    retrieved_ids = {memory["id"] for memory in retrieved_memories}

    # --------------------------------------
    # Calculate retrieval metrics
    # --------------------------------------

    true_positive = len(expected_ids & retrieved_ids)

    false_positive = len(retrieved_ids - expected_ids)

    false_negative = len(expected_ids - retrieved_ids)

    precision = true_positive / len(retrieved_ids) if retrieved_ids else 0

    recall = true_positive / len(expected_ids) if expected_ids else 0

    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0

    # --------------------------------------
    # Generate RAG answer
    # --------------------------------------

    answer = generate_answer(
        question,
        retrieved_memories,
    )

    answer_lower = answer.lower()

    answer_passed = all(
        phrase.lower() in answer_lower for phrase in test["expected_answer"]
    )

    # --------------------------------------
    # Save individual test result
    # --------------------------------------

    result = {
        "test_name": test["name"],
        "question": question,
        "expected_memories": len(expected_ids),
        "retrieved_memories": len(retrieved_ids),
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "answer_passed": answer_passed,
        "generated_answer": answer,
    }

    results.append(result)

    # --------------------------------------
    # Display individual test result
    # --------------------------------------

    print("Expected memories:", len(expected_ids))
    print("Retrieved memories:", len(retrieved_ids))

    print("True positives:", true_positive)
    print("False positives:", false_positive)
    print("False negatives:", false_negative)

    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1-score:", round(f1, 4))

    print("Answer passed:", answer_passed)

    print("\nGenerated answer:")
    print(answer)


# ==========================================
# 5. GENERATE FINAL EVALUATION REPORT
# ==========================================

results_df = pd.DataFrame(results)

report_path = OUTPUT_DIR / "retrieval_rag_evaluation.csv"

results_df.to_csv(
    report_path,
    index=False,
)


# ==========================================
# 6. DISPLAY EVALUATION SUMMARY
# ==========================================

print("\n======================================")
print("       RAG EVALUATION SUMMARY")
print("======================================")

print("Total tests:", len(results_df))

print(
    "Average precision:",
    round(results_df["precision"].mean(), 4),
)

print(
    "Average recall:",
    round(results_df["recall"].mean(), 4),
)

print(
    "Average F1-score:",
    round(results_df["f1_score"].mean(), 4),
)

passed = int(results_df["answer_passed"].sum())

print(f"Answer checks passed: {passed}/{len(results_df)}")


# ==========================================
# 7. SAVE AND CONFIRM REPORT
# ==========================================

print("\nEvaluation report saved to:")
print(report_path)

print("\nRAG evaluation completed successfully.")
