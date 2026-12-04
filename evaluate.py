import csv
import json
import os
import time

from embedder import create_query_embedding
from vector_store import search, count_chunks
from llm import generate_answer, NOT_FOUND_MESSAGE

# Must be the same value you use in app.py
MIN_SIMILARITY = 0.20

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
QUESTIONS_FILE = os.path.join(BASE_DIR, "test_questions.json")
RESULTS_FILE = os.path.join(BASE_DIR, "evaluation_results.csv")


def contains_keywords(text, keywords):
    """True if every keyword appears in the text (ignoring capital letters)."""
    text = text.lower()
    return all(k.lower() in text for k in keywords)


def run_one_test(test):
    """Run a single test question and return a dictionary of results."""

    start = time.time()

    query_embedding = create_query_embedding(test["question"])
    matches = search(query_embedding, n_results=3, source=test["source"])

    best_score = matches[0]["score"] if matches else 0

    # Same decision logic as the chatbot in app.py
    if best_score < MIN_SIMILARITY:
        answer = NOT_FOUND_MESSAGE
    else:
        answer = generate_answer(test["question"], matches)

    seconds = round(time.time() - start, 1)

    refused = NOT_FOUND_MESSAGE in answer

    if test["answerable"]:
        # Retrieval: did any of the top 3 chunks contain the keywords?
        retrieved_ok = any(
            contains_keywords(m["text"], test["keywords"]) for m in matches
        )
        # Answer: does the answer contain the keywords?
        answer_ok = (not refused) and contains_keywords(answer, test["keywords"])
        # Refusal check does not apply
        refusal_ok = ""
    else:
        retrieved_ok = ""
        answer_ok = ""
        # For unanswerable questions, a correct result is a refusal
        refusal_ok = refused

    return {
        "question": test["question"],
        "answerable": test["answerable"],
        "best_similarity": round(best_score, 2),
        "retrieval_correct": retrieved_ok,
        "answer_correct": answer_ok,
        "correctly_refused": refusal_ok,
        "seconds": seconds,
        "answer": answer.replace("\n", " ")
    }


def main():

    if count_chunks() == 0:
        print("The database is empty. Upload and store a document first.")
        return

    with open(QUESTIONS_FILE, "r", encoding="utf-8") as f:
        tests = json.load(f)

    results = []

    for number, test in enumerate(tests, start=1):
        print(f"[{number}/{len(tests)}] {test['question']}")
        result = run_one_test(test)
        results.append(result)
        print(f"    time: {result['seconds']}s | answer: {result['answer'][:80]}")

    # Save everything to a CSV file
    with open(RESULTS_FILE, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    # ---------- Summary ----------

    answerable = [r for r in results if r["answerable"]]
    unanswerable = [r for r in results if not r["answerable"]]

    print("\n" + "=" * 50)
    print("EVALUATION SUMMARY")
    print("=" * 50)

    if answerable:
        retrieval = sum(1 for r in answerable if r["retrieval_correct"])
        accuracy = sum(1 for r in answerable if r["answer_correct"])
        print(f"Questions with answers in the document: {len(answerable)}")
        print(f"  Retrieval accuracy: {retrieval}/{len(answerable)} "
              f"({retrieval / len(answerable) * 100:.0f}%)")
        print(f"  Answer accuracy:    {accuracy}/{len(answerable)} "
              f"({accuracy / len(answerable) * 100:.0f}%)")

    if unanswerable:
        refused = sum(1 for r in unanswerable if r["correctly_refused"])
        print(f"Questions NOT in the document: {len(unanswerable)}")
        print(f"  Correctly refused: {refused}/{len(unanswerable)} "
              f"({refused / len(unanswerable) * 100:.0f}%)")

    average_time = sum(r["seconds"] for r in results) / len(results)
    print(f"Average response time: {average_time:.1f} seconds")
    print(f"\nFull results saved to: {RESULTS_FILE}")


if __name__ == "__main__":
    main()