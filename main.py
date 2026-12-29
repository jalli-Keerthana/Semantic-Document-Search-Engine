
"""
Week 03 - Semantic Document Search Engine
Uses Sentence Transformers for local text embeddings.
"""

import csv
import math
import re
from datetime import date

import numpy as np
from sentence_transformers import SentenceTransformer, util


# --------------------------------------------------
# 1. PROJECT CONFIGURATION
# --------------------------------------------------

MODEL_NAME = "all-MiniLM-L6-v2"
SIMILARITY_THRESHOLD = 0.30


# --------------------------------------------------
# 2. FICTIONAL WORKSHOP DATA (8 RECORDS)
# --------------------------------------------------

workshops = [
    {
        "id": 1,
        "title": "Introduction to Python Programming",
        "category": "Programming",
        "date": "2027-01-10",
        "description": (
            "Learn Python programming, variables, loops, functions "
            "and problem solving through practical coding exercises."
        )
    },
    {
        "id": 2,
        "title": "Machine Learning Fundamentals",
        "category": "Artificial Intelligence",
        "date": "2027-01-12",
        "description": (
            "Understand machine learning algorithms, predictive models, "
            "training data and how computers learn patterns from data."
        )
    },
    {
        "id": 3,
        "title": "Modern Web Development",
        "category": "Web Development",
        "date": "2027-01-15",
        "description": (
            "Build websites using HTML, CSS and JavaScript. "
            "Learn webpage structure, styling and interactive design."
        )
    },
    {
        "id": 4,
        "title": "Artificial Intelligence Applications",
        "category": "Artificial Intelligence",
        "date": "2027-01-18",
        "description": (
            "Explore intelligent computer systems, natural language "
            "processing, chatbots and practical AI applications."
        )
    },
    {
        "id": 5,
        "title": "Database Management with SQL",
        "category": "Database",
        "date": "2027-01-20",
        "description": (
            "Learn relational databases, SQL queries, tables, "
            "data retrieval and database management."
        )
    },
    {
        "id": 6,
        "title": "Cybersecurity Essentials",
        "category": "Cybersecurity",
        "date": "2027-01-22",
        "description": (
            "Understand network security, online threats, "
            "data protection and safe computing practices."
        )
    },
    {
        "id": 7,
        "title": "Cloud Computing Basics",
        "category": "Cloud Computing",
        "date": "2027-01-25",
        "description": (
            "Learn cloud platforms, remote servers, cloud storage "
            "and internet-based computing services."
        )
    },
    {
        "id": 8,
        "title": "Data Analytics with Excel",
        "category": "Data Analytics",
        "date": "2027-01-28",
        "description": (
            "Analyze business information using Excel, spreadsheets, "
            "data visualization, charts and reports."
        )
    }
]


# --------------------------------------------------
# 3. TEXT EMBEDDINGS AND VECTOR INDEX
# --------------------------------------------------

def create_search_index(records, model):
    documents = [
        record["title"] + ". " + record["category"] + ". "
        + record["description"]
        for record in records
    ]

    vectors = model.encode(
        documents,
        convert_to_tensor=True,
        normalize_embeddings=True
    )

    # Store model information in index metadata.
    index_metadata = {
        "embedding_model": MODEL_NAME,
        "record_count": len(records),
        "fields": ["id", "title", "category", "date", "description"]
    }

    return vectors, index_metadata


# --------------------------------------------------
# 4. LEXICAL SEARCH
# --------------------------------------------------

def lexical_search(query, records):
    query_words = set(re.findall(r"\b\w+\b", query.lower()))
    results = []

    for record in records:
        text = (
            record["title"] + " " +
            record["category"] + " " +
            record["description"]
        ).lower()

        document_words = set(re.findall(r"\b\w+\b", text))
        score = len(query_words.intersection(document_words))

        results.append({
            "record": record,
            "score": score
        })

    return sorted(
        results,
        key=lambda item: item["score"],
        reverse=True
    )


# --------------------------------------------------
# 5. SEMANTIC SEARCH
# --------------------------------------------------

def semantic_search(query, records, model, vectors):
    query_vector = model.encode(
        query,
        convert_to_tensor=True,
        normalize_embeddings=True
    )

    scores = util.cos_sim(query_vector, vectors)[0]

    results = []

    for index, score in enumerate(scores):
        results.append({
            "record": records[index],
            "score": float(score)
        })

    return sorted(
        results,
        key=lambda item: item["score"],
        reverse=True
    )


# --------------------------------------------------
# 6. TWO-DIMENSIONAL VECTOR CALCULATIONS
# --------------------------------------------------

def calculate_cosine_similarity(vector_a, vector_b):
    dot_product = sum(
        a * b for a, b in zip(vector_a, vector_b)
    )

    magnitude_a = math.sqrt(sum(a * a for a in vector_a))
    magnitude_b = math.sqrt(sum(b * b for b in vector_b))

    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0

    return dot_product / (magnitude_a * magnitude_b)


def calculate_euclidean_distance(vector_a, vector_b):
    return math.sqrt(
        sum((a - b) ** 2 for a, b in zip(vector_a, vector_b))
    )


def demonstrate_vectors():
    print("\n" + "=" * 60)
    print("VECTOR SPACE AND SIMILARITY CALCULATIONS")
    print("=" * 60)

    A = (1, 0)
    B = (1, 1)
    C = (0, 1)

    print("\nVectors:")
    print("A =", A)
    print("B =", B)
    print("C =", C)

    print("\nCosine Similarity:")
    print("A vs B:", round(calculate_cosine_similarity(A, B), 4))
    print("A vs C:", round(calculate_cosine_similarity(A, C), 4))

    print("\nEuclidean Distance:")
    print("A to B:", round(calculate_euclidean_distance(A, B), 4))
    print("A to C:", round(calculate_euclidean_distance(A, C), 4))

    print("\nClosest point to A: B and C are equally distant.")


# --------------------------------------------------
# 7. EVALUATION TESTS
# --------------------------------------------------

def run_evaluation(records, model, vectors):
    test_cases = [
        {
            "query": "Which workshop teaches chatbots and natural language processing?",
            "expected": "Artificial Intelligence Applications"
        },
        {
            "query": "How can I study business information and prepare reports?",
            "expected": "Data Analytics with Excel"
        },
        {
            "query": "Learn to create web pages with structure and styling.",
            "expected": "Modern Web Development"
        },
        {
            "query": "Underwater basket weaving and ocean gardening.",
            "expected": "NO RELEVANT RESULT"
        }
    ]

    evaluation_results = []

    print("\n" + "=" * 60)
    print("SEMANTIC SEARCH EVALUATION")
    print("=" * 60)

    for number, test in enumerate(test_cases, start=1):
        results = semantic_search(
            test["query"], records, model, vectors
        )

        best_result = results[0]
        score = best_result["score"]

        if score >= SIMILARITY_THRESHOLD:
            actual = best_result["record"]["title"]
        else:
            actual = "NO RELEVANT RESULT"

        status = "PASS" if actual == test["expected"] else "FAIL"

        print(f"\nTest {number}")
        print("Query:", test["query"])
        print("Expected:", test["expected"])
        print("Actual:", actual)
        print("Similarity:", round(score, 4))
        print("Status:", status)

        evaluation_results.append({
            "test_number": number,
            "query": test["query"],
            "expected_result": test["expected"],
            "actual_result": actual,
            "similarity_score": round(score, 4),
            "status": status
        })

    # Save actual execution results, not prefilled pass statuses.
    with open(
        "evaluation.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as file:
        fieldnames = [
            "test_number",
            "query",
            "expected_result",
            "actual_result",
            "similarity_score",
            "status"
        ]

        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(evaluation_results)

    passed = sum(
        result["status"] == "PASS"
        for result in evaluation_results
    )

    print("\nEvaluation saved to evaluation.csv")
    print(f"Total tests: {len(evaluation_results)}")
    print(f"Passed: {passed}")
    print(f"Failed: {len(evaluation_results) - passed}")


# --------------------------------------------------
# 8. INTERACTIVE SEARCH
# --------------------------------------------------

def interactive_search(records, model, vectors):
    print("\n" + "=" * 60)
    print("SEMANTIC DOCUMENT SEARCH ENGINE")
    print("=" * 60)

    print("\nAvailable workshops:", len(records))
    print("Enter a search query or type 'exit' to stop.")

    while True:
        query = input("\nSearch: ").strip()

        if query.lower() == "exit":
            print("Thank you for using the search engine!")
            break

        if not query:
            print("Please enter a valid search query.")
            continue

        results = semantic_search(query, records, model, vectors)

        if results[0]["score"] < SIMILARITY_THRESHOLD:
            print("No relevant workshop found.")
            continue

        print("\nMatching workshops:")

        for result in results:
            if result["score"] < SIMILARITY_THRESHOLD:
                continue

            record = result["record"]

            print("\nTitle:", record["title"])
            print("Category:", record["category"])
            print("Date:", record["date"])
            print("Description:", record["description"])
            print("Similarity:", round(result["score"], 4))


# --------------------------------------------------
# 9. MAIN PROGRAM
# --------------------------------------------------

def main():
    print("=" * 60)
    print("WEEK 03 - SEMANTIC DOCUMENT SEARCH ENGINE")
    print("=" * 60)

    print("\nLoading embedding model:", MODEL_NAME)

    model = SentenceTransformer(MODEL_NAME)

    vectors, index_metadata = create_search_index(
        workshops, model
    )

    print("\nSearch index created successfully.")
    print("Index metadata:", index_metadata)

    demonstrate_vectors()

    # Compare lexical and semantic search for a paraphrase.
    comparison_query = (
        "How do computers understand language and create intelligent responses?"
    )

    print("\n" + "=" * 60)
    print("LEXICAL MATCH VS SEMANTIC MATCH")
    print("=" * 60)

    lexical_results = lexical_search(comparison_query, workshops)
    semantic_results = semantic_search(
        comparison_query, workshops, model, vectors
    )

    print("\nLexical top result:")
    print(lexical_results[0]["record"]["title"])

    print("\nSemantic top result:")
    print(semantic_results[0]["record"]["title"])
    print("Semantic score:", round(semantic_results[0]["score"], 4))

    print(
        "\nObservation: Lexical search depends on exact word overlap. "
        "Semantic search compares contextual meaning, so it can identify "
        "related descriptions even when their wording differs."
    )

    run_evaluation(workshops, model, vectors)

    interactive_search(workshops, model, vectors)


if __name__ == "__main__":
    main()
