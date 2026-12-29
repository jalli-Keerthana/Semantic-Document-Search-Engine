# Week 03 - Semantic Document Search Engine

## 1. Project Overview

The Semantic Document Search Engine is a Python-based application that searches workshop descriptions based on their meaning rather than relying only on exact keyword matching.

It uses text embeddings and cosine similarity to identify relevant documents for user queries.

## 2. Dataset

The project contains 8 fictional workshop records.

Each record includes:
- Workshop ID
- Title
- Category
- Date
- Description

## 3. Technologies Used

- Python 3.10
- Sentence Transformers
- NumPy
- Cosine Similarity
- Euclidean Distance
- CSV

## 4. Text Embeddings

The project uses the all-MiniLM-L6-v2 Sentence Transformer model to convert workshop descriptions and search queries into numerical vectors.

These vectors represent the semantic meaning of the text.

### Lexical Search vs Semantic Search

Example paraphrases:

| Search Query | Workshop Description |
|---|---|
| Learn AI and machine learning | Introduction to Artificial Intelligence and ML |
| Build intelligent computer applications | Introduction to Artificial Intelligence and ML |

Lexical search relies on matching exact words. It may fail when two sentences have similar meanings but use different words.

Semantic search uses embeddings to understand the meaning of text and identify related content even when the wording differs.

### OpenAI Embedding Pseudocode

1. Select an OpenAI embedding model.
2. Provide the workshop text.
3. Send the text to the OpenAI embedding API.
4. Receive the numerical embedding vector.
5. Store the vector with document metadata, including the selected model name.
6. Generate query embeddings using the same model.
7. Compare query and document vectors.

Example index metadata:

`{"model": "OpenAI embedding model", "document_id": "W01"}`

### Gemini Embedding Pseudocode

1. Select a Gemini embedding model.
2. Provide the workshop text.
3. Send the text to the Gemini embedding API.
4. Receive the numerical embedding vector.
5. Store the vector with document metadata, including the selected model name.
6. Generate query embeddings using the same model.
7. Compare query and document vectors.

Example index metadata:

`{"model": "Gemini embedding model", "document_id": "W01"}`

Note: OpenAI and Gemini are described conceptually. The implemented application uses a local Sentence Transformer model.

## 5. Vector Space and Similarity Metrics

Three two-dimensional vectors are used:

A = (1, 0)  
B = (1, 1)  
C = (0, 1)

### Cosine Similarity

Cosine similarity measures the angle between two vectors.

Results:
- A vs B = 0.7071
- A vs C = 0.0000

### Euclidean Distance

Euclidean distance measures the straight-line distance between two vectors.

Results:
- A to B = 1.0000
- A to C = 1.4142

### Comparison

- Under cosine similarity, B is closer to A than C.
- Under Euclidean distance, B is also closer to A than C.
- Therefore, B is the closest vector to A under both metrics.

## 6. Semantic Search Implementation

The application:

1. Loads the workshop dataset.
2. Generates embeddings for descriptions.
3. Converts the search query into an embedding.
4. Calculates cosine similarity.
5. Sorts results by similarity score.
6. Displays relevant workshops.

A similarity threshold of 0.30 is used to filter unrelated results.

## 7. Evaluation Results

Four test cases were executed.

| Test | Result | Status |
|---|---|---|
| Chatbots and NLP | Artificial Intelligence Applications | PASS |
| Business reports | Data Analytics with Excel | PASS |
| Web development | Modern Web Development | PASS |
| Unrelated query | No relevant result | PASS |

Total tests: 4  
Passed: 4  
Failed: 0

### Semantic Search Query Evaluation

The following are additional queries to execute and evaluate:

| Query | Expected Relevant Result | Display Decision |
|---|---|---|
| Learn about artificial intelligence | Artificial Intelligence Applications | Yes, if score is at least 0.30 |
| Improve business reporting skills | Data Analytics with Excel | Yes, if score is at least 0.30 |
| Learn to create websites | Modern Web Development | Yes, if score is at least 0.30 |
| Cooking recipes and food preparation | No relevant result expected | No, if score is below 0.30 |

Note: These are additional evaluation examples. Actual highest-scoring results and display decisions must be recorded after executing the queries.

## 8. Vector Database Concepts

A vector database stores numerical embeddings and associated metadata.

### Metadata

Metadata contains information such as:
- Document ID
- Title
- Category
- Date
- Embedding model name

### Vector Content

Vector content contains numerical representations generated from searchable text using an embedding model.

For example, workshop descriptions can be converted into vectors and stored for similarity-based retrieval.

Metadata supports filtering and identification, while vector content supports semantic search.

## 9. Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

## 10. Run the Application

```bash
python main.py
```

Enter a search query when prompted.

Type `exit` to close the application.

## 11. Key Observations

- Semantic search can identify related meanings even when exact keywords differ.
- Cosine similarity helps rank documents based on semantic similarity.
- Unrelated queries can be filtered using a similarity threshold.
- Embeddings represent text as numerical vectors.
- Metadata helps organize and filter stored documents.

## 12. Conclusion

The project demonstrates how semantic search works using text embeddings, vector representations and similarity calculations. It provides a simple local document search application using Python and Sentence Transformers.
