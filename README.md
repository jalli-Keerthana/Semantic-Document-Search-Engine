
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

### OpenAI Embedding Pseudocode

1. Provide the input text.
2. Send the text to the OpenAI embedding API.
3. Receive the numerical embedding vector.
4. Store the vector with its document metadata.
5. Compare the query vector with stored vectors.

### Gemini Embedding Pseudocode

1. Provide the input text.
2. Send the text to the Gemini embedding API.
3. Receive the numerical embedding vector.
4. Store the vector with its document metadata.
5. Compare the query vector with stored vectors.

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

## 8. Vector Database Concepts

A vector database stores numerical embeddings and associated metadata.

### Metadata

Metadata contains information such as:
- Document ID
- Title
- Category
- Date

### Vector Content

Vector content contains numerical representations generated from text using an embedding model.

Both are useful for retrieving relevant documents efficiently.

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

## 12. Conclusion

The project demonstrates how semantic search works using text embeddings, vector representations and similarity calculations. It provides a simple local document search application using Python and Sentence Transformers.
