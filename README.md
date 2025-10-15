`markdown
# Semantic Search with Hybrid Retrieval and FLAN-T5

This project implements a semantic search engine that combines *BM25* and *dense embeddings* (via *Sentence Transformers) to provide accurate, context-aware search results. The model also uses the **FLAN-T5* language model to synthesize an answer based on the retrieved documents.

## Features

- *Hybrid Retrieval*: Combines BM25 (traditional bag-of-words retrieval) and dense embeddings (semantic search) for better performance.
- *FLAN-T5*: Uses the FLAN-T5 model to generate concise, human-like answers based on the retrieved documents.
- *Interactive Console*: Allows users to input questions and receive answers with citations from the source documents.
- *Customizable Parameters*: You can tweak parameters like the number of top results (TOP_K), weight for dense embeddings (ALPHA), and BM25 penalty (BM25_PENALTY).

## Requirements

Before running the code, make sure you have the following Python libraries installed:

- torch
- transformers
- sentence-transformers
- rank-bm25
- sklearn
- numpy

You can install them using pip:

bash
pip install torch transformers sentence-transformers rank-bm25 scikit-learn numpy
`

Additionally, you will need a pre-computed *embedding JSON file* containing document embeddings and metadata. You can generate this JSON file using the sentence-transformers library or use one from an existing dataset.

## File Structure

plaintext
├── semantic_search_console.py       # The main script for interactive search
├── docs_embeddings.json             # Embedding JSON file (requires pre-computed embeddings)


## Configuration

The script has a few configurable parameters:

* EMBED_FILE: Path to the JSON file containing document embeddings.
* LLM_MODEL: The model to use for FLAN-T5 (default: google/flan-t5-small).
* TOP_K: Number of top results to retrieve (default: 5).
* ALPHA: Weight for dense embeddings (between 0 and 1, default: 0.6).
* BM25_PENALTY: Penalty for BM25 scores in the hybrid model (default: 1.0).
* MAX_SUMMARY_TOKENS: Maximum tokens for the FLAN-T5 model’s answer (default: 200).

## How to Use

1. *Prepare your embeddings JSON file*:
   The embedding file (docs_embeddings.json) should contain a list of dictionaries, each with:

   * text: The document chunk text.
   * doc_name: The document name or identifier.
   * embedding: The embedding vector for the document chunk.

2. *Run the Script*:
   Execute the semantic_search_console.py script:

   bash
   python semantic_search_console.py
   

3. *Interact with the Console*:
   Once the script is running, you can enter a query, and it will:

   * Retrieve the top TOP_K relevant document chunks using a hybrid BM25 + Dense approach.
   * Use the FLAN-T5 model to synthesize an answer based on the retrieved chunks.
   * Display the answer and the source documents.

   Example:

   plaintext
   Enter your question (or 'exit'): What is the capital of France?

   Retrieved (top chunks):
   [1] doc: europe_history  chunk_id: 123
       Paris is the capital of France, located in northern France...

   [2] doc: france_geography  chunk_id: 124
       The capital of France is Paris, situated on the banks of the Seine river...

   Synthesizing answer (LLM)...

   ===== ANSWER =====
   The capital of France is Paris, located in the northern part of the country, along the Seine river.

   Sources:
    - europe_history
    - france_geography
   

4. *Exit*:
   Type exit or quit to stop the program.

## How It Works

1. *Load Embeddings*:
   The script loads the pre-computed embeddings from the JSON file, along with metadata such as document names and chunk IDs.

2. *Hybrid Search*:
   For each query, the script performs a hybrid search combining BM25 and dense embeddings (cosine similarity). The scores from both methods are normalized and combined based on the ALPHA parameter.

3. *Answer Synthesis*:
   The top document chunks retrieved from the hybrid search are passed to the FLAN-T5 model, which generates a concise answer, citing the sources used.

4. *Display Results*:
   The retrieved text snippets and the synthesized answer, along with the source document names, are displayed in the console.

## Example

bash
python semantic_search_console.py
```

```plaintext
Loading embedding model...
Loading FLAN-T5 model (from cache)...
Models loaded.

Enter your question (or 'exit'): What is the capital of France?

Retrieved (top chunks):
[1] doc: europe_history  chunk_id: 123
    Paris is the capital of France, located in northern France...
[2] doc: france_geography  chunk_id: 124
    The capital of France is Paris, situated on the banks of the Seine river...

Synthesizing answer (LLM)...
===== ANSWER =====
The capital of France is Paris, located in the northern part of the country, along the Seine river.

Sources:
 - europe_history
 - france_geography


## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

* [Sentence Transformers](https://www.sbert.net/) for providing easy access to pretrained models for embedding-based semantic search.
* [FLAN-T5](https://huggingface.co/google/flan-t5-small) for offering a powerful language model for answer synthesis.
* [Rank-BM25](https://github.com/dorianbrown/rank-bm25) for implementing the BM25 retrieval algorithm.


```
