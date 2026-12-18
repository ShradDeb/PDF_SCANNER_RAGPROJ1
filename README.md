# Folio — PDF Question Answering with RAG

Folio is a document question-answering application built using Retrieval-Augmented Generation (RAG). It allows users to upload a PDF, ask questions in natural language, and receive answers grounded in relevant passages from the document, along with source references and page numbers.

The motivation behind this project was to explore how language models can work with information beyond their training data without requiring fine-tuning or paid API services. The entire pipeline runs within Google Colab using publicly available models from Hugging Face, making it an accessible starting point for experimenting with semantic search and document-based question answering.

## Features

- Upload and process text-based PDFs, including technical manuals, research papers, and lecture notes.
- Extract text while preserving the original PDF page numbers.
- Split documents into overlapping, token-aware chunks.
- Generate semantic embeddings and rank relevant passages using cosine similarity.
- Generate context-grounded answers using a locally executed language model.
- Display retrieved passages, similarity scores, and source references for verification.
- Adjust the number of retrieved passages through an interactive Gradio interface.
- Support GPU inference with a smaller CPU fallback model, without requiring an API key.

## System Architecture

The application consists of two stages: document indexing and question answering.

```mermaid
flowchart TD
    A[Upload PDF] --> B[Extract text by page]
    B --> C[Token-aware chunking]
    C --> D[MiniLM embeddings]
    D --> E[In-memory vector index]
    F[User question] --> G[Query embedding]
    G --> H[Cosine similarity search]
    E --> H
    H --> I[Top-K relevant passages]
    I --> J[Qwen language model]
    F --> J
    J --> K[Answer with source references]
    I --> L[Retrieved evidence and scores]
```

During indexing, the PDF is converted into overlapping text chunks and each chunk is represented as a normalized 384-dimensional embedding. When a question is submitted, the same embedding model converts it into a vector. Cosine similarity is used to identify the most relevant chunks, which are passed to the language model with instructions to answer using the retrieved evidence. The original passages are displayed alongside the answer to make the retrieval process inspectable.

## Technology Stack

| Component | Technology |
| --- | --- |
| Programming language | Python |
| Execution environment | Google Colab |
| PDF extraction | pypdf |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Language model (GPU) | `Qwen/Qwen2.5-1.5B-Instruct` |
| Language model (CPU) | `Qwen/Qwen2.5-0.5B-Instruct` |
| Model inference | Hugging Face Transformers, PyTorch |
| Vector storage and retrieval | NumPy, cosine similarity |
| User interface | Gradio |

## Getting Started

### Running the notebook in Google Colab

1. Download [`Folio_Free_PDF_RAG_Colab.ipynb`](Folio_Free_PDF_RAG_Colab.ipynb) from this repository.
2. Open [Google Colab](https://colab.research.google.com/) and select **File > Upload notebook**.
3. Under **Runtime > Change runtime type**, select a GPU such as T4 if available. The notebook automatically falls back to a smaller model when running on CPU.
4. Run the notebook cells in order through **Launch the Gradio interface**. The first cells install dependencies and download the model weights.
5. Open the temporary Gradio link and sign in with the credentials printed by the notebook. Upload a PDF, click **Process PDF**, and enter a question.

An alternative direct-upload cell is included for testing the pipeline without launching the Gradio interface.

No OpenAI API key or paid inference credits are required. Internet access is needed for the initial package installation and model downloads. Free Colab compute availability may vary.

## Example Usage

Upload a technical manual and ask:

> How do I configure authentication?

The application retrieves relevant passages describing the configuration process and supplies them to the language model. The generated answer references source IDs, while the evidence panel shows the corresponding text, PDF pages, and similarity scores.

Other use cases include reviewing academic papers, exploring lecture notes, and searching lengthy technical documentation.

## Retrieval Configuration

| Parameter | Default |
| --- | ---: |
| Chunk size | 200 embedding tokens |
| Chunk overlap | 35 embedding tokens |
| Embedding dimensions | 384 |
| Top-K results | 5 |
| Minimum cosine similarity | 0.20 |

The retrieval settings are starting points rather than optimized values. Chunk size, overlap, and similarity threshold can be adjusted in the notebook to study their effect on retrieval quality and answer relevance.

## Limitations

- The current version supports PDFs with selectable text. Scanned documents require OCR preprocessing, and charts or complex tables may not be extracted accurately.
- The in-memory index is temporary and is lost when the Colab runtime restarts.
- Smaller local language models may occasionally omit citations or generate inaccurate statements. The retrieved evidence should always be checked against the original document.
- CPU inference is slower, and free GPU availability is not guaranteed.
- The temporary Gradio interface is password-protected but uses a public relay; confidential documents should not be uploaded through it.

The notebook has been syntax-checked. Full model loading, inference, and systematic retrieval evaluation remain to be validated in Colab.

## Future Work

- Introduce persistent vector storage with FAISS or ChromaDB and support for multiple documents.
- Combine semantic similarity with keyword-based retrieval and cross-encoder reranking.
- Add OCR and improve extraction of tables and figures.
- Evaluate retrieval precision and recall, answer faithfulness, and end-to-end latency using a labeled question-answer dataset.
- Explore alternative embedding models and lightweight language models to compare quality and computational cost.

## Author

**Shraddha Debata**  
M.S. in Artificial Intelligence, San José State University  
[GitHub](https://github.com/ShradDeb)

## References

- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401)
- [Sentence Transformers — all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/)
- [Gradio](https://www.gradio.app/)
