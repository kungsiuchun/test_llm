# RAG Coding Assistant with LM Studio

A Python-based coding assistant that uses Retrieval-Augmented Generation (RAG) to answer questions about code snippets using LM Studio's local LLM API.

## Features

- 🔒 **Local LLM Integration**: Uses LM Studio for local, private LLM inference
- 📚 **Vector-based Retrieval**: Efficiently finds relevant code snippets using embeddings
- 💬 **Context-aware Assistance**: Provides coding help with relevant context from your codebase
- ⚙️ **Configurable**: Easy setup via environment variables
- 🖥️ **Simple CLI**: Command-line interface for interactive coding assistance

## Prerequisites

- Python 3.8 or higher
- [LM Studio](https://lmstudio.ai/) running locally
- Hugging Face account (for embedding models)
- Required Python packages (see Installation)

## Installation

1. **Clone or download this project**

2. **Install required packages**:
   ```bash
   pip install llama-index-core llama-index-embeddings-huggingface requests python-dotenv
   ```

3. **Install LM Studio**:
   - Download from [lmstudio.ai](https://lmstudio.ai/)
   - Start LM Studio and ensure the local server is running
   - Load your preferred model (e.g., Google Gemma-3-4B)

4. **Set up environment variables**:
   Create a `.env` file in the project root:
   ```env
   LM_STUDIO_API_URL=http://localhost:1234/v1/chat/completions
   LM_STUDIO_API_KEY=your-api-key-here
   LM_STUDIO_MODEL=google/gemma-3-4b:2
   SNIPPETS_FILE=code_snippets.txt
   ```

## Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `LM_STUDIO_API_URL` | LM Studio API endpoint | `http://localhost:1234/v1/chat/completions` |
| `LM_STUDIO_API_KEY` | LM Studio API key | `sk-lm-Hzi4rU2R:bngYSnhtLQT5E6ttxzpW` |
| `LM_STUDIO_MODEL` | Model identifier | `google/gemma-3-4b:2` |
| `SNIPPETS_FILE` | Path to code snippets file | `code_snippets.txt` |

### Code Snippets File Format

The `code_snippets.txt` file should contain code examples in the following format:

```
# Description of the code snippet
def function_name(parameters):
    # Implementation
    return result

# Another code snippet
class ClassName:
    def method(self):
        # Implementation
        pass
```

## Usage

1. **Prepare your code snippets**:
   - Edit `code_snippets.txt` with relevant code examples
   - Each snippet should have a descriptive comment header

2. **Run the coding assistant**:
   ```bash
   python coding_agent.py
   ```

3. **Ask questions**:
   ```
   Ask me about the code snippets: How do I calculate the sum of two numbers?
   ```

4. **Exit the application**:
   Type `exit` or `quit` to close the assistant

## Example Session

```
Ask me about the code snippets: How do I calculate the sum of two numbers?

Here's a simple Python function to calculate the sum of two numbers:

```python
def add(a, b):
    return a + b

# Example usage
result = add(5, 3)
print(result) # Output: 8
```

This function takes two parameters `a` and `b`, adds them together, and returns the result.
```

## Technical Architecture

### RAG Pipeline

1. **Document Loading**: Code snippets are loaded from `code_snippets.txt`
2. **Embedding**: Text is converted to vectors using BAAI/bge-small-en-v1.5
3. **Indexing**: Vectors are stored in a VectorStoreIndex
4. **Retrieval**: User queries are embedded and matched against stored vectors
5. **Generation**: Retrieved context is combined with user query for LLM response

### Components

- **LlamaIndex**: Document loading, indexing, and retrieval
- **HuggingFace Embeddings**: Text vectorization
- **LM Studio API**: Local LLM inference
- **Requests**: HTTP client for API communication

## Customization

### Changing Embedding Models

Modify the embedding model in `coding_agent.py`:

```python
Settings.embed_model = HuggingFaceEmbedding(model_name="your-model-name")
```

### Modifying Retrieval Parameters

Adjust the number of retrieved snippets:

```python
retriever = index.as_retriever(similarity_top_k=4)  # Change 4 to desired number
```

### Customizing Prompt Templates

Edit the prompt template in the `lm_studio_chat` function:

```python
prompt = (
    "Your custom prompt template here...\n\n"
    f"Context:\n{context}\n\n"
    f"Question:\n{user_question}\n\n"
    "Answer:"
)
```

## Troubleshooting

### Common Issues

**LM Studio Connection Error**:
- Ensure LM Studio is running
- Check the API URL in `.env`
- Verify the port number matches LM Studio settings

**Embedding Model Issues**:
- Check internet connection for model downloads
- Verify Hugging Face token if required
- Try a different embedding model

**Empty Results**:
- Check `code_snippets.txt` format
- Ensure snippets contain relevant keywords
- Increase `similarity_top_k` value

### Debug Mode

Add print statements to debug issues:

```python
print(f"Retrieved {len(nodes)} nodes")
for i, node in enumerate(nodes):
    print(f"Node {i}: {node.get_content()[:100]}...")
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Dependencies

- `llama-index-core`: Document indexing and retrieval
- `llama-index-embeddings-huggingface`: HuggingFace embeddings
- `requests`: HTTP client
- `python-dotenv`: Environment variable management

## Support

For issues and questions:
- Check the troubleshooting section
- Review LM Studio documentation
- Open an issue on GitHub