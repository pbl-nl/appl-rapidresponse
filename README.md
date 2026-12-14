# appl-rapidresponse

The Rapid Response pipeline links citations in the BLO report to source files,
extracts passages and facts, and builds embeddings.

## Run with Conda

From the repository root, create the Python 3.12 environment once.

```sh
conda env create -f environment.yml
```

On Apple silicon, if `conda info` reports `osx-64`, use
`conda env create --platform osx-arm64 -f environment.yml` instead.
This lets pip install native PyMuPDF and PaddlePaddle wheels.

Activate the environment and check that it can read the included report.
This prints citations without writing files or calling an API.

```sh
conda activate appl-rapidresponse
python src/00_cited_sentences.py --page 52
```

In PyCharm, select the existing Conda environment `appl-rapidresponse`
as the project interpreter. To find its path, run `python -c "import sys; print(sys.executable)"`
after activation.

## Run the pipeline

Run the local steps in order. Results go to `outputs/`. PaddleOCR downloads
its models on first use, including when running the OCR integration test.

```sh
python src/00_cited_sentences.py
python src/01_citation_map.py
python src/02_text_processing.py
```

### Configure Azure OpenAI or OpenAI

If you don't have a `.env` file, copy `.env.example` to `.env` in the repository
root. Keep credentials in the ignored `.env` file.

For **Azure OpenAI**, use the endpoint and key for the resource hosting both
deployments. Replace the example names with your Azure deployment names.
The chat deployment must support Chat Completions with strict JSON schema
structured outputs. The client uses the [Azure OpenAI v1 API](https://learn.microsoft.com/en-us/azure/foundry/openai/api-version-lifecycle)
without a dated API version.

```dotenv
OPENAI_PROVIDER=azure
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_API_KEY=your-resource-key
LLM_MODEL=your-chat-deployment
OPENAI_EMBEDDINGS_MODEL=your-embedding-deployment
```

For **OpenAI** (the default), set `OPENAI_PROVIDER=openai` and `OPENAI_API_KEY`.
Use model IDs for `LLM_MODEL` and `OPENAI_EMBEDDINGS_MODEL`.

Steps 3 and 4 send data to the selected provider and may incur charges.
Add `--dry-run` to either command to estimate the work without making API calls.
Step 3b runs locally. Rebuild embeddings before searching if you switch providers.

```sh
python src/03_extraction.py
python src/03b_recheck_flags.py
python src/04_embedding.py
```

## Tests

```sh
python -m unittest discover -s tests -v
```
