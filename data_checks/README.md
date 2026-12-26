# Data checks

`data_checks.py` counts, for the five follow-up datasets and Indonesian SA, the texts cut at 64 and 256 tokens by the IndoBERT and XLM-R tokenisers, texts that are empty or have no character features, tied nearest neighbours, candidate-group sizes, twins per class and solver convergence. It also runs the cluster bootstrap for Indonesian SA. `data_checks_results.json` holds the output, aggregates only.

    pip install transformers==5.20.2 sentencepiece protobuf tiktoken threadpoolctl
    PYTHONPATH=code python data_checks/data_checks.py
