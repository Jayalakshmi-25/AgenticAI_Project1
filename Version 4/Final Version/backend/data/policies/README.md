# Policy PDF input

Put each PDF in one of these intent folders before running the ingestion command:

```text
backend/data/policies/
├── order/
├── product/
├── returns/
├── loyalty/
└── policy/
```

The folders correspond to the five chat intents. The ingester extracts text page by
page, chunks it, stores vectors in the persistent Chroma database, and writes the
generated vectors to `backend/data/embedding.npy`. Source PDFs and generated data
are intentionally excluded from version control.

From the `backend` directory, build or refresh the index with:

```shell
python scripts/ingest_policies.py
```

At query time, `POLICY_RAG_MODEL` selects `semantic`, `keyword`, or `hybrid`
retrieval (default: `hybrid`). Semantic retrieval uses the Chroma vectors;
keyword retrieval uses TF-IDF over the indexed text; hybrid retrieval fuses both
rankings. SQLite policy records remain available as a fallback when no PDF index
exists.
