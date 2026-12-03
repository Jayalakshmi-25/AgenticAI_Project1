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
