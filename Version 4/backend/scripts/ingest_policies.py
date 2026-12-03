import argparse
from pathlib import Path

from app.preprocessing import ingest_policy_pdfs
from app.database import initialize_database


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract, chunk, embed, and index policy PDFs in Chroma."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "policies",
        help="Directory containing one subdirectory per intent.",
    )
    args = parser.parse_args()

    initialize_database()
    pdf_count, chunk_count = ingest_policy_pdfs(args.input_dir)
    print(f"Indexed {pdf_count} PDFs as {chunk_count} chunks.")


if __name__ == "__main__":
    main()
