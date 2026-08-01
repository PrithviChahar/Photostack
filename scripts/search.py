"""Natural-language photo search from the command line.

Searches the CLIP index with a free-text query and prints the top matches
with score, category and path. Optionally filters by category.

Usage:
    python -m scripts.search "restaurant receipt from 2024" --k 5
    python -m scripts.search "beach vacation" --category travel
"""

import argparse
import sys
from pathlib import Path

from app.db import SessionLocal
from app.search import search


def main() -> int:
    parser = argparse.ArgumentParser(description="Search photos by natural language")
    parser.add_argument("query", help="free-text query, e.g. 'a receipt from a grocery store'")
    parser.add_argument("--k", type=int, default=5, help="number of results (default 5)")
    parser.add_argument("--category", default=None,
                        help="only return photos in this category (documents, receipts, ...)")
    args = parser.parse_args()

    db = SessionLocal()
    try:
        results = search(args.query, k=args.k, category=args.category, db=db)
    finally:
        db.close()

    if not results:
        print("no results")
        return 0
    print(f"{len(results)} results for '{args.query}'"
          + (f" (category={args.category})" if args.category else ""))
    for r in results:
        print(f"  {r['score']:.3f}  {r['category']:14s} {Path(r['path']).name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
