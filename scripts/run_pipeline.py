"""Run the full pipeline and write results to artifacts/.

Usage: python scripts/run_pipeline.py [--min-cluster-size 40] [--min-samples 10]
First run takes roughly 10 to 20 minutes on a laptop CPU (mostly the
sentiment model). Embeddings and sentiment scores are cached afterwards.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aspects import pipeline  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-cluster-size", type=int, default=40)
    ap.add_argument("--min-samples", type=int, default=10)
    ap.add_argument("--limit", type=int, default=None, help="only use the first N reviews (quick try; overwrites artifacts/)")
    a = ap.parse_args()
    pipeline.run(a.min_cluster_size, a.min_samples, a.limit)
