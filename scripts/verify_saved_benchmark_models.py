"""Verify the already generated aggregate WP6a model summary before re-export."""
from hashlib import sha256
from pathlib import Path

def main():
    path = Path("outputs/publication_integration/temporal_alignment/wp6a/benchmark_models.csv")
    expected = "b08e488c5dbb6b298247a1d4fa72735931bbbd8566c27cad7c383a2741334997"
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("Canonical WP6a model summary digest mismatch")
    print("Verified existing aggregate summary; no new estimates.")

if __name__ == "__main__":
    main()
