import argparse
from pathlib import Path

from ..configs import Config
from . import IndexBuilder


def main():
    config = Config()
    parser = argparse.ArgumentParser(description="Build and publish the Urusov hybrid index.")
    parser.add_argument("csv", type=Path, nargs="?", default=config.corpus_path)
    args = parser.parse_args()
    if not args.csv.is_file():
        parser.error(f"Corpus CSV not found: {args.csv}")
    count = IndexBuilder(config).build(args.csv)
    print(f"Indexed {count} passages under {config.index_alias}.")


if __name__ == "__main__":
    main()
