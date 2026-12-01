"""Dispatch frozen preprocessing functions; no reference masks are accepted."""
import argparse
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', choices=['sam', 'vista', 'nninteractive'])
    p.add_argument('--root', required=True, type=Path)
    args = p.parse_args()
    import reference_adapters as adapters
    if args.model == 'sam':
        from sam import sam
        sam(args.root.resolve())
    else:
        getattr(adapters, args.model)(args.root.resolve())


if __name__ == '__main__':
    main()
