"""python -m scripts.run_factor_quality_experiment --manifest FILE --output NEW_DIR"""
import argparse
from certalpha.factor_quality_experiment import run_experiment


def main():
    parser = argparse.ArgumentParser(description='Source-bound factor preprocessing and combination comparison')
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    run_experiment(args.manifest, args.output)


if __name__ == '__main__':
    main()
