import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description='Train patch classifier (stub)')
    parser.add_argument('--data', type=str, required=False, help='Path to training data')
    _ = parser.parse_args()
    print('Training stub - implement data loading and training loop')


if __name__ == '__main__':
    main()
