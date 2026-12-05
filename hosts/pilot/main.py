import json
import argparse
import sys
from pathlib import Path

# The shared RLT package lives at the repository root.
sys.path.append(str(Path(__file__).resolve().parents[2]))

from trainer import train

def main():
    args = setup_parser().parse_args()
    param = load_json(args.config)
    args = vars(args) # Converting argparse Namespace to a dict.
    args.update(param) # Add parameters from json

    train(args)

def load_json(setting_path):
    with open(setting_path) as data_file:
        param = json.load(data_file)
    return param

def setup_parser():
    parser = argparse.ArgumentParser(description='Train L2P, DualPrompt or CODA-Prompt, optionally with the RLT routed loss.')
    parser.add_argument('--config', type=str, required=True,
                        help='Json file of settings.')
    return parser

if __name__ == '__main__':
    main()
