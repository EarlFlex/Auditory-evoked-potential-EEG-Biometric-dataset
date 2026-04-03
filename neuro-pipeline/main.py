import argparse
import os
import yaml
from src.pipeline import EEGAnalysisPipeline


def parse_args():
    parser = argparse.ArgumentParser(description="EEG analysis pipeline")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config yaml")
    return parser.parse_args()


def load_config(config_path):
    # Resolve relative path to the directory where main.py is located
    base_dir = os.path.dirname(os.path.abspath(__file__))
    if not os.path.isabs(config_path):
        config_path = os.path.join(base_dir, config_path)

    print(f"Loading config from {config_path}")

    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    print("Config successfully loaded")
    return config


def main():
    print("Starting EEG pipeline")
    args = parse_args()
    print(f"Parsed CLI args: {args}")

    try:
        cfg = load_config(args.config)
    except Exception as e:
        print(f"Error loading config: {e}")
        raise

    pipeline = EEGAnalysisPipeline(cfg)

    try:
        report = pipeline.run()
    except Exception as e:
        print(f"Pipeline execution failed: {e}")
        raise

    print("\nPipeline run complete")
    print(report)


if __name__ == "__main__":
    main()
