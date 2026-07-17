import yaml
import argparse

class Config:
    def __init__(self, config_dict):
        for k, v in config_dict.items():
            if isinstance(v, dict):
                setattr(self, k, Config(v))
            else:
                setattr(self, k, v)

def load_config(path: str) -> Config:
    with open(path, 'r') as f:
        config_dict = yaml.safe_load(f)
    return Config(config_dict)

def get_args_and_config():
    parser = argparse.ArgumentParser(description="OVTAS pipeline configuration")
    parser.add_argument('--config', type=str, required=True, help="Path to yaml config file")
    args = parser.parse_args()
    config = load_config(args.config)
    return args, config
