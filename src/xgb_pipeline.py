import subprocess
import sys

from xgb_config import TRANSLATED_DIR, TRANSLATED_GLOB

def run_module(module_name):
    subprocess.run(
        [sys.executable, "-m", module_name],
        check=True,
    )

def main():
    from data_pipeline.preprocessing.xgb_dataset import prepare_all
    prepare_all()

    run_module("data_pipeline.preprocessing.xgb_split")
    run_module("models.xgb_tune")
    run_module("training.xgb_train")

if __name__ == "__main__":
    main()
