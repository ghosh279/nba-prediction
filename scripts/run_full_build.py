# download all seasons then train and test the model
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(cmd):
    print("\n>>>", " ".join(cmd))
    subprocess.check_call(cmd, cwd=ROOT)


def main():
    run([sys.executable, "-m", "src.build_all_seasons", "--pause", "1.0"])
    run([sys.executable, "-m", "src.train_pipeline"])


if __name__ == "__main__":
    main()