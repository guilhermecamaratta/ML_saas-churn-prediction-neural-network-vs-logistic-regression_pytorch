"""Run the whole experiment. Each numbered script also works independently."""

import argparse
import os
import subprocess
import sys

from configuration import CUSTOMERS, ROOT


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--customers", type=int, default=CUSTOMERS)
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--gru-epochs", type=int, default=12)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    environment = dict(os.environ, PYTHONIOENCODING="utf-8")
    stages = [
        ["1_generate_data.py", "--customers", str(args.customers)],
        ["2_prepare_data.py"],
        ["3_train_models.py", "--batch", str(args.batch), "--gru-epochs", str(args.gru_epochs), "--device", args.device],
        ["4_predict_churn.py", "--device", args.device, "--batch", str(args.batch)],
        ["6_animate_network.py"],
        ["export_portfolio.py"],
    ]
    for stage in stages:
        print(f"\n--- {stage[0]} ---", flush=True)
        subprocess.run([sys.executable, "-u", *stage], cwd=ROOT, env=environment, check=True)
    print("\nFinished. Open results/dashboard.html to explore the experiment.")
