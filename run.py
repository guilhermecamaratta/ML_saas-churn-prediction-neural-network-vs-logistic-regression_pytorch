"""Run the whole experiment. Each numbered script also works independently."""

import argparse
import os
import subprocess
import sys

from configuration import CUSTOMERS, ROOT


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=["real", "synthetic"], default="real",
                        help="Run the real telecom comparison or the synthetic daily-sequence study.")
    parser.add_argument("--customers", type=int, default=CUSTOMERS)
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--gru-epochs", type=int, default=12)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = parser.parse_args()
    environment = dict(os.environ, PYTHONIOENCODING="utf-8")
    if args.study == "real":
        subprocess.run([sys.executable, "-u", "experiment_uci_churn.py"], cwd=ROOT,
                       env=environment, check=True)
        print("Finished. Open examples/uci_dashboard.html and README.md.")
        raise SystemExit(0)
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
