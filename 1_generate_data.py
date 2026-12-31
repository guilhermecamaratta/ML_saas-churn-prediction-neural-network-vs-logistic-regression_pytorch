"""One year of synthetic SaaS accounts, daily activity and subscription events."""

import argparse
import csv
import hashlib
import json
from datetime import date, timedelta

import torch

from configuration import CUSTOMERS, DAYS, DATA, PLANS, SEGMENTS, USAGE_COLUMNS, create_directories


def simulate(customers, days, seed):
    """Return the original cohort and observed telemetry for any simulation length."""
    torch.manual_seed(seed)
    torch.set_num_threads(8)
    start = date(2025, 1, 1)

    # 1. Give each company its own size and usage pattern.
    plan = torch.randint(0, 3, (customers,))
    segment = torch.randint(0, 4, (customers,))
    seats = torch.randint(3, 81, (customers,)).float()
    monthly_fee = seats * torch.tensor([19., 39., 69.])[plan]
    initial_tenure = torch.randint(1, 721, (customers,))
    weekly_usage = torch.rand(customers) < 0.22

    # The simulator knows more than the models: affinity and dissatisfaction stay hidden.
    # Training sees only observable signals such as sessions, payments and tickets.
    affinity = torch.rand(customers)
    engagement = 0.35 + 0.6 * torch.rand(customers)
    dissatisfaction = torch.zeros(customers)
    pending_tickets = torch.zeros(customers)
    last_usage = -initial_tenure.clone()
    never_used = torch.ones(customers, dtype=torch.bool)
    cancellation_day = torch.full((customers,), -1, dtype=torch.long)
    subscribed = torch.ones(customers, dtype=torch.bool)
    billing_day = torch.randint(0, 30, (customers,))

    # Store raw counts as integers. Data preparation converts them to floats.
    history = torch.zeros((customers, days, len(USAGE_COLUMNS)), dtype=torch.int32)
    for day in range(days):
        shock = (torch.rand(customers) < 0.009).float()
        recovery = (torch.rand(customers) < 0.035).float()
        dissatisfaction = (0.97 * dissatisfaction + 0.35 * shock - 0.12 * recovery).clamp(0, 1)
        engagement = (engagement + 0.012 * (affinity - engagement)
                       - 0.035 * dissatisfaction + 0.025 * torch.randn(customers)).clamp(0.02, 1)

        # A weekly customer can be healthy even when the product goes unused on weekends.
        weekend = (start + timedelta(days=day)).weekday() >= 5
        cadence = torch.where(weekly_usage, 0.28, 0.90)
        usage_probability = cadence * (0.25 + 0.75 * engagement) * (0.45 if weekend else 1.)
        logged_in = (torch.rand(customers) < usage_probability) & subscribed
        users = (1 + torch.poisson(seats * engagement * 0.3)).minimum(seats) * logged_in
        sessions = users + torch.poisson(users * 0.7)
        actions = torch.poisson(sessions * (0.4 + 2.4 * engagement))
        minutes = torch.poisson(sessions * (2 + 5 * engagement))
        features = torch.poisson(engagement * 5).clamp(max=12) * logged_in
        integrations = torch.floor((plan + 1) * engagement * 2) * subscribed
        opened = torch.poisson((0.015 + 0.09 * dissatisfaction) * subscribed)
        resolved = torch.binomial(pending_tickets + opened, torch.full((customers,), 0.25))
        pending_tickets = (pending_tickets + opened - resolved).clamp_min(0)
        renewal_today = ((day % 30) == billing_day) & subscribed
        failed = (torch.rand(customers) < (0.025 + 0.10 * dissatisfaction)) & renewal_today

        last_usage = torch.where(logged_in, day, last_usage)
        never_used &= ~logged_in
        days_inactive = day - last_usage
        history[:, day] = torch.stack([
            users, sessions, actions, minutes, features, integrations, opened,
            resolved, failed, days_inactive, never_used,
        ], dim=1).to(torch.int32)

        # 2. Draw a future cancellation event on the renewal date.
        # Engagement, billing and support affect the odds, with some randomness.
        # Scale inactivity by the usual cadence so a weekly break has a different meaning.
        adjusted_recency = days_inactive.float() / torch.where(weekly_usage, 7., 2.)
        logit = (-4.1 + 2.8 * (0.5 - engagement) + 1.7 * dissatisfaction
                 + 0.12 * adjusted_recency.clamp(max=15)
                 + 0.22 * pending_tickets.clamp(max=5) + 1.1 * failed.float()
                 + 0.35 * (affinity < 0.25).float())
        canceled = (torch.rand(customers) < torch.sigmoid(logit)) & renewal_today
        cancellation_day[canceled] = day
        subscribed &= ~canceled
        if (day + 1) % 60 == 0:
            print(f"Simulated {day + 1}/{days} days for {customers:,} accounts.", flush=True)

    return start, plan, segment, seats, monthly_fee, initial_tenure, cancellation_day, history


def generate(customers=CUSTOMERS, days=DAYS, seed=42):
    create_directories()
    manifest = DATA / "manifest.json"
    if manifest.exists():
        previous = json.loads(manifest.read_text(encoding="utf-8"))
        same_parameters = (previous["customers"], previous["days"], previous["seed"]) == (customers, days, seed)
        if same_parameters and all((DATA / name).exists() for name in previous["files"]):
            print("Reusing the existing CSV files for this experiment.", flush=True)
            return
        raise SystemExit("The data directory contains a different experiment. Use a separate copy for another size or seed.")

    start, plan, segment, seats, monthly_fee, initial_tenure, cancellation_day, history = simulate(customers, days, seed)
    dates = [(start + timedelta(days=d)).isoformat() for d in range(days)]
    # 3. Write the public dataset schema as UTF-8 CSV.
    with (DATA / "customers.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["customer_id", "plan", "segment", "seats", "monthly_fee", "signup_date"])
        for i in range(customers):
            writer.writerow([f"C{i + 1:06d}", PLANS[plan[i]], SEGMENTS[segment[i]],
                               int(seats[i]), f"{monthly_fee[i]:.2f}",
                               (start - timedelta(days=int(initial_tenure[i]))).isoformat()])

    with (DATA / "subscriptions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["customer_id", "date", "event"])
        for i in range(customers):
            identifier = f"C{i + 1:06d}"
            writer.writerow([identifier, (start - timedelta(days=int(initial_tenure[i]))).isoformat(), "start"])
            if cancellation_day[i] >= 0:
                writer.writerow([identifier, dates[int(cancellation_day[i])], "ended_without_renewal"])

    usage_rows = 0
    with (DATA / "daily_usage.csv").open("w", newline="", encoding="utf-8", buffering=4 * 1024 * 1024) as file:
        writer = csv.writer(file)
        writer.writerow(["customer_id", "date", *USAGE_COLUMNS])
        for i in range(customers):
            # Activity ends when the subscription ends.
            limit = int(cancellation_day[i]) + 1 if cancellation_day[i] >= 0 else days
            values = history[i, :limit].tolist()
            writer.writerows((f"C{i + 1:06d}", dates[d], *row) for d, row in enumerate(values))
            usage_rows += limit
            if (i + 1) % 10_000 == 0:
                print(f"CSV: {i + 1:,}/{customers:,} accounts, {usage_rows:,} usage rows.", flush=True)

    files = {}
    for name in ("customers.csv", "daily_usage.csv", "subscriptions.csv"):
        path = DATA / name
        summary = hashlib.file_digest(path.open("rb"), "sha256").hexdigest()
        files[name] = {"bytes": path.stat().st_size, "sha256": summary}
    manifest.write_text(json.dumps({
        "source": "All customer accounts and events are synthetic.",
        "customers": customers, "days": days, "seed": seed, "start": start.isoformat(),
        "usage_rows": usage_rows, "canceled_accounts": int((cancellation_day >= 0).sum()),
        "files": files, "generator_version": 1,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Dataset ready: {customers:,} distinct customers and {usage_rows:,} daily records.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--customers", type=int, default=CUSTOMERS)
    parser.add_argument("--days", type=int, default=DAYS)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.customers < 100 or args.days < 365:
        parser.error("Use at least 100 customers and 365 days to preserve the experimental periods.")
    generate(args.customers, args.days, args.seed)
