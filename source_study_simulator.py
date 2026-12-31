"""Forward simulation for a separate B2B scenario. Each period lasts 30 days.

Four dated product snapshots per period represent trailing seven-day measurements.
The renewal decision is drawn after that period's observations. Only accounts
still active after renewal can receive a prediction for the next 30 days.
"""
import numpy as np


GROUPS = {
    "base": ["sessions", "generic_actions", "tickets_opened", "payment_failed", "seats"],
    "workflow": ["completed_workflows", "completions_per_session", "days_since_workflow"],
    "adoption": ["distinct_weekly_users_per_seat", "active_administrators"],
    "billing": ["days_past_due", "collection_attempts", "payment_recovered"],
    "support": ["open_critical_age_days", "critical_reopened", "repeat_issue_90d"],
}


def simulate(accounts=32000, periods=26, seed=202701):
    rng = np.random.default_rng(seed)
    seats = rng.integers(5, 101, accounts)
    affinity = rng.normal(0, .8, accounts)
    weekly = rng.random(accounts) < .25
    sponsor, distress, poor_fit = [np.zeros(accounts, dtype=bool) for _ in range(3)]
    end = np.full(accounts, periods + 1)
    debt, tries, ticket_age, idle = [np.zeros(accounts, dtype=int) for _ in range(4)]
    recent_issues = np.zeros((12, accounts), dtype=np.int8)
    history = np.zeros((accounts, 12, sum(map(len, GROUPS.values()))), dtype=np.float32)
    rows, ids, months = [], [], []

    def transition(state, enter, recover):
        u = rng.random(accounts)
        return np.where(state, u >= recover, u < enter)

    for period in range(periods):
        for week, elapsed in enumerate((9, 7, 7, 7)):
            sponsor = transition(sponsor, .008, .055)
            distress = transition(distress, .009, .09)
            poor_fit = transition(poor_fit, .018, .075)
            # A login can continue even when a team no longer completes its main workflow.
            share = 1 / (1 + np.exp(-(.5 + .5*affinity - 1.2*sponsor - .55*poor_fit)))
            users = rng.binomial(seats, share * np.where(weekly, .55, 1))
            admins = rng.binomial(1 + seats//35, np.where(sponsor, .10, .76))
            sessions = rng.poisson(users * np.exp(.15 + .28*rng.normal(size=accounts)))
            actions = rng.poisson(1.6*sessions)
            flows = rng.binomial(sessions, .35 * np.exp(-2.5*poor_fit - .65*sponsor))
            idle = np.where(flows > 0, 0, idle + elapsed)
            # An unpaid invoice starts at the first observation of a period.
            attempt = (debt > 0) | (week == 0)
            failed = attempt & (rng.random(accounts) < np.where(distress, .82, .035))
            recovered = (debt > 0) & attempt & ~failed
            debt = np.where(failed, np.where(debt > 0, debt+elapsed, 1), 0)
            tries = np.where(failed, tries+1, 0)
            # A reopened issue has a previous ticket in the same incident category.
            issue = rng.random(accounts) < (.012 + .095*poor_fit)
            repeated = issue & recent_issues.any(0)
            reopened = repeated & (ticket_age == 0) & (rng.random(accounts) < .55)
            remains = (ticket_age > 0) & (rng.random(accounts) < np.where(poor_fit, .84, .50))
            ticket_age = np.where(remains, ticket_age+elapsed, np.where(issue, 1, 0))
            recent_issues = np.roll(recent_issues, -1, axis=0)
            recent_issues[-1] = issue
            tickets = rng.poisson(.10 + .003*users) + issue
            slot = (4*period + week) % 12
            history[:, slot] = np.column_stack((sessions, actions, tickets, failed, seats, flows,
                flows/np.maximum(sessions,1), idle, users/seats, admins, debt, tries, recovered,
                ticket_age, reopened, np.maximum(recent_issues.sum(0)-1,0)))
        # Unobserved business conditions affect renewal; no later outcome is used
        # to fabricate any earlier product, support or billing measurement.
        log_odds = (-4.25 - .45*affinity + 1.10*poor_fit + .90*sponsor + 1.35*distress
                    + .65*(poor_fit & sponsor) + .55*rng.normal(size=accounts))
        cancelled = (end > period) & (rng.random(accounts) < 1/(1+np.exp(-log_odds)))
        end[cancelled] = period
        if 2 <= period < periods-1:
            active = np.flatnonzero(end > period)
            order = (np.arange(12) + slot + 1) % 12
            rows.append(history[active][:, order])
            ids.append(active)
            months.append(np.full(len(active), period))
    account, month = np.concatenate(ids), np.concatenate(months)
    y = (end[account] == month+1).astype(np.int8)
    return np.concatenate(rows), account, month, y
