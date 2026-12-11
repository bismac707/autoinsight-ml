import io
import numpy as np
import pandas as pd


def get_sample_datasets_metadata():
    return [
        {
            "id": "student_performance",
            "name": "Student Math Mastery",
            "description": "Predict exam pass/fail & analyze study habits, attendance, and practice scores.",
            "default_target": "passed_exam",
            "rows": 240,
            "task": "Classification",
        },
        {
            "id": "house_prices",
            "name": "Real Estate Valuation",
            "description": "Predict property price ($K) from square footage, bedrooms, age, and transit distance.",
            "default_target": "price_k",
            "rows": 220,
            "task": "Regression",
        },
        {
            "id": "customer_churn",
            "name": "SaaS Subscription Churn",
            "description": "Identify drivers of customer retention using monthly usage, support tickets, and plan tier.",
            "default_target": "churned",
            "rows": 250,
            "task": "Classification",
        },
    ]


def generate_sample_dataframe(dataset_id: str) -> pd.DataFrame:
    rng = np.random.default_rng(42)

    if dataset_id == "student_performance":
        n = 240
        study_hours = np.round(rng.normal(6.5, 2.4, n).clip(0.5, 14.0), 1)
        attendance_pct = np.round(rng.normal(84, 11, n).clip(45, 100), 1)
        prior_score = np.round(rng.normal(68, 14, n).clip(25, 99), 1)
        practice_tests = rng.integers(0, 10, n)
        tutoring = rng.choice(["Yes", "No"], size=n, p=[0.4, 0.6])

        latent = (
            0.45 * study_hours
            + 0.06 * attendance_pct
            + 0.05 * prior_score
            + 0.35 * practice_tests
            + np.where(tutoring == "Yes", 1.1, 0.0)
            + rng.normal(0, 1.2, n)
        )
        passed_exam = np.where(latent >= 12.2, "Pass", "Fail")

        return pd.DataFrame(
            {
                "study_hours_weekly": study_hours,
                "attendance_pct": attendance_pct,
                "prior_score": prior_score,
                "practice_tests": practice_tests,
                "tutoring_support": tutoring,
                "passed_exam": passed_exam,
            }
        )

    if dataset_id == "house_prices":
        n = 220
        sqft = np.round(rng.normal(1850, 520, n).clip(650, 4200), 0)
        bedrooms = rng.choice([1, 2, 3, 4, 5], size=n, p=[0.08, 0.25, 0.37, 0.22, 0.08])
        building_age = rng.integers(0, 45, n)
        transit_km = np.round(rng.exponential(2.8, n).clip(0.2, 15.0), 2)
        neighborhood = rng.choice(["Central", "Suburban", "Greenview"], size=n, p=[0.35, 0.45, 0.20])

        neigh_bonus = np.where(
            neighborhood == "Central", 65, np.where(neighborhood == "Greenview", 35, 0)
        )
        price_k = np.round(
            75
            + 0.145 * sqft
            + 18.0 * bedrooms
            - 1.35 * building_age
            - 6.5 * transit_km
            + neigh_bonus
            + rng.normal(0, 18, n),
            1,
        )

        return pd.DataFrame(
            {
                "area_sqft": sqft,
                "bedrooms": bedrooms,
                "building_age_yrs": building_age,
                "transit_distance_km": transit_km,
                "neighborhood": neighborhood,
                "price_k": price_k,
            }
        )

    if dataset_id == "customer_churn":
        n = 250
        monthly_logins = rng.poisson(16, n).clip(1, 45)
        support_tickets = rng.poisson(1.8, n).clip(0, 10)
        tenure_months = rng.integers(1, 36, n)
        monthly_spend = np.round(rng.choice([19, 49, 99, 149], size=n, p=[0.3, 0.4, 0.2, 0.1]) + rng.normal(0, 3, n), 2)
        plan_tier = rng.choice(["Starter", "Pro", "Enterprise"], size=n, p=[0.45, 0.40, 0.15])

        churn_score = (
            -0.14 * monthly_logins
            + 0.55 * support_tickets
            - 0.05 * tenure_months
            + np.where(plan_tier == "Starter", 0.9, 0.0)
            + rng.normal(0, 0.85, n)
        )
        churned = np.where(churn_score > -0.35, "Yes", "No")

        return pd.DataFrame(
            {
                "monthly_logins": monthly_logins,
                "support_tickets": support_tickets,
                "tenure_months": tenure_months,
                "monthly_spend_usd": monthly_spend,
                "plan_tier": plan_tier,
                "churned": churned,
            }
        )

    raise ValueError(f"Unknown sample dataset id: {dataset_id}")