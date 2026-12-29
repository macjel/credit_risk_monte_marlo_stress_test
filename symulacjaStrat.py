import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

rng=np.random.default_rng(42)

df = pd.read_csv("Loan_default.csv")
# print(df.head())
wylosowane = df.sample(n=1000, random_state=rng)
# print(wylosowane)

ead = wylosowane["LoanAmount"].dropna().to_numpy()
# print(ead)
lgd = 0.45

pd_base = rng.normal(loc=0.02, scale=0.005, size=len(wylosowane))
pd_base = np.clip(pd_base, 0.0, 1.0)
# print(pd_base)

n_sim = 5000
m = len(ead)

defaults = rng.random((n_sim,m)) < pd_base[None, :]

losses_base = (defaults * (ead * lgd)[None, :]).sum(axis=1)
print(losses_base)

losses_base_avg = np.mean(losses_base)
losses_base_std = np.std(losses_base, ddof=1)
losses_base_q95 = np.quantile(losses_base, 0.95)

ci95_low = losses_base_avg - 1.96 * (losses_base_std / np.sqrt(n_sim))
ci95_high = losses_base_avg + 1.96 * (losses_base_std / np.sqrt(n_sim))

print(f"Średnia strata (EL): {losses_base_avg:,.2f}")
print(f"Odchylenie std:       {losses_base_std:,.2f}")
print(f"Kwantyl 95%:          {losses_base_q95:,.2f}")
print(f"CI 95% dla średniej:  [{ci95_low:,.2f}, {ci95_high:,.2f}]")

plt.figure(figsize=(9, 4.5))
plt.hist(losses_base, bins=40, density=True, alpha=0.75, edgecolor="black")
plt.axvline(losses_base_avg, linestyle="--", linewidth=2, label=f"Średnia: {losses_base_avg:,.0f}")
plt.axvline(losses_base_q95, linestyle="-.", linewidth=2, label=f"Q95: {losses_base_q95:,.0f}")
plt.title("Rozkład łącznej straty portfela (scenariusz bazowy)")
plt.xlabel("Strata portfela")
plt.ylabel("Gęstość")
plt.legend()
plt.tight_layout()
plt.show()

mu_mle, sigma_mle = stats.norm.fit(pd_base)
print(f"\nMLE (rozkład normalny na PD_base): mu={mu_mle:.5f}, sigma={sigma_mle:.5f}")

batch_size = 50
n_batches = len(losses_base) // batch_size
batch_means = (
    losses_base[: n_batches * batch_size]
    .reshape(n_batches, batch_size)
    .mean(axis=1)
)

print("\nTest SHAPIRO-WILKA (alpha = 0.05)")
for nazwa, dane in [
    ("PD_base", pd_base),
    ("Straty (losses_base)", losses_base),
    (f"Średnie z podprób (n={batch_size})", batch_means),
]:
    stat, p = stats.shapiro(dane)
    wniosek = "odrzucamy H0" if p < 0.05 else "brak podstaw do odrzucenia H0"
    print(f"{nazwa:35s} | W={stat:.4f} | p={p:.4g} | {wniosek}")

# 4. Stress test z czynnikiem skalującym lambda (jeden shock_base dla spójności)
lambdas = [0.1, 0.25, 0.5, 1.0]
shock_base = rng.normal(loc=0.005, scale=0.002, size=m)

rows = [
    {
        "scenariusz": "Baza",
        "lambda": 0.0,
        "srednia": losses_base_avg,
        "std": losses_base_std,
        "q95": losses_base_q95,
        "delta_srednia_%": 0.0,
        "delta_q95_%": 0.0,
    }
]

stress_losses = {}
for lam in lambdas:
    pd_crisis = np.clip(pd_base + lam * shock_base, 0.0, 1.0)
    defaults_c = rng.random((n_sim, m)) < pd_crisis[None, :]
    losses_c = (defaults_c * (ead * lgd)[None, :]).sum(axis=1)
    stress_losses[lam] = losses_c

    c_mean = float(losses_c.mean())
    c_std = float(losses_c.std(ddof=1))
    c_q95 = float(np.quantile(losses_c, 0.95))

    rows.append(
        {
            "scenariusz": f"Kryzys λ={lam}",
            "lambda": lam,
            "srednia": c_mean,
            "std": c_std,
            "q95": c_q95,
            "delta_srednia_%": (c_mean / losses_base_avg - 1) * 100,
            "delta_q95_%": (c_q95 / losses_base_q95 - 1) * 100,
        }
    )

plt.figure(figsize=(9, 4.5))
plt.hist(losses_base, bins=40, density=True, alpha=0.4, label="Baza")
for lam in lambdas:
    plt.hist(
        stress_losses[lam],
        bins=40,
        density=True,
        histtype="step",
        linewidth=1.8,
        label=f"λ={lam}",
    )

plt.title("Porównanie scenariusza bazowego i kryzysowych")
plt.xlabel("Strata portfela")
plt.ylabel("Gęstość")
plt.legend()
plt.tight_layout()
plt.show()

summary_df = pd.DataFrame(rows)
print("\nTabela porównawcza")
print(summary_df.to_string(index=False, float_format=lambda x: f"{x:,.2f}"))