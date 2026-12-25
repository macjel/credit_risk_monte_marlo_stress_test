import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

rng=np.random.default_rng(42)

df = pd.read_csv("Loan_default.csv")
# print(df.head())
wylosowane = df.sample(n=1000, random_state=rng)
# print(wylosowane)

ead = wylosowane["LoanAmount"].to_numpy()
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