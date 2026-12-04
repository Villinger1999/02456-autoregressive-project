import pandas as pd
import matplotlib.pyplot as plt

lambdas = [0, 0.5, 1, 2, 5]

plt.figure(figsize=(7, 4))

for model in ["cg", "cfg"]:
    mean_plddt = []

    for lam in ["0", "05", "1", "2", "5"]:
        df = pd.read_csv(
            f"results/eval/{model}/lambda_{lam}/summary.csv"
        )

        mean_plddt.append(df["mean_plddt"].iloc[0])

    plt.plot(lambdas, mean_plddt, marker="o", label=model.upper())

plt.xlabel("Guidance strength")
plt.ylabel("Mean pLDDT")
plt.title("pLDDT - CG vs. CFG")
plt.ylim(0, 100)
plt.xticks(lambdas)
plt.grid(alpha=0.2)
plt.legend()
plt.tight_layout()

plt.savefig("results/figures/lambda_plddt.png")
plt.close()