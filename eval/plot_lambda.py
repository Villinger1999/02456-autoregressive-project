import pandas as pd
import matplotlib.pyplot as plt

import pandas as pd
import matplotlib.pyplot as plt

for model in ["cg", "cfg"]:
    for lam in ["0", "05", "1", "2", "5"]:
        df = pd.read_csv(f"results/eval/{model}/lambda_{lam}/summary.csv")
        df = df.sort_values("lambda")

    plt.figure(figsize=(7, 4))

    plt.plot(
        df["lambda"],
        df["mean_plddt"],
        marker="o"
    )

    plt.xlabel(r"Guidance strength lambda")
    plt.ylabel("Mean pLDDT")
    plt.title(model.upper())
    plt.ylim(0, 100)
    plt.xticks([0, 0.5, 1, 2, 5])
    plt.grid(alpha=0.2)
    plt.tight_layout()

    plt.savefig(f"results/eval/{model}_plddt.pdf")
    plt.close()