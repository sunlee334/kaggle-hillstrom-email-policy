"""Run the complete study from a verified local copy of the data."""
from pathlib import Path
import matplotlib.pyplot as plt
from inputs import prepare_local
from study import run
from report import comparison


if __name__ == "__main__":
    folder = Path("results")
    tables = run(prepare_local(), folder)
    fig = comparison(tables)
    fig.savefig(folder / "comparison.png", dpi=160)
    plt.close(fig)
    print(tables["contrasts"].to_string(index=False))
