import optuna
import matplotlib.pyplot as plt

study = optuna.load_study(
    study_name="atom_jepa_full_tuning_reg",
    storage="sqlite:///optuna_study.db",
)

axis = optuna.visualization.matplotlib.plot_optimization_history(study)

axis.set_title("Atom-JEPA Regression")
axis.legend(loc="upper right")  # upper right | lower left | upper left | lower right

plt.savefig("atom_jepa_full_tuning_reg.png", dpi=300, bbox_inches="tight")