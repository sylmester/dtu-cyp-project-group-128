import optuna
import matplotlib.pyplot as plt

study = optuna.load_study(
    study_name="mol_jepa_full_tuning_cls",
    storage="sqlite:///optuna_study.db",
)

axis = optuna.visualization.matplotlib.plot_optimization_history(study)

axis.set_title("Mol-JEPA Classification")
axis.legend(loc="lower right")  # upper right | lower left | upper left | lower right

plt.savefig("mol_jepa_full_tuning_cls.png", dpi=300, bbox_inches="tight")