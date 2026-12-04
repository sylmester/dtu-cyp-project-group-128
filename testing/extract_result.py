import glob
import json
import os

task = "regression"
model = "morgan_mlp"


run_folders = glob.glob(f"runs/{task}/{model}/*/")
latest_run_folder = max(run_folders, key=os.path.getmtime)

metrics_path = os.path.join(latest_run_folder, "validation_metrics.json")
with open(metrics_path) as metrics_file:
    metrics = json.load(metrics_file)

objective_value = metrics["macro_ST-RAE"] if task == "regression" else metrics["macro_MCC"]
print(objective_value)