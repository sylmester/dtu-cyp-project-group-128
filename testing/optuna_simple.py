import glob
import json
import os
import re
import subprocess
import time

import optuna


task = "regression" 
model = "morgan_rdkit_lgbm" # atom_jepa | morgan_rdkit_lgbm |

direction = "minimize" if task == "regression" else "maximize" # direction of objective function


# Define an objective function to be minimized. (or maximised in case of MCC)
# An objective function is kind of a loss function 
def objective(trial):

    # Setting up the hyperparams --------
    learning_rate = trial.suggest_float("learning_rate", 1e-5, 1e2, log=True) # sample on a log scale



    # Sending batch job and saving job id --------
    with open("finetune.sh") as script_file:
        result = subprocess.run(
            ["bsub", "-env", f"MODEL={model}, TASK={task}, OVERRIDES=model.params.learning_rate={learning_rate}"],
            stdin=script_file,
            capture_output=True,
            text=True,
        )
    print(result.stdout, result.stderr)

    submit_output = result.stdout

    job_id_match = re.search(r"Job <(\d+)>", submit_output)
    job_id = job_id_match.group(1)

    
    
    # Waiting for result --------
    while True:
        # Get job status: RUN | PEND | DONE | EXIT
        status_result = subprocess.run(
            ["bjobs", "-noheader", "-o", "stat", job_id],
            capture_output=True,
            text=True,
        )
        
        job_status = status_result.stdout.strip()
        if job_status == "DONE":
            break
        if job_status == "EXIT":
            raise optuna.TrialPruned() # optuna will skip the trial if it fails
            break
            

        time.sleep(15)

    print(job_status)

    
    
    # Reading result --------
    run_folders = glob.glob(f"runs/{task}/{model}/*/")
    latest_run_folder = max(run_folders, key=os.path.getmtime)

    metrics_path = os.path.join(latest_run_folder, "validation_metrics.json")
    with open(metrics_path) as metrics_file:
        metrics = json.load(metrics_file)

    objective_value = metrics["macro_ST-RAE"] if task == "regression" else metrics["macro_MCC"]
    print(objective_value)
    
    return objective_value  # An objective value linked with the Trial object.


study = optuna.create_study(
    study_name="lgbm_learning_rate_tuning",
    storage="sqlite:///optuna_study.db", # saves the trials in optuna_study.db
    direction=direction,
    load_if_exists=True, # lets the script continue from saved trials.
) # create a new study

study.optimize(objective, n_trials=100)  # Invoke optimization of the objective function.