import glob
import os
import time
import re
import json
import subprocess
import numpy as np


task = "regression" # classification | regression 
task_short = "reg" if task == "regression" else "cls"

number_of_runs = 5


FINAL_MODELS = ["mol_jepa", "atom_jepa"] # "morgan_rdkit_lgbm", 

configs = {
    "morgan_rdkit_lgbm": {
        "classification": {
            "model.params.learning_rate": 0.0926,
            "model.params.num_leaves": 183,
            "model.params.reg_lambda": 26.10,
            "model.params.min_child_samples": 9,
            "model.params.colsample_bytree": 0.99,
            "model.params.subsample": 0.56,
        },
        "regression": {
            "model.params.learning_rate": 0.00312,
            "model.params.num_leaves": 172,
            "model.params.reg_lambda": 0.0384,
            "model.params.min_child_samples": 15,
            "model.params.colsample_bytree": 0.71,
            "model.params.subsample": 0.54,
        },
    },
    "atom_jepa": {
        "classification": {
            "model.encoder_lr": 1.1e-5,
            "model.readout_lr": 8.7e-4,
            "train.weight_decay": 1.0e-3,
            "readout.dropout": 0.15,
            "readout.hidden_dim": 256,
            "train.batch_size": 32,
        },
        "regression": {
            "model.encoder_lr": 3.5e-6,
            "model.readout_lr": 4.7e-4,
            "train.weight_decay": 1.1e-3,
            "readout.dropout": 0.42,
            "readout.hidden_dim": 128,
            "train.batch_size": 8,
        },
    },
    "mol_jepa": {
        "classification": {
            "model.readout_lr": 0.00036,
            "model.readout_input_dim": 512,
            "train.weight_decay": 0.00102,
            "readout.dropout": 0.037,
        },
        "regression": {
            "model.readout_lr": 2.57e-5,
            "model.readout_input_dim": 6144,
            "train.weight_decay": 3.70e-5,
            "readout.dropout": 0.359,
        },
    },
}


for model in FINAL_MODELS:

    # Get the chosen model config
    config = configs[model][task]

    # Get the overrides correctly formatted
    override_parts = []
    for parameter_name, parameter_value in config.items():
        override_part = f"{parameter_name}={parameter_value}"
        override_parts.append(override_part)

    overrides = " ".join(override_parts)

    final_results = []

    for i in range(number_of_runs):
        print(f"Running {task} with {model}, iteration={i}")

        # Send batch job to finetune the model
        with open("finetune.sh") as script_file:
            result = subprocess.run(
                ["bsub", "-env", f"MODEL={model}, TASK={task}, SEED={i}, OVERRIDES={overrides}"],
                stdin=script_file,
                capture_output=True,
                text=True,
            )
        print(result.stdout, result.stderr)
        submit_output = result.stdout
        
        # Get the job id from the submitted job
        job_id_match = re.search(r"Job <(\d+)>", submit_output)
        job_id = job_id_match.group(1)

        # Wait for result - check every 60 seconds --------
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
                print("Trial exited!")
                break
                

            time.sleep(60)

        print(job_status)

        # Get the result metrics
        run_folders = glob.glob(f"runs/{task}/{model}/*/")
        latest_run_folder = max(run_folders, key=os.path.getmtime)

        val_metrics_path = os.path.join(latest_run_folder, "validation_metrics.json")        
        test_metrics_path = os.path.join(latest_run_folder, "test_metrics.json")

        
        with open(val_metrics_path) as val_metrics_file:
            val_metrics = json.load(val_metrics_file)
        
        with open(test_metrics_path) as test_metrics_file:
                test_metrics = json.load(test_metrics_file)

        val_result = val_metrics["macro_ST-RAE"] if task == "regression" else val_metrics["macro_MCC"]
        print("Validation metric: ", val_result)

        test_result = test_metrics["macro_ST-RAE"] if task == "regression" else test_metrics["macro_MCC"]
        print("Test metric: ", test_result)
        
        final_results.append(test_result)

    mean_test_result = np.mean(final_results)
    std_test_result = np.std(final_results)

    result_line = f"{task} {model}: {mean_test_result} ± {std_test_result} (runs: {final_results})\n"

    with open("final_results.txt", "a") as results_file:
        results_file.write(result_line)
        
    print(f"Finished {number_of_runs} runs for {task}, {model}. Test result: {np.mean(final_results)} ± {np.std(final_results)}")









