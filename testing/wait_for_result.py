import re
import subprocess
import time

with open("finetune.sh") as script_file:
    result = subprocess.run(
        ["bsub", "-env", "MODEL=morgan_mlp"],
        stdin=script_file, # stdin: input going into the program
        capture_output=True, # dont show the output in the terminal, but save it.
        text=True, # output as string
    )

print(result.stdout, result.stderr) # stdout: output going out of the program
# Output: Job <30587855> is submitted to queue <gpuv100>.

submit_output = result.stdout

job_id_match = re.search(r"Job <(\d+)>", submit_output)
job_id = job_id_match.group(1)

while True:
    # Get job status: RUN | PEND | DONE | EXIT
    status_result = subprocess.run(
        ["bjobs", "-noheader", "-o", "stat", job_id],
        capture_output=True,
        text=True,
    )

    job_status = status_result.stdout.strip()
    print(job_status)

    if job_status == "DONE":
        break
    if job_status == "EXIT":
        break

    time.sleep(15)

print(job_status)