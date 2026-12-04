import subprocess

# Terminal: bsub -env "MODEL=morgan_mlp" < finetune.sh

with open("finetune.sh") as script_file:
    result = subprocess.run(
        ["bsub", "-env", "MODEL=morgan_mlp"],
        stdin=script_file, # stdin: input going into the program
        capture_output=True, # dont show the output in the terminal, but save it.
        text=True, # output as string
    )

print(result.stdout, result.stderr) # stdout: output going out of the program

# Job <30587855> is submitted to queue <gpuv100>.