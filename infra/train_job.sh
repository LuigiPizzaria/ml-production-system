#!/bin/bash
#SBATCH --job-name=car-price-demo
#SBATCH --cpus-per-task=1
#SBATCH --mem=100M
#SBATCH --time=00:02:00
#SBATCH --output=ml_output_%j.log

echo "Starting simulated training"

for epoch in {1..10}
do
    echo "Training progress: epoch $epoch of 10"
    sleep 5
done

echo "Simulated training finished"