# Improve Newmark integration scheme with AI

The objective is to study if the performance on the Newmark integration scheme can be improved with AI.

Three approaches are considered:
1. Using the Graph Neural Network (GNN) as developed by [Chen et al., 2020](https://github.com/jiechenjiechen/GNP)
2. Training a GNN and a Fourier Neural Operator (FNO) to predict the next time step of the solution
3. Using the trained GNN and FNO models as a first predictor for the next time step in the Newmark integration scheme


# Methodology

## GNN as developed by Chen et al

The GNN model proposed by Chen et al., is used to predict the next time step of the solution in dynamic simulations. The code is available at [GNP](./GNP) and the presentation of the results can be found [here](./docs/GNP/GNP_findings.tex).

## GNN and FNO

### Dataset

In this approach, both a GNN and a FNO are trained to predict the next time step of the solution in dynamic simulations.

The dataset used for training consists of dynamic simulation data (obtained with scatter).

The dataset is split into training, validation, and test sets to ensure proper evaluation of the models' performance and to prevent overfitting.

The code is available at [NewmarkAI](./NewmarkAI).

To generate the training data the code in `data_generation/run_scatter_moving.py` and
`data_generation/run_scatter_pulse.py` should be run. For example:

```bash
python data_generation/run_scatter_moving.py --first 0 --count 500 --output GNN_moving
python data_generation/run_scatter_pulse.py --first 0 --count 500 --output GNN_pulse
```

## Model training

To train the GNN and FNO models, the code in `NewmarkAI/train.py` should be run.

For the GNN:

```bash
python GNN/train.py \
    --train-data /p/11212716-026-newmarkai/data_pulse/training /p/11212716-026-newmarkai/data_moving/training \
    --val-data /p/11212716-026-newmarkai/data_pulse/validation /p/11212716-026-newmarkai/data_moving/validation \
    --output GNN/checkpoints/h100_mixed \
    --epochs 100 --batch-nodes 300000 --steps-per-simulation 200 --val-steps-per-simulation 50 \
    --hidden 128 --blocks 10 --lr 1e-3 --lr-final 1e-6 \
    --physics-weight 1.0 --physics-warmup 5 --noise-std 0.02 --noise-probability 0.25 \
    --stats-batches 500 --operator-cache-gb 40 --checkpointing --workers 12 \
    --seed 14 --device cuda \
    --resume GNN/checkpoints/h100_mixed/last.pt  (if resuming from a previous checkpoint)
```

For the FNO:

```bash
python GNN/train.py --model fno \
    --train-data /p/11212716-026-newmarkai/data_pulse/training /p/11212716-026-newmarkai/data_moving/training \
    --val-data /p/11212716-026-newmarkai/data_pulse/validation /p/11212716-026-newmarkai/data_moving/validation \
    --output GNN/checkpoints/h100_fno --epochs 100 --batch-size 4 --batch-nodes 300000 \
    --steps-per-simulation 200 --val-steps-per-simulation 50 \
    --operator-cache-gb 40 --workers 22 --seed 14 --device cuda \
    --resume GNN/checkpoints/h100_fno/last.pt  (if resuming from a previous checkpoint)
```

### Evaluation

To evaluate the trained models, the code in `NewmarkAI/evaluate.py` should be run (see [run_eval](./run_eval.sh)).

