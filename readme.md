# Improve Newmark integration scheme with AI

The objective is to study if the performance on the Newmark integration scheme can be improved with AI.

Three approaches are considered:
1. Using the Graph Neural Network (GNN) as developed by [Jie Chen et al., 2020](https://github.com/jiechenjiechen/GNP)
2. Training a GNN and a Fourier Neural Operator (FNO) to predict the next time step of the solution
3. Using the trained GNN and FNO models as a first predictor for the next time step in the Newmark integration scheme


# Methodology

## GNN as developed by Jie Chen et al., 2020

The GNN model proposed by Jie Chen et al., 2020, is used to predict the next time step of the solution in dynamic simulations. The code is available at [./GNP](./GNP) and the presentation of the results can be found [here](./docs/GNP/GNP_findings.tex).