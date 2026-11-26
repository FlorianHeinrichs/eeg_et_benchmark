# EEG-EyeTrack: A Benchmark for Time Series and Functional Data Analysis with Open Challenges and Baselines

## Overview
This repository contains code related to the paper "EEG-EyeTrack: A Benchmark 
for Time Series and Functional Data Analysis with Open Challenges and Baselines".

The code allows reproduction of results from the paper and use of the studied
methods.

## Dataset

The dataset used in this project is available on [Zenodo](https://zenodo.org/records/14860668) 
and can be accessed using the following DOI: [DOI link](https://doi.org/10.5281/zenodo.14860668).

A detailed data descriptor with comprehensive information about the dataset, its 
variables, and how it can be used can be found on [arXiv](https://arxiv.org/abs/2503.14322). 

Auxiliary code for data loading and handling can be found in the corersponding
[Github Repository](https://github.com/FlorianHeinrichs/eeg_eye_tracking).

## Project Structure

```
.
├── experiments/      # Contains code for the experiment. Each experiment consists of a main.py and config.yaml file
│   └── ...
├── src/              # Auxiliary code used in the experiments, e.g. implementations of the different models
│   └── ...
├── LICENSE           # License for the repository
├── README.md         # Project overview and documentation
├── requirements.txt  # Packages used during development
└── setup.py          # Setup file to install requirements
```

## Requirements

The required Python libraries to run the code, depend on the specific use case.
While most scripts mainly depend on `matplotlib`, `numpy`, `tensorflow` and, 
`scipy`, the experiments use `mlflow` and `optuna` to log experiments and tune
hyperparameters.

## License

This project is licensed under the [MIT License](https://github.com/FlorianHeinrichs/eeg_eye_tracking?tab=MIT-1-ov-file#).

## Citation

If you use this code in your own work, please cite the following paper:

- Afonso, T. V. and Heinrichs, F. (2026). EEG-EyeTrack: A Benchmark for Time Series and Functional Data Analysis with Open Challenges and Baselines. *Transactions on Machine Learning Research*.

BibTeX:

    @article{afonso2026,
    	title={EEG-EyeTrack: A Benchmark for Time Series and Functional Data Analysis with Open Challenges and Baselines},
    	author={Afonso, Tiago Vasconcelos and Heinrichs, Florian},
    	journal={Transactions on Machine Learning Research},
    	year={2026}
    }
