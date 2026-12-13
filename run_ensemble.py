from pathlib import Path

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from finetune import metrics, predict
from models import MODELS
from models.gbm import LightGBMModel
from prepare_data import REG, CLS
import lightgbm as lgb

cfg = OmegaConf.load('conf/config.yaml')
task = "regression" # classification | regression
data_dir = Path(cfg.data)
device = cfg.device
targets = REG if task == 'regression' else CLS
seed = cfg.seed


if task=="classification":
    MOL_JEPA_RUN = Path(f'runs/{task}/mol_jepa/2026-12-13_16-01-12') 
    ATOM_JEPA_RUN = Path(f'runs/{task}/atom_jepa/2026-12-13_13-44-12')
    LGBM_RUN = Path(f'runs/{task}/morgan_rdkit_lgbm/2026-12-13_13-28-27') 
else:
    MOL_JEPA_RUN = Path(f'runs/{task}/mol_jepa/2026-12-13_16-03-51') 
    ATOM_JEPA_RUN = Path(f'runs/{task}/atom_jepa/2026-12-13_13-39-24')
    LGBM_RUN = Path(f'runs/{task}/morgan_rdkit_lgbm/2026-12-13_13-19-02') 




# Funciton to get predictors for all models except lightGBM which was handled seperately in finetune.py...
def load_torch_predictor(run_dir, train):
    checkpoint = torch.load(run_dir / 'best.pt', map_location=device, weights_only=True)
    saved_cfg = OmegaConf.create(checkpoint['config'])

    model = MODELS[saved_cfg.model.type](saved_cfg.model, saved_cfg.readout, len(targets), data_dir, device)
    model.fit_preprocessing(train)
    model.load_state_dict(checkpoint['model'])

    model_device = next(model.parameters()).device
    mean = checkpoint['mean'].to(model_device)  # (n_targets,)
    std = checkpoint['std'].to(model_device)  # (n_targets,)
  

    def predict_frame(frame):
        loader = model.loader(frame, targets, saved_cfg.train.batch_size)
        return predict(model, loader, task, mean, std)  # predict function given in finetune.py 

    return predict_frame

# function to load predictions for lgbm
def load_lgbm_predictor(run_dir, model_config, seed):
    # 1st: load saved boosters
    boosters = []
    for target in targets:
        booster = lgb.Booster(model_file=str(run_dir / f'{target}.lgbm.txt'))
        boosters.append(booster)

    # 2nd: predict function. uses the loaded boosters to predict. (boosters take features which we use the model for)
    feature_model = LightGBMModel(model_config, data_dir, seed)
    def predict_frame(frame):
        features = feature_model.features(frame)  # (n_molecules, n_features)

        columns = []
        for booster in boosters:
            column = booster.predict(features)  # (n_molecules,)
            columns.append(column)

        return np.stack(columns, axis=1)  # (n_molecules, n_targets)

    return predict_frame


class EnsemblePredictor:
    def __init__(self, predict_functions):
        self.predict_functions = predict_functions

    def predict(self, frame):
        all_predictions = []
        for predict_function in self.predict_functions:
            predictions = predict_function(frame)  # (n_molecules, n_targets)
            all_predictions.append(predictions)
        stacked_predictions = np.stack(all_predictions)  # (n_models, n_molecules, n_targets)

        # Simply take the average prediction:
        return stacked_predictions.mean(axis=0)  # (n_molecules, n_targets)


train_all = pd.read_csv(data_dir / task / 'train.csv')
val_all = pd.read_csv(data_dir / task / 'val.csv')
test = pd.read_csv(data_dir / task / 'test.csv')

train = train_all[train_all[targets].notna().any(axis=1)].copy()
val = val_all[val_all[targets].notna().any(axis=1)].copy()

mol_jepa_predict = load_torch_predictor(MOL_JEPA_RUN, train)
atom_jepa_predict = load_torch_predictor(ATOM_JEPA_RUN, train)
# LGBM
lgbm_cfg = OmegaConf.load('conf/model/morgan_rdkit_lgbm.yaml')
lgbm_predict = load_lgbm_predictor(LGBM_RUN, lgbm_cfg.model, cfg.seed)



# Try out all combinations
from itertools import combinations

predictor_names =   ["mol_jepa_predict", "lgbm_predict", "atom_jepa_predict"]
predictors =        [mol_jepa_predict, lgbm_predict, atom_jepa_predict]

for i in range(len(predictors)):

    current_predictors = list(combinations(predictors, i+1))
    current_predictor_names = list(combinations(predictor_names, i+1))
    
    for comb, name in zip(current_predictors, current_predictor_names):
        print("Trying combination:", name)

        ensemble = EnsemblePredictor(list(comb))

        validation_predictions = ensemble.predict(val)
        print('Validation:', metrics(val, validation_predictions, targets, task))

        test_predictions = ensemble.predict(test)
        print('Test:', metrics(test, test_predictions, targets, task))