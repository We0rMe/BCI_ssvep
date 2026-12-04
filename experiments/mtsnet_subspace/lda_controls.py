"""复用正式 LDA 实现和已存主干预测，比较逐试次白化开关。"""

import torch

from models.mtsnet_lda import fit_readout, spectral_features


def discriminant_folds(eeg, indices, splits, subjects, bins, settings):
    results = [{} for _ in splits]
    for adaptive, name in ((False, "signed"), (True, "signed_adaptive")):
        features = [spectral_features(trials, bins, settings["shrinkage"], adaptive) for trials in eeg]
        means = torch.stack([x[indices].mean(0) for x in features])
        seconds = [x.T @ x for x in features]
        for fold, split in enumerate(splits):
            rows = [subjects.index(s) for s in split["train"]]
            weights, bias = fit_readout(means[rows].mean(0), sum(seconds[i] for i in rows),
                                        len(rows) * len(indices), settings["lda_shrinkage"])
            query = features[subjects.index(split["test"])]
            results[fold][name] = (query @ weights + bias).float()
    return results
