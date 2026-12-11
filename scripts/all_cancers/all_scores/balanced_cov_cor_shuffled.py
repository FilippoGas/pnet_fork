import sys
import os
sys.path.append(os.path.dirname(__file__)+"/../../../src/")

import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold
from pnet import Pnet
from util import util

# Read params
import argparse
_parser = argparse.ArgumentParser(description="P-Net all-scores balanced + linear covariate correction (shuffled)")
_parser.add_argument("tumor_type")
_parser.add_argument("score_type")
_parser.add_argument("output_dir")
_parser.add_argument("--reactome-dir", dest="reactome_dir", default=None,
                     help="Directory holding ReactomePathways.gmt/.txt/Relation.txt")
_parser.add_argument("--max-depth", dest="max_depth", type=int, default=7)
_parser.add_argument("--cohort", dest="cohort", choices=["whole", "EUR"], default="whole")
_args = _parser.parse_args()
tumor_type  = _args.tumor_type
score_type  = _args.score_type
reactome_dir = _args.reactome_dir
max_depth    = _args.max_depth

# Paths
assert _args.cohort == "whole", "covariate-corrected arms are whole-cohort only"
_scores_root        = "/shares/CIBIO-Storage/BCG/scratch/fgastaldello/data/pnet_fork/pnet_gene/all_cancers"
input_dir           = _scores_root + ("/aggregated_scores_EUR" if _args.cohort == "EUR" else "/aggregated_scores")
tumor_types_path    = "/shares/CIBIO-Storage/BCG/scratch/fgastaldello/data/pnet_fork/resources/sample_cancer_type/all_cancers/cancer_type_"+tumor_type+".csv"
cancer_types_path   = "/shares/CIBIO-Storage/BCG/scratch/fgastaldello/data/pnet_fork/resources/sample_cancer_type/all_cancers/cancer_type_mc.csv"
ethnicity_path      = "/shares/CIBIO-Storage/BCG/scratch/fgastaldello/data/pnet_fork/resources/TCGA_sample_ethnicity.csv"
covariates_path     = "/shares/CIBIO-Storage/BCG/scratch/fgastaldello/data/pnet_fork/resources/TCGA_sample_covariates.csv"
output_dir          = _args.output_dir

# Load ALL scores and sample data
genetic_data = dict()
for agg_func in ["avg", "sd", "max", "min", "delta"]:
    scores_hap1, scores_hap2 = util.load_hap_scores(input_dir+"/"+score_type+"/"+agg_func+"/", agg_func, score_type)
    genetic_data[agg_func+"_"+score_type+"_hap1"] = scores_hap1
    genetic_data[agg_func+"_"+score_type+"_hap2"] = scores_hap2

# Load tumor types (REAL labels; labels shuffled only for the model target)
tumor_types                         =  pd.read_csv(tumor_types_path, sep=",").dropna().set_index("sample")
tumor_types[tumor_types.columns[0]] = tumor_types[tumor_types.columns[0]].astype(int)
shuffled_target = tumor_types.copy()   # shuffle labels ONLY for the model target; folds/balance keep real labels
shuffled_target[shuffled_target.columns[0]] = np.random.RandomState(0).permutation(shuffled_target[shuffled_target.columns[0]].values)

# Load covariates
covariates_df = pd.read_csv(covariates_path).dropna().set_index("sample")
# Convert sex variable to numeric
covariates_df['sex'] = covariates_df['sex'].map({'male':0,'female':1})
covariates_df = covariates_df.astype(float)

# Select all genes in dataset
selected_genes = list(scores_hap1.columns)

# Get samples list
samples = np.array(tumor_types.index.tolist())
strata = util.load_balance_strata(cancer_types_path, ethnicity_path, samples)

n_splits = 10
kf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

all_gene_feature_importances = []
all_additional_feature_importances = []
all_gene_importances = []
all_covariates_importances = []
all_layer_importance_scores = []
all_y_true = []
all_pred_proba = []
all_train_roc, all_train_prc, all_test_roc, all_test_prc = [], [], [], []

for fold, (train_index, test_index) in enumerate(kf.split(samples, tumor_types[tumor_types.columns[0]])):
    train_sample = util.balance_split(samples[train_index].tolist(), tumor_types,
                                      strata=strata, random_state=42 + fold)
    test_sample = util.balance_split(samples[test_index].tolist(), tumor_types,
                                     strata=strata, random_state=1000 + fold)

    model, train_scores, test_scores, train_dataset, test_dataset = Pnet.run(
        genetic_data, shuffled_target, covariates=covariates_df, seed=0, dropout=0.2, lr=1e-3, weight_decay=1e-3,
        batch_size=128, epochs=3000, early_stopping=True, train_inds=train_sample,
        test_inds=test_sample, input_dropout=0.5, gene_set=selected_genes, max_depth=max_depth,
        l1_lambda=1e-5, group_lambda=1e-4, gene_dropout=0.2, reactome_dir=reactome_dir
    )
    # Perform evaluation, generate plots and importances csv and save
    plt.clf()
    results = Pnet.evaluate_and_interpret(
        model,
        test_dataset,
        tumor_types.columns.values
    )
    all_gene_feature_importances.append(results['gene_feature_importances'])
    all_additional_feature_importances.append(results['additional_feature_importances'])
    all_gene_importances.append(results['gene_importances'])
    all_covariates_importances.append(model.covariate_importances)
    all_layer_importance_scores.append(results['layer_importance_scores'])
    all_y_true.append(results['y_true'])
    all_pred_proba.append(results['pred_proba'])
    model.eval()
    with torch.no_grad():
        pred_train = model.predict_proba(train_dataset.x, train_dataset.additional,
                                         covariates=train_dataset.covariates)
    tr_roc, _ = util.get_auc(pred_train, train_dataset.y, tumor_types.columns.values)
    tr_prc, _ = util.get_auc_prc_fig(pred_train, train_dataset.y, tumor_types.columns.values)
    all_train_roc.append(float(tr_roc))
    all_train_prc.append(float(tr_prc))
    all_test_roc.append(float(results['roc_auc_score']))
    all_test_prc.append(float(results['prc_auc_score']))

# Save all_y_true and all_y_pred as CSV
all_y_true_df     = pd.concat([pd.DataFrame(y.cpu().numpy()) for y in all_y_true])
all_pred_proba_df = pd.concat([pd.DataFrame(p.cpu().numpy()) for p in all_pred_proba])
all_y_true_df.to_csv(f"{output_dir}/all_y_true.csv", index=False)
all_pred_proba_df.to_csv(f"{output_dir}/all_y_pred_proba.csv", index=False)

if all_y_true and all_pred_proba:
    # F1 at 0.5 threshold
    f1_scores = [util.get_f1((pred_proba > 0.5), y_true.to(torch.int)) for y_true, pred_proba in zip(all_y_true, all_pred_proba)]
    f1_scores = [s.item() if isinstance(s, torch.Tensor) else s for s in f1_scores]
    mean_f1   = np.mean(f1_scores)
    std_f1    = np.std(f1_scores)

    # Generate and save mean ROC and PRC plots
    mean_roc_auc, std_roc_auc = util.plot_mean_roc_curve(all_y_true, all_pred_proba, tumor_types.columns.values, f"{output_dir}/roc_auc_curve.pdf")
    mean_prc_auc, std_prc_auc = util.plot_mean_prc_curve(all_y_true, all_pred_proba, f"{output_dir}/prc_auc_curve.pdf")
    
    # Save mean AUC scores
    pd.DataFrame({
        'mean_roc_auc': [mean_roc_auc],
        'std_roc_auc':  [std_roc_auc],
        'mean_prc_auc': [mean_prc_auc],
        'std_prc_auc':  [std_prc_auc],
        'mean_f1':      [mean_f1],
        'std_f1':       [std_f1]
    }).to_csv(f"{output_dir}/mean_auc_scores.csv", index=False)

pd.DataFrame({
    'fold':          range(len(all_test_roc)),
    'train_roc_auc': all_train_roc,
    'train_prc_auc': all_train_prc,
    'test_roc_auc':  all_test_roc,
    'test_prc_auc':  all_test_prc,
}).to_csv(f"{output_dir}/per_fold_auc.csv", index=False)
# Average importance scores and folds
avg_gene_feature_importances        = pd.concat(all_gene_feature_importances).groupby(level=0).mean()
avg_additional_feature_importances  = pd.concat(all_additional_feature_importances).groupby(level=0).mean()
avg_gene_importances                = pd.concat(all_gene_importances).groupby(level=0).mean()
avg_covariates_importances          = pd.concat(all_covariates_importances).groupby(level=0).mean()

avg_gene_feature_importances.to_csv(f"{output_dir}/gene_feature_importances.csv")
avg_additional_feature_importances.to_csv(f"{output_dir}/additional_feature_importances.csv")
avg_gene_importances.to_csv(f"{output_dir}/gene_importances.csv")
avg_covariates_importances.to_csv(f"{output_dir}/covariates_importances.csv")

if all_layer_importance_scores and all_layer_importance_scores[0]:
    for i in range(len(all_layer_importance_scores[0])):
        layer_scores = [fold_scores[i] for fold_scores in all_layer_importance_scores]
        avg_layer_score = pd.concat(layer_scores).groupby(level=0).mean()
        avg_layer_score.to_csv(f"{output_dir}/layer_{i}_importances.csv")