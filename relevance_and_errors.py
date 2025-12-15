'''
Hi it's Katie :))))
'''

import numpy as np
import pandas as pd
import nibabel as nib
import seaborn as sns

from nilearn import datasets, plotting

from os.path import join
import json

def mics_z_norm(train_y: np.ndarray,
                valid_y: np.ndarray,
                test_y: np.ndarray=None):
    """
    Z-normalize Y arrays based on training set stats.

    Returns:
        train_y_z, valid_y_z, test_y_z, t_sigma
    """
    # compute mean and std on training set, ignoring NaNs
    t_mu = np.nanmean(train_y, axis=0, keepdims=True)
    y_train = train_y - t_mu
    y_valid = valid_y - t_mu
    y_test = None
    if test_y is not None:
        y_test = test_y - t_mu

    t_sigma = np.nanstd(y_train, axis=0)
    # avoid division by zero
    t_sigma_safe = np.where(t_sigma == 0, 1.0, t_sigma)

    # reshape for broadcasting
    if y_train.ndim == 2:
        sigma_b = t_sigma_safe[np.newaxis, :]
    else:
        sigma_b = t_sigma_safe

    y_train_z = y_train / sigma_b
    y_valid_z = y_valid / sigma_b
    y_test_z = None
    if y_test is not None:
        y_test_z = y_test / sigma_b

    return y_train_z, y_valid_z, y_test_z, t_sigma_safe

PROJ_DIR = "/Volumes/projects_herting/LABDOCS/Personnel/Katie/kangaroo_aim1"
DATA_DIR = "data/"
FIGS_DIR = "figures/"
OUTP_DIR = "output/"


with open("./variable_names.json") as f_in:
    varnames = json.load(f_in)
m_data = pd.read_pickle('/Volumes/projects_herting/LABDOCS/Personnel/Katie/kangaroo_aim1/data/dset_clean-M.pkl')
m_test_indices = np.load('./train_output/logs/male/dnn_original_test_idx.npy')
m_val_indices = np.load('./train_output/logs/male/dnn_original_val_idx.npy')
m_participant_mapping = np.load('./train_output/logs/male/dnn_participant_mapping.npy', allow_pickle=True).item()

m_test_predictions = np.load('./train_output/logs/male/dnn_tes_res_record.npy')  # Shape: (runs, epochs, n_test, n_hormones)
m_val_predictions = np.load('./train_output/logs/male/dnn_val_res_record.npy') 

m_dhea_relevance = np.load('./train_output/feature_importance_ig/male/run0_target0_relevance.npy')  # Shape: (runs, epochs, n_test, n_hormones)
m_ert_relevance = np.load('./train_output/feature_importance_ig/male/run0_target1_relevance.npy') 

male_relevance = pd.DataFrame(
    index=varnames['input_features'],
    columns=varnames['hormones_M']
)
male_relevance['filtered_dhea'] = m_dhea_relevance
male_relevance['filtered_ert'] = m_ert_relevance

male_relevance.to_csv(
    join(PROJ_DIR, OUTP_DIR, 'male_relevance.csv')
)

m_train = m_data.drop(
    m_data.iloc[m_test_indices].index
    ).drop(
        m_data.iloc[m_val_indices].index
    )
m_val = m_data.iloc[m_val_indices]
m_test = m_data.iloc[m_test_indices]
for hormone in varnames['hormones_M']:
    normed = mics_z_norm(m_train[hormone], m_val[hormone], m_test[hormone])
    m_train[f'{hormone}_norm'] = normed[0]
    m_val[f'{hormone}_norm'] = normed[1]
    m_test[f'{hormone}_norm'] = normed[2]

# calculate mean prediction
for i in range(len(m_test.index)):
    ppt = m_test.index[i]
    for j in range(len(varnames['hormones_M'])):
        hormone = varnames['hormones_M'][j]
        errors = []
        for k in range(32):
            errors.append(m_test_predictions[0,k,i,j] - m_test.iloc[i][f'{hormone}_norm'])
        sdev_pred = np.std(errors)
        mean_pred = np.mean(errors)
        m_test.at[ppt,f'{hormone}_mean'] = mean_pred
        m_test.at[ppt,f'{hormone}_sdev'] = sdev_pred
m_test.to_pickle("/Users/katherine.b/Dropbox/Projects/kangaroo/meta-matching/manuscript/m_test_dat.pkl")
m_test.to_pickle(join(PROJ_DIR, OUTP_DIR, "m_test_dat.pkl"))

# calculate mean prediction
for i in range(len(m_val.index)):
    ppt = m_val.index[i]
    for j in range(len(varnames['hormones_M'])):
        hormone = varnames['hormones_M'][j]
        errors = []
        for k in range(32):
            errors.append(m_val_predictions[0,k,i,j] - m_val.iloc[i][f'{hormone}_norm'])
        sdev_pred = np.std(errors)
        mean_pred = np.mean(errors)
        m_val.at[ppt,f'{hormone}_mean'] = mean_pred
        m_val.at[ppt,f'{hormone}_sdev'] = sdev_pred
m_val.to_pickle("/Users/katherine.b/Dropbox/Projects/kangaroo/meta-matching/manuscript/m_val_dat.pkl")
m_val.to_pickle(join(PROJ_DIR, OUTP_DIR, "m_val_dat.pkl"))


f_data = pd.read_pickle('/Volumes/projects_herting/LABDOCS/Personnel/Katie/kangaroo_aim1/data/dset_clean-F.pkl')
f_test_indices = np.load('./train_output/logs/female/dnn_original_test_idx.npy')
f_val_indices = np.load('./train_output/logs/female/dnn_original_val_idx.npy')
f_participant_mapping = np.load('./train_output/logs/female/dnn_participant_mapping.npy', allow_pickle=True).item()

f_test_predictions = np.load('./train_output/logs/female/dnn_tes_res_record.npy')  # Shape: (runs, epochs, n_test, n_hormones)
f_val_predictions = np.load('./train_output/logs/female/dnn_val_res_record.npy') 

f_dhea_relevance = np.load('./train_output/feature_importance_ig/female/run0_target0_relevance.npy')  # Shape: (runs, epochs, n_test, n_hormones)
f_ert_relevance = np.load('./train_output/feature_importance_ig/female/run0_target1_relevance.npy') 
f_hse_relevance = np.load('./train_output/feature_importance_ig/female/run0_target2_relevance.npy')  # Shape: (runs, epochs, n_test, n_hormones)

female_relevance = pd.DataFrame(
    index=varnames['input_features'],
    columns=varnames['hormones_F']
)
female_relevance['filtered_dhea'] = f_dhea_relevance
female_relevance['filtered_ert'] = f_ert_relevance
female_relevance['filtered_hse'] = f_hse_relevance

female_relevance.to_csv(
    join(PROJ_DIR, OUTP_DIR, 'female_relevance.csv')
)

f_train = f_data.drop(
    f_data.iloc[f_test_indices].index
    ).drop(
        f_data.iloc[f_val_indices].index
    )
f_val = f_data.iloc[f_val_indices]
f_test = f_data.iloc[f_test_indices]
for hormone in varnames['hormones_F']:
    normed = mics_z_norm(f_train[hormone], f_val[hormone], f_test[hormone])
    f_train[f'{hormone}_norm'] = normed[0]
    f_val[f'{hormone}_norm'] = normed[1]
    f_test[f'{hormone}_norm'] = normed[2]

# calculate mean prediction
for i in range(len(f_test.index)):
    ppt = f_test.index[i]
    for j in range(len(varnames['hormones_F'])):
        hormone = varnames['hormones_F'][j]
        errors = []
        for k in range(32):
            errors.append(f_test_predictions[0,k,i,j] - f_test.iloc[i][f'{hormone}_norm'])
        sdev_pred = np.std(errors)
        mean_pred = np.mean(errors)
        f_test.at[ppt,f'{hormone}_mean'] = mean_pred
        f_test.at[ppt,f'{hormone}_sdev'] = sdev_pred
f_test.to_pickle("/Users/katherine.b/Dropbox/Projects/kangaroo/meta-matching/manuscript/f_test_dat.pkl")
f_test.to_pickle(join(PROJ_DIR, OUTP_DIR, "f_test_dat.pkl"))

# calculate mean prediction
for i in range(len(f_val.index)):
    ppt = f_val.index[i]
    for j in range(len(varnames['hormones_F'])):
        hormone = varnames['hormones_F'][j]
        errors = []
        for k in range(32):
            errors.append(f_val_predictions[0,k,i,j] - f_val.iloc[i][f'{hormone}_norm'])
        sdev_pred = np.std(errors)
        mean_pred = np.mean(errors)
        f_val.at[ppt,f'{hormone}_mean'] = mean_pred
        f_val.at[ppt,f'{hormone}_sdev'] = sdev_pred
f_val.to_pickle("/Users/katherine.b/Dropbox/Projects/kangaroo/meta-matching/manuscript/f_val_dat.pkl")
f_val.to_pickle(join(PROJ_DIR, OUTP_DIR, "f_val_dat.pkl"))
