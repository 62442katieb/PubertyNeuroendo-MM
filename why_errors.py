
import pandas as pd
import numpy as np
import seaborn as sns

import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.tools.sm_exceptions import ConvergenceWarning

from os.path import join
import json
import warnings
warnings.filterwarnings("ignore")

PROJ_DIR = "/Volumes/projects_herting/LABDOCS/Personnel/Katie/kangaroo_aim1"
DATA_DIR = "data/"
FIGS_DIR = "figures/"
OUTP_DIR = "output/"

ABCD_DIR = "/Volumes/projects_herting/LABDOCS/PROJECTS/ABCD/Data/release5.1/abcd-data-release-5.1/"

ERRORS = {
    'F': [
        'filtered_dhea_mean', 'filtered_dhea_sdev',
        'filtered_ert_mean', 'filtered_ert_sdev',
        'filtered_hse_mean', 'filtered_hse_sdev',
    ],
    'M': [
        'filtered_dhea_mean', 'filtered_dhea_sdev',
        'filtered_ert_mean', 'filtered_ert_sdev',
    ]
}

dat = pd.read_pickle(
    join(PROJ_DIR, DATA_DIR, 'dset_clean.pkl')
)

f_val_error = pd.read_pickle(
    join(PROJ_DIR, OUTP_DIR, "f_val_dat.pkl")
    #"/Users/katherine.b/Dropbox/Projects/kangaroo/meta-matching/manuscript/f_val_dat.pkl"
)
f_test_error = pd.read_pickle(
    join(PROJ_DIR, OUTP_DIR, "f_test_dat.pkl")
    #"/Users/katherine.b/Dropbox/Projects/kangaroo/meta-matching/manuscript/f_test_dat.pkl"
)

m_val_error = pd.read_pickle(
    join(PROJ_DIR, OUTP_DIR, "m_val_dat.pkl")
    #"/Users/katherine.b/Dropbox/Projects/kangaroo/meta-matching/manuscript/m_val_dat.pkl"
)
m_test_error = pd.read_pickle(
    join(PROJ_DIR, OUTP_DIR, "m_test_dat.pkl")
    #"/Users/katherine.b/Dropbox/Projects/kangaroo/meta-matching/manuscript/m_test_dat.pkl"
)

hormone_confounds = pd.read_csv(
    join(ABCD_DIR, "core", "physical-health", "ph_y_sal_horm.csv"),
    index_col=['src_subject_id', 'eventname']
).xs('baseline_year_1_arm_1', level=1)

hormone_confounds['hormone_sal_wake_y'] = pd.to_datetime(hormone_confounds['hormone_sal_wake_y'])
hormone_confounds['hormone_sal_start_y'] = pd.to_datetime(hormone_confounds['hormone_sal_start_y'])
hormone_confounds['hormone_sal_end_y'] = pd.to_datetime(hormone_confounds['hormone_sal_end_y'])
hormone_confounds['hormone_sal_freezer_y'] = pd.to_datetime(hormone_confounds['hormone_sal_freezer_y'])
hormone_confounds['wake_time'] = [hormone_confounds['hormone_sal_wake_y'].loc[i].hour + hormone_confounds['hormone_sal_wake_y'].loc[i].minute / 60 for i in hormone_confounds.index]
hormone_confounds['collection_start'] = [hormone_confounds['hormone_sal_start_y'].loc[i].hour + hormone_confounds['hormone_sal_start_y'].loc[i].minute / 60 for i in hormone_confounds.index]
hormone_confounds['collection_end'] = [hormone_confounds['hormone_sal_end_y'].loc[i].hour + hormone_confounds['hormone_sal_end_y'].loc[i].minute / 60 for i in hormone_confounds.index]
hormone_confounds['freeze_time'] = [hormone_confounds['hormone_sal_freezer_y'].loc[i].hour + hormone_confounds['hormone_sal_freezer_y'].loc[i].minute / 60 for i in hormone_confounds.index]

hormone_confounds['collection_duration'] = hormone_confounds['collection_end'] - hormone_confounds['collection_start']
hormone_confounds['freeze_elapse'] =  hormone_confounds['freeze_time'] - hormone_confounds['collection_end']
hormone_confounds['since_wake'] = hormone_confounds['collection_start'] - hormone_confounds['wake_time']
hormone_confounds.to_pickle(join(PROJ_DIR, "baseline_hormone_confounds.pkl"))
hormone_confounds.to_csv(join(PROJ_DIR, "baseline_hormone_confounds.csv"))

dat = pd.concat(
    [
        dat,
        hormone_confounds
    ],
    axis=1
)

dat[dat['pds_p_average'] > 5] = np.nan

dat['puberty_stage'] = dat['pds_p_ss_category_2'].replace(
    {
        1.0: "pre",
        2.0: "early",
        3.0: "mid",
        4.0: "late/post",
        5.0: "late/post",
    }
)

X = "birth_weight + highest_parent_educ_bl + devhx_3_p " \
    "+ household_income_4bins_bl + mri_info_manufacturer + devhx_9_alcohol " \
    "+ devhx_9_tobacco + physical_activity1_y + pds_p_average " \
    "+ sds_p_ss_total + race_ethnicity_c_bl + interview_age " \
    "+ waist_height + cna_p_ss_sum" \
    " + since_wake + hormone_sal_caff_y " \
    "+ hormone_sal_active " \
    "+ freeze_elapse + hormons_sal_freeztemp_y " \
    "+ collection_start + collection_duration"

x_vars = X.split(' + ')

significant = {}

print('\nFemale\n')
for error in ERRORS['F']:
    significant[f'F-{error}'] = {}
    temp = pd.concat(
        [
            dat.loc[f_test_error.index][x_vars + ["site_id_l"]],
            f_test_error[error].rename("error")
        ],
        axis=1
    ).dropna()
    formula = f"error ~ {X}"
    model = smf.mixedlm(
        formula, temp, groups=temp["site_id_l"]
        )
    fitted = model.fit()
    fitted.save(join(PROJ_DIR, OUTP_DIR, f"f-{error}-lme.pkl"))
    print(error, '\tconverged: ', fitted.converged)
    if np.any(fitted.pvalues < 0.05):
        
        for i in fitted.pvalues[fitted.pvalues < 0.05].index:
            significant[f'F-{error}'][i] = {}
            significant[f'F-{error}'][i]['B'] = np.round(fitted.fe_params[i], 3)
            significant[f'F-{error}'][i]['95CI'] = (
                np.round(fitted.conf_int().loc[i][0], 3),
                np.round(fitted.conf_int().loc[i][1], 3)
            )
            significant[f'F-{error}'][i]['p'] = fitted.pvalues[i]
        print(fitted.tvalues[fitted.pvalues < 0.05])
        #print(fitted.summary())
    else:
        print('ns')
print('\nMale\n')
for error in ERRORS['M']:
    significant[f'M-{error}'] = {}
    temp = pd.concat(
        [
            dat.loc[m_test_error.index][x_vars + ["site_id_l"]],
            m_test_error[error].rename("error")
        ],
        axis=1
    ).dropna()
    formula = f"error ~ {X}"
    model = smf.mixedlm(
        formula, temp, groups=temp["site_id_l"]
        )
    fitted = model.fit()
    fitted.save(join(PROJ_DIR, OUTP_DIR, f"m-{error}-lme.pkl"))
    print(error, '\tconverged: ', fitted.converged)
    if np.any(fitted.pvalues < 0.05):
        
        for i in fitted.pvalues[fitted.pvalues < 0.05].index:
            significant[f'M-{error}'][i] = {}
            significant[f'M-{error}'][i]['B'] = np.round(fitted.fe_params[i], 3)
            significant[f'M-{error}'][i]['95CI'] = (
                np.round(fitted.conf_int().loc[i][0], 3),
                np.round(fitted.conf_int().loc[i][1], 3)
            )
            significant[f'M-{error}'][i]['p'] = fitted.pvalues[i]
        print(fitted.tvalues[fitted.pvalues < 0.05])
        #print(fitted.summary())
    else:
        print('ns')
filepath = join(PROJ_DIR, OUTP_DIR, 'error_regression_significant.json')
with open(filepath, "w") as file: 
        json.dump(significant, file)
