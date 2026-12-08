
import json, gzip
import numpy as np
import os

def load_paper_nbeats_smape():
    dysts_data_paper_results_file = 'dysts_data/dysts_data/benchmarks/results/results_test_multivariate__pts_per_period_100__periods_12.json.gz'

    with gzip.open(dysts_data_paper_results_file, "rt") as f:
        dysts_data_paper_results = json.load(f)

    paper_smape_results = {}
    for system in dysts_data_paper_results:
        smape = dysts_data_paper_results[system]['NBEATSModel']['smape']
        if system not in paper_smape_results:
            paper_smape_results[system] = [smape]
        else:
            paper_smape_results[system].append(smape)

    paper_smape = [paper_smape_results[system][0] for system in paper_smape_results]

    return paper_smape_results, paper_smape

def load_our_nbeats_smape():
    our_smape_results = {}
    our_horizon_results = {}
    for i in range(1, 4):
        dysts_data_results_file = f'src/exps/2026_10_dysts_nbeats_ours_paper_reproduction/results_multivariate__pts_per_period_100__periods_12_mine_v{i}.json'

        with open(dysts_data_results_file, 'r') as drf:
            dysts_data_results = json.load(drf)

        for system in dysts_data_results:
            smape = dysts_data_results[system]['NBEATSModel']['smape']
            horizon_cum_lyap = dysts_data_results[system]['NBEATSModel']['valid_horizon_cum_lyap']
            if system not in our_smape_results:
                our_smape_results[system] = [smape]
                our_horizon_results[system] = [horizon_cum_lyap]
                if horizon_cum_lyap is not None:
                    our_horizon_results[system] = [horizon_cum_lyap]
                else:
                    our_horizon_results[system] = [np.nan]
            else:
                our_smape_results[system].append(smape)
                if horizon_cum_lyap is not None:
                    our_horizon_results[system].append(horizon_cum_lyap)
                else:
                    our_horizon_results[system].append(np.nan)
    '''
    mean_smapes = []
    std_smapes = []
    mean_horizons = []
    std_horizons = []
    for system in dysts_data_results:
        mean_smapes.append(np.nanmean(our_smape_results[system]))
        std_smapes.append(np.nanstd(our_smape_results[system]))
        mean_horizons.append(np.nanmean(our_horizon_results[system]))
        std_horizons.append(np.nanstd(our_horizon_results[system]))
    '''
    return our_smape_results, our_horizon_results

def load_gams_smape():
    dysts_with_gams_result_folder = 'src/exps/2026_11_dysts_gams_ar2_3lags'

    smape_all_systems = {}
    horizon_cum_lyap = {}

    for path, _, _ in os.walk(dysts_with_gams_result_folder):
        if path == dysts_with_gams_result_folder or 'job_logs' in path or 'gams_horizon_logs' in path:
            continue

        with open(os.path.join(path, 'result.json'), 'r') as drf:
            system_results = json.load(drf)

        system = list(system_results.keys())[0]
        try:
            smape_all_systems[system] = system_results[system]['GAMAutoReg']['smape']
        except KeyError:
            smape_all_systems[system] = None
        try:
            horizon_cum_lyap[system] = system_results[system]['GAMAutoReg']['valid_horizon_cum_lyap']
        except KeyError:
            horizon_cum_lyap[system] = None

    return smape_all_systems, horizon_cum_lyap


def load_nbeats_autoreg_ntf_smape():
    dysts_with_nbeats_autoreg_result_folder = 'src/exps/2026_12_dysts_nbeats_autoregrs_ntf'

    smape_all_systems = {}
    horizon_cum_lyap = {}

    for path, _, _ in os.walk(dysts_with_nbeats_autoreg_result_folder):
        if path == dysts_with_nbeats_autoreg_result_folder or 'job_logs' in path:
            continue

        with open(os.path.join(path, 'result.json'), 'r') as drf:
            system_results = json.load(drf)

        system = list(system_results.keys())[0]
        try:
            smape_all_systems[system] = system_results[system]['NBEATSAutoReg']['smape']
        except KeyError:
            smape_all_systems[system] = None
        try:
            horizon_cum_lyap[system] = system_results[system]['NBEATSAutoReg']['valid_horizon_cum_lyap']
        except KeyError:
            horizon_cum_lyap[system] = None

    return smape_all_systems, horizon_cum_lyap