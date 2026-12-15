PYTHONPATH := /home/gd25222/george/repos/timeseries_GAMs/src:/home/gd25222/george/repos/timeseries_GAMs/ptsbenchmark

MODEL ?= tsfresh_bayesian_ridge
DATASET ?= electricity_nips
CORE ?= 0

.PHONY: run_one_dataset

run_one_pts_dataset_one_cpu:
	PYTHONPATH=$(PYTHONPATH) taskset -c $(CORE) python ./ptsbenchmark/run.py \
		--config ptsbenchmark/config/default/$(MODEL).yaml \
		--data.data_manager.init_args.dataset $(DATASET) \
		--data.data_manager.init_args.path ./ptsbenchmark/datasets \
		--trainer.default_root_dir ./src/exps/$(MODEL)

run_one_pts_dataset_many_cpu:
	PYTHONPATH=$(PYTHONPATH) python ./ptsbenchmark/run.py \
		--config ptsbenchmark/config/default/$(MODEL).yaml \
		--data.data_manager.init_args.dataset $(DATASET) \
		--data.data_manager.init_args.path ./ptsbenchmark/datasets \
		--trainer.default_root_dir ./src/exps/$(MODEL)

run_all_pts_datasets_dlinear_multistep:
	CUDA_VISIBLE_DEVICES=0 ./run_probts_all_datasets.sh dlinear

run_all_pts_datasets_dlinear_autoreg:
	CUDA_VISIBLE_DEVICES=0 ./run_probts_all_datasets.sh dlinear_autoreg

run_all_pts_datasets_gams_autoreg:
	 FIRST_CPU=18 TOTAL_CPUS=24 ./run_gams_on_probts_all_datasets.sh

run_all_pts_datasets_gams_autoreg_cross:
	 DATASETS="etth1 etth2 ettm1 ettm2 exchange_ltsf illness_ltsf exchange" \
	 FIRST_CPU=0 TOTAL_CPUS=35 GPUS="0 1" JOBS_PER_GPU=6 \
	 LOG_DIR=$(CURDIR)/src/exps/2026_10_probTS_all_data_gams_autoregres_cross_ar2_3lags \
	 ./run_gams_on_probts_all_datasets.sh src/configs/gams/gams_autoreg_probts_cross.yaml

run_nbeats_on_dysts_data_for_paper_lorenz:
	CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python src/run_commands/run_nbeats_on_dysts_data_for_paper.py --systems Lorenz --compare

run_nbeats_on_dysts_data_for_paper_all_systems:
	CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python src/run_commands/run_nbeats_on_dysts_data_for_paper.py --systems all --compare

run_nbeats_on_dysts_data_for_paper_all_systems_multiple_times:
	CUDA_VISIBLE_DEVICES=0 ./run_nbeats_on_dysts_data_for_paper_repeat.sh 9 --systems all

run_nbeats_on_dysts_data_autoreg_ntf:
	GPUS="0 1" JOBS_PER_GPU=8 FIRST_CPU=0 TOTAL_CPUS=35 ./run_nbeats_dysts_autoreg_ntf_all_systems_gpu.sh

run_gams_on_dysts_data_all_systems:
	GPUS="0 1" JOBS_PER_GPU=6 FIRST_CPU=0 TOTAL_CPUS=35 ./run_gams_on_dysts_all_systems.sh

run_horizon_on_gams_results_all_systems:
	CUDA_VISIBLE_DEVICES=0 ./run_dysts_gams_horizon_on_all_systems.sh

show_dysts_smape_results_ours_vs_paper:
	PYTHONPATH=.:src:ptsbenchmark python ./src/analysis/chaos_results/results_ours_vs_paper.py

generate_gams_smape_vs_lyapunov_vpt:
	PYTHONPATH=.:src:ptsbenchmark python src/analysis/chaos_results/gam_smape_vs_lyapunov.py

recalculate_gams_smape_vs_lyapunov_vpt:
	PYTHONPATH=.:src:ptsbenchmark python src/analysis/chaos_results/gam_smape_vs_lyapunov.py --aggregate_only   # re-plot only

compare_one_shot_fig3_to_gams:
	python src/analysis/chaos_results/compute_one_shot_paper_fig3_from_forecasts.py
	python src/analysis/chaos_results/vpt_comparisons.py

compare_all_probTS_results:
	python src/analysis/ptsbenchmark_results/compare_probts_results.py --gam_head dense --out_dir src/analysis/ptsbenchmark_results/figures_dense
	python src/analysis/ptsbenchmark_results/compare_probts_results.py --gam_head best_val --out_dir src/analysis/ptsbenchmark_results/figures_best_val

make_datasets_for_gams_vs_dlinear:
	PYTHONPATH=.:src:ptsbenchmark python src/our_models/dlinear_vs_gams/make_datasets.py --check

run_dlinear_vs_gams_cpu:
	GPUS="" FIRST_CPU=0 TOTAL_CPUS=40 CORES_PER_JOB=1 ./run_dlinear_vs_gams.sh