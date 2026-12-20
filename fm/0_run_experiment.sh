

python3 benchmark_tabicl.py \
    --device cpu \
    --threads 4 \
    --output results_tabicl


python3 plot_results.py --output results_tabicl


python3 benchmark_tabicl.py \
    --baselines \
    --baseline-mode tuned \
    --baseline-jobs 2 \
    --output results_comparative