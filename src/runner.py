"""Launch runs, each one in its own process (common to the three tracks).

Why: a crash only loses the run in progress, and the memory (TensorFlow, arrays) is
released at the end of every run. Finished runs are skipped, so after a crash it is
enough to launch the same command again.

This module does not import TensorFlow: the heavy imports happen in the child processes.
"""
import multiprocessing as mp

from src.training import has_test, is_done, run_dir, run_name


def _worker(config, evaluate_test, robustness):
    # Heavy imports here, inside the child process only
    from src.robustness import evaluate_robustness
    from src.training import evaluate_on_test, run_experiment

    name = run_experiment(config, evaluate_test=evaluate_test)  # skipped if already done
    if evaluate_test:
        evaluate_on_test(name)  # also fills test_predictions.csv for the old runs
    if robustness:
        evaluate_robustness(name)


def _nothing_to_do(config, evaluate_test, robustness):
    return (
        is_done(config)
        and (not evaluate_test or has_test(config))
        and (not robustness or (run_dir(config) / "robustness.csv").is_file())
    )


def run_all(configs, evaluate_test=False, robustness=False):
    """Run every config (list of complete configs, seed included). Returns the failed names.

    evaluate_test=True : the run is also evaluated on the test set (finalists only).
    robustness=True    : the run is also evaluated on the degraded test set (src/robustness.py).
    """
    context = mp.get_context("spawn")  # the default on Windows, explicit for every system
    failed = []
    for i, config in enumerate(configs, start=1):
        name = run_name(config)
        if _nothing_to_do(config, evaluate_test, robustness):
            print(f"[{i}/{len(configs)}] skip {name} (already done)")
            continue
        print(f"[{i}/{len(configs)}] run  {name}")
        process = context.Process(target=_worker, args=(config, evaluate_test, robustness))
        process.start()
        process.join()
        if process.exitcode != 0:
            print(f"   FAILED (exit code {process.exitcode}) : {name}")
            failed.append(name)

    print(f"\n{len(configs) - len(failed)}/{len(configs)} runs OK")
    if failed:
        print("Launch the same command again to retry (finished runs are skipped). Failed:")
        for name in failed:
            print("  ", name)
    return failed
