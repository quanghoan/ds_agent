"""
main.py — CLI entry point
Usage:
    python main.py --demo
    python main.py --backend ollama --file data.csv --target col
    export GROQ_API_KEY=gsk_xxx && python main.py --backend groq --file data.csv --target col
    python main.py --backend ollama --interactive
"""
from __future__ import annotations
import argparse, sys, os
from pathlib import Path
from typing  import Optional

sys.path.insert(0, str(Path(__file__).parent))


def run_demo() -> None:
    """Demo không cần LLM: chạy Iris classification pipeline trực tiếp."""
    print("\n" + "="*70)
    print("  ML AGENT — DEMO MODE (no LLM needed, Iris dataset)")
    print("="*70 + "\n")

    from sklearn.datasets import load_iris
    import pandas as pd
    os.makedirs("outputs", exist_ok=True)

    iris = load_iris(as_frame=True)
    df   = iris.frame.copy()
    df["species"] = iris.target_names[iris.target]
    demo_path = "outputs/iris_demo.csv"
    df.to_csv(demo_path, index=False)
    print(f"  Dataset saved: {demo_path}\n")

    from tools import (
        load_data, describe_data, eda_analysis, preprocess_data,
        split_data, train_model, tune_model, evaluate_model,
        compare_models, generate_report,
    )

    pipeline = [
        ("load_data",       lambda: load_data(demo_path)),
        ("describe_data",   lambda: describe_data(target_col="species")),
        ("eda_analysis",    lambda: eda_analysis(target_col="species")),
        ("preprocess_data", lambda: preprocess_data(
            target_col="species", scaler="robust", encode_strategy="label"
        )),
        ("split_data",      lambda: split_data(test_size=0.2, stratify=True)),
        ("train_model",     lambda: train_model(
            models=["xgboost", "lightgbm", "random_forest", "logistic_regression"]
        )),
        ("tune_model",      lambda: tune_model(model_name="xgboost", n_trials=30)),
        ("evaluate_model",  lambda: evaluate_model()),
        ("compare_models",  lambda: compare_models()),
        ("generate_report", lambda: generate_report(title="Iris Classification Report")),
    ]

    for step_name, fn in pipeline:
        print(f"  >>> {step_name}")
        try:
            result = fn()
            if result.get("status") == "error":
                print(f"      ERROR: {result['error']}")
            else:
                res = result.get("result", {})
                if isinstance(res, dict):
                    for k, v in list(res.items())[:8]:
                        if k != "classification_report":
                            print(f"      {k}: {str(v)[:100]}")
        except Exception as e:
            print(f"      EXCEPTION: {e}")
        print()

    print("="*70)
    print("  DONE — outputs/ folder contains plots and report.md")
    print("="*70 + "\n")


def run_agent(backend: str, file_path: str, target_col: str, task: str = "") -> None:
    from agent import MLAgent
    if not task:
        task = (
            f"Analyze '{file_path}', build full ML pipeline to predict '{target_col}'. "
            f"Load data, EDA, preprocess, split, train xgboost/lightgbm/random_forest, "
            f"tune best model with Optuna, evaluate, compare all models, generate report."
        )
    MLAgent(backend=backend).run(task)


def run_interactive(backend: str) -> None:
    from agent import MLAgent
    agent = MLAgent(backend=backend)
    print(f"\n  ML Agent interactive mode — backend={backend}. Type 'quit' to exit.\n")
    while True:
        try:
            task = input("  Task > ").strip()
        except (KeyboardInterrupt, EOFError):
            break
        if task.lower() in ("quit", "exit", "q", ""):
            break
        agent.run(task)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ML Agent — Free LLM + Full ML Pipeline")
    parser.add_argument("--backend",     default="ollama",
                        choices=["ollama", "groq", "huggingface"])
    parser.add_argument("--file",        default="")
    parser.add_argument("--target",      default="")
    parser.add_argument("--task",        default="")
    parser.add_argument("--demo",        action="store_true")
    parser.add_argument("--interactive", action="store_true")
    args = parser.parse_args()

    if args.demo:
        run_demo()
    elif args.interactive:
        run_interactive(args.backend)
    elif args.file and args.target:
        run_agent(args.backend, args.file, args.target, args.task)
    else:
        parser.print_help()
        print("\n  Quick start:  python main.py --demo")
