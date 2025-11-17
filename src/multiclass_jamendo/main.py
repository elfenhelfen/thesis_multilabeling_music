import os
import argparse
from datetime import datetime
from pathlib import Path
from typing import Type
from dotenv import load_dotenv

from config import *
from data_pipeline import *
from evaluation.plotting import *
from evaluation.result_logger import log_results_to_csv, print_results
from models import ModelChoiGlobal, ModelChoiDouble, ModelChoiOriginal, BaseModel

load_dotenv(dotenv_path=Path(__file__).resolve().parents[2] / ".env")

TW_ORIG = int(os.getenv("TARGET_WIDTH_MODEL_CHOI_ORIGINAL", 1366))
TW_GLOBAL = int(os.getenv("TARGET_WIDTH_MODEL_CHOI_GLOBAL", 2732))
TW_DOUBLE = int(os.getenv("TARGET_WIDTH_MODEL_CHOI_DOUBLE", 2732))

# Daten vorbereiten
def prepare_data(target_width, max_samples=None):
    path_list = create_path_list(PATH_MELSPECS)
    df_raw = load_tsv(TAG_PATH)
    #print(analyze_column(df_raw, 4))
    df_clean = clean_df(df_raw)
    df_clean = add_path_to_df(df_clean, path_list)
    df_clean = tag_spalte(df_clean)

    tag_list = get_list_of_all_tags(TAG_LIST_PATH)
    num_labels = len(tag_list)

    df_encoded = encode_tags(df_clean, tag_list)

    if max_samples is not None:
        # deterministisch & schnell
        df_encoded = df_encoded.sample(n=min(max_samples, len(df_encoded)), random_state=42).reset_index(drop=True)

    df_train, df_val, df_test = split_data(df_encoded)

    train_dataset, _ = create_dataset(df_train, args.batch_size, target_width)
    val_dataset, _ = create_dataset(df_val, args.batch_size, target_width)
    test_dataset, _ = create_dataset(df_test, args.batch_size, target_width)

    return train_dataset, val_dataset, test_dataset, num_labels

def make_run_folder(model_name, base_dir="plots"):
    try:
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        run_folder = os.path.join(base_dir, f"{model_name}_{timestamp}/")
        os.makedirs(run_folder, exist_ok=True)
        return run_folder
    except Exception as e:
        print(f"Fehler beim Training von {model_name}: {e}")

def train_model(
    model_class: Type[BaseModel],
    model_name: str,
    train_dataset, val_dataset, test_dataset,
    target_width: int, num_labels: int, run_folder: str,
    pooling_types=None
):
    results, roc_data, pr_data, auc_histories, pr_auc_histories, lr_histories = [], [], [], [], [], []
    variants = pooling_types or [None]

    for variant in variants:
        # bauen
        model = model_class(pooling_type=variant) if variant is not None else model_class()
        model.build(input_shape=(96, target_width, 1), num_labels=num_labels)

        # trainieren
        train_time, auc_h, pr_auc_h, lr_h = model.train(train_dataset, args.epochs, val_dataset=val_dataset, run_folder=run_folder)
        eval_result = model.evaluate_and_collect(test_dataset, pooling_type=variant)

        # sammeln
        roc_data.append(((variant or model_name), eval_result["fpr"], eval_result["tpr"]))
        pr_data.append(((variant or model_name), eval_result["recall"], eval_result["precision"]))
        auc_histories.append(((variant or model_name), auc_h))
        pr_auc_histories.append(((variant or model_name), pr_auc_h))
        lr_histories.append(((variant or model_name), lr_h))

        for ep, (roc_auc, pr_auc, lr) in enumerate(zip(auc_h, pr_auc_h, lr_h), start=1):
            results.append({"Modell": model_name if variant is None else f"{model_name}:{variant}",
                            "Epoche": ep, "Trainingszeit (s)": round(train_time, 2),
                            "ROC-AUC": round(float(roc_auc), 4),
                            "PR-AUC": round(float(pr_auc), 4),
                            "Lernrate": round(float(lr), 6)})

    # logging + plots
    df = log_results_to_csv(results, filename=os.path.join(run_folder, "results.csv"))
    print_results(df)

    r_auc = [(lbl, [round(float(a), 4) for a in hist]) for lbl, hist in auc_histories]
    r_pr  = [(lbl, [round(float(a), 4) for a in hist]) for lbl, hist in pr_auc_histories]
    r_lr  = [(lbl, [round(float(a), 6) for a in hist]) for lbl, hist in lr_histories]

    plot_roc_comparison(roc_data, title=f"ROC – {model_name}", save_path=os.path.join(run_folder, "roc.png"))
    plot_pr_comparison(pr_data,  title=f"PR  – {model_name}",  save_path=os.path.join(run_folder, "pr.png"))
    plot_auc_over_epochs(r_auc,  title=f"AUC über Epochen – {model_name}",     save_path=os.path.join(run_folder, "auc_epochs.png"))
    plot_pr_auc_over_epochs(r_pr,title=f"PR-AUC über Epochen – {model_name}",   save_path=os.path.join(run_folder, "pr_auc_epochs.png"))
    plot_lr_over_epochs(r_lr,    title=f"Lernrate über Epochen – {model_name}", save_path=os.path.join(run_folder, "lr_epochs.png"))


def log_and_plot_single_model_results(
    model_name: str,
    results: list,
    roc_data: list,
    pr_data: list,
    auc_history_data: list,
    run_folder: str,
    lr_history_data: list,
    pr_auc_history_data: list,
):
    # Logging + CSV
    result_file_path = os.path.join(run_folder, "results.csv")
    df_results = log_results_to_csv(results, filename=result_file_path)
    print_results(df_results)

    rounded_auc_history_data = [
        (label, [round(float(auc), 4) for auc in history])
        for label, history in auc_history_data
    ]

    rounded_lr_history_data = [
        (label, [round(float(lr), 6) for lr in history])
        for label, history in lr_history_data
    ]

    rounded_pr_auc_history_data = [
        (label, [round(float(pr), 4) for pr in history])
        for label, history in pr_auc_history_data
    ]

    # Plots
    print(f"\n📊 Generiere ROC/PR Plots für {model_name}...")
    plot_roc_comparison(roc_data, title=f"ROC Curve – {model_name}", save_path=os.path.join(run_folder, "roc.png"))
    plot_pr_comparison(pr_data, title=f"PR Curve – {model_name}", save_path=os.path.join(run_folder, "pr.png"))
    plot_auc_over_epochs(rounded_auc_history_data, title=f"AUC über Epochen – {model_name}", save_path=os.path.join(run_folder, "auc_epochs.png"))
    plot_pr_auc_over_epochs(rounded_pr_auc_history_data, title=f"PR-AUC über Epochen – {model_name}", save_path=os.path.join(run_folder, "pr_auc_epochs.png"))
    plot_lr_over_epochs(rounded_lr_history_data, title=f"Lernrate über Epochen – {model_name}",save_path=os.path.join(run_folder, "lr_epochs.png"))


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Train Choi models on MTG-Jamendo")

    parser.add_argument(
        "--batch_size",
        type=int,
        default=BATCH_SIZE,
        help="Batch size for training"
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=EPOCHS,
        help="Number of training epochs"
    )

    parser.add_argument(
        "--model",
        type=str,
        choices=["choi_orig", "choi_double", "choi_global"],
        required=True,
        help="Which model to run"
    )

    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Limit number of samples for debugging (default: None = full dataset)",
    )

    args = parser.parse_args()

    # Modellwahl
    selected_model = args.model
    RUN_ORIG = selected_model == "choi_orig"
    RUN_DOUBLE = selected_model == "choi_double"
    RUN_GLOBAL = selected_model == "choi_global"

    experiments = [
        {"enabled": RUN_ORIG, "name": "ModelChoiOriginal", "cls": ModelChoiOriginal, "tw": TW_ORIG, "pooling": None},
        {"enabled": RUN_DOUBLE, "name": "ModelChoiDouble", "cls": ModelChoiDouble, "tw": TW_DOUBLE, "pooling": None},
        {"enabled": RUN_GLOBAL, "name": "ModelChoiGlobal", "cls": ModelChoiGlobal, "tw": TW_GLOBAL,
         "pooling": ["avg", "max"]},
    ]


    for exp in experiments:
        if not exp["enabled"]:
            continue
        pooling_info = f", pooling={exp['pooling']}" if exp["pooling"] else ""
        print(f"\n Running {exp['name']} with target_width={exp['tw']}{pooling_info}")
        train_ds, val_ds, test_ds, n_labels = prepare_data(
            exp["tw"],
            max_samples=args.max_samples
        )
        run_folder = make_run_folder(f"{exp['name']}_{exp['tw']}")
        train_model(exp["cls"], exp["name"], train_ds, val_ds, test_ds, exp["tw"], n_labels, run_folder,
                    pooling_types=exp["pooling"])
