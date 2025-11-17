import os
import matplotlib.pyplot as plt
import numpy as np

def plot_roc_comparison(curves, title="ROC Curve Vergleich", save_path="plots/roc_comparison.png"):
    plt.figure(figsize=(8, 6))
    for label, fpr, tpr in curves:
        plt.plot(fpr, tpr, label=label)
    plt.title(title)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()

def plot_pr_comparison(curves, title="PR Curve Vergleich", save_path="plots/pr_comparison.png"):
    plt.figure(figsize=(8, 6))
    for label, recall, precision in curves:
        plt.plot(recall, precision, label=label)
    plt.title(title)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()

def plot_auc_over_epochs(auc_histories, title="ROC-AUC über Epochen", save_path="plots/roc_auc_over_epochs.png"):
    plt.figure(figsize=(8, 6))
    for label, auc_values in auc_histories:
        rounded_auc = [round(float(auc), 4) for auc in auc_values]
        plt.plot(range(1, len(rounded_auc) + 1), rounded_auc, label=label)
    plt.title(title)
    plt.xlabel("Epoche")
    plt.ylabel("AUC")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()

def plot_pr_auc_over_epochs(pr_auc_histories, title="PR-AUC über Epochen", save_path="plots/pr_auc_over_epochs.png"):
    plt.figure(figsize=(8, 6))
    for label, pr_auc_values in pr_auc_histories:
        rounded_pr_auc = [round(float(pr), 4) for pr in pr_auc_values]
        plt.plot(range(1, len(rounded_pr_auc) + 1), rounded_pr_auc, label=label)
    plt.title(title)
    plt.xlabel("Epoche")
    plt.ylabel("PR-AUC")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()

def plot_lr_over_epochs(lr_histories, title="Lernrate über Epochen", save_path="plots/lr_over_epochs.png"):
    plt.figure(figsize=(8, 6))
    for label, lr_values in lr_histories:
        rounded_lr = [round(float(lr), 6) for lr in lr_values]
        epochs = range(1, len(rounded_lr) + 1)
        plt.plot(epochs, rounded_lr, label=label, linestyle='--', marker='x')

    plt.title(title)
    plt.xlabel("Epoche")
    plt.ylabel("Lernrate")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()