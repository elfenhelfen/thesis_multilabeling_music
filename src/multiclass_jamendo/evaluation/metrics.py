from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, precision_recall_curve

def evaluate_multilabel(y_true, y_pred):
    roc_auc = roc_auc_score(y_true, y_pred, average='macro')
    pr_auc = average_precision_score(y_true, y_pred, average='macro')
    return roc_auc, pr_auc

def get_mean_curves(y_true, y_pred):
    fpr, tpr, _ = roc_curve(y_true.ravel(), y_pred.ravel())
    precision, recall, _ = precision_recall_curve(y_true.ravel(), y_pred.ravel())
    return fpr, tpr, recall, precision
