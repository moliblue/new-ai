import os, re, json, warnings
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from torch.optim import AdamW
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_recall_fscore_support, accuracy_score, confusion_matrix,
    precision_recall_curve, average_precision_score, roc_auc_score,
)
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns

import shutil

warnings.filterwarnings('ignore')

# ------------------ paths & constants ------------------
CSV_PATH  = 'train.csv'
MODEL_DIR = './bert_multilabel_model'
OUT_DIR   = './outputs_bert_multilabel'
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

OVERALL_TARGET_THRESHOLD = 0.50  # For truth values where target > 0.5

def now_id():
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

# ------------------ device ------------------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

# ------------------ dataset ------------------
class MultilabelToxicityDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length, label_columns):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.label_columns = label_columns

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts.iloc[idx])
        labels = torch.tensor(self.labels.iloc[idx].values, dtype=torch.float)
        enc = self.tokenizer(
            text, truncation=True, padding='max_length',
            max_length=self.max_length, return_tensors='pt'
        )
        return {
            'input_ids': enc['input_ids'].squeeze(0),
            'attention_mask': enc['attention_mask'].squeeze(0),
            'labels': labels
        }

def clean_text(text):
    if pd.isna(text) or text == '':
        return ''
    return ' '.join(str(text).split())

# ------------------ data loader & preprocess ------------------
def load_and_preprocess_multilabel_data(file_path, sample_size=None):
    df = pd.read_csv(file_path)
    print(f"Original dataset shape: {df.shape}")

    df = df.dropna(subset=['comment_text']).copy()
    print(f"Dataset shape after removing NaN: {df.shape}")

    toxicity_columns = ['obscene', 'identity_attack', 'insult', 'threat']  # no severe
    need_cols = set(['comment_text', 'target'] + toxicity_columns)
    missing = [c for c in need_cols if c not in df.columns]
    if missing:
        raise ValueError(f"CSV missing row：{missing}")

    df['comment_text'] = df['comment_text'].apply(clean_text)
    df = df[df['comment_text'].str.len() > 0]

    # 0–1 score -> Binary (threshold 0.3)
    toxic_thr = 0.3
    for col in toxicity_columns:
        df[f'{col}_binary'] = (df[col].fillna(0) > toxic_thr).astype(int)

    label_columns = [f'{c}_binary' for c in toxicity_columns]

    # Overall toxicity (for sampling balance)
    df['is_toxic'] = (df[label_columns].sum(axis=1) > 0).astype(int)

    # 50/50 sampling (based on overall balance)
    if sample_size:
        toxic_df = df[df['is_toxic'] == 1]
        nontoxic_df = df[df['is_toxic'] == 0]
        take_toxic = min(len(toxic_df), sample_size // 2)
        take_non   = min(len(nontoxic_df), sample_size // 2)
        df = pd.concat([
            toxic_df.sample(take_toxic, random_state=42),
            nontoxic_df.sample(take_non, random_state=42)
        ]).sample(frac=1, random_state=42).reset_index(drop=True)

    print(f"Final dataset shape: {df.shape}")
    print(f"Overall toxic: {df['is_toxic'].sum()} | Non-toxic: {(df['is_toxic']==0).sum()}")
    print("\nDistribution of each toxicity type:")
    for col in label_columns:
        cnt = df[col].sum()
        print(f"{col}: {cnt} ({cnt/len(df)*100:.1f}%)")

    return df, label_columns

def create_loaders_from_splits(train_df, val_df, label_columns, tokenizer,
                               batch_size=16, max_length=256):
    print(f"Train size: {len(train_df)} | Validation size: {len(val_df)}")
    train_ds = MultilabelToxicityDataset(
        texts=train_df['comment_text'].reset_index(drop=True),
        labels=train_df[label_columns].reset_index(drop=True),
        tokenizer=tokenizer, max_length=max_length, label_columns=label_columns
    )
    val_ds = MultilabelToxicityDataset(
        texts=val_df['comment_text'].reset_index(drop=True),
        labels=val_df[label_columns].reset_index(drop=True),
        tokenizer=tokenizer, max_length=max_length, label_columns=label_columns
    )
    num_workers = 4 if torch.cuda.is_available() else 0
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=num_workers)
    val_loader   = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader

# ------------------ model detect improve and storing ------------------
class MultilabelBertClassifier(nn.Module):
    def __init__(self, model_name, num_labels, pos_weight=None):
        super().__init__()
        self.bert = AutoModelForSequenceClassification.from_pretrained(
            model_name, num_labels=num_labels, problem_type="multi_label_classification"
        )
        self.pos_weight = pos_weight

    def forward(self, input_ids, attention_mask, labels=None):
        out = self.bert(
            input_ids=input_ids, attention_mask=attention_mask,
            output_hidden_states=False, return_dict=True
        )
        logits = out.logits
        loss = None
        if labels is not None:
            crit = nn.BCEWithLogitsLoss(pos_weight=self.pos_weight) if self.pos_weight is not None else nn.BCEWithLogitsLoss()
            loss = crit(logits, labels)
        return SimpleNamespace(loss=loss, logits=logits)

class MultilabelToxicityClassifier:
    def __init__(self, model_name='distilbert-base-uncased', label_columns=None, pos_weight=None):
        self.label_columns = label_columns or []
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = MultilabelBertClassifier(model_name, len(self.label_columns), pos_weight=pos_weight).to(device)

    def train(self, train_loader, val_loader, epochs=3, learning_rate=2e-5,
              patience=2, min_delta=1e-4, save_dir=None):
        optim = AdamW(self.model.parameters(), lr=learning_rate)
        total_steps = len(train_loader) * epochs
        sched = get_linear_schedule_with_warmup(optim, 0, total_steps)

        best_val = float('inf'); best_state=None; wait=0
        if save_dir: os.makedirs(save_dir, exist_ok=True)

        self.model.train()
        for ep in range(epochs):
            print(f"\nEpoch {ep+1}/{epochs}")
            tot = 0.0
            pbar = tqdm(train_loader, desc="Training", ascii=True, dynamic_ncols=True, leave=False)
            for batch in pbar:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)

                optim.zero_grad()
                out = self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = out.loss; tot += loss.item()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optim.step(); sched.step()
                pbar.set_postfix({'loss': f"{loss.item():.4f}"})

            avg_train = tot / max(1, len(train_loader))
            val_loss  = self.validate(val_loader)
            print(f"Avg train loss: {avg_train:.4f} | Val loss: {val_loss:.4f}")

            if (best_val - val_loss) > min_delta:
                best_val = val_loss; wait = 0
                best_state = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
                if save_dir:
                    best_dir = os.path.join(save_dir, "best")
                    os.makedirs(best_dir, exist_ok=True)
                    self.model.bert.save_pretrained(best_dir)
                    self.tokenizer.save_pretrained(best_dir)
                    with open(os.path.join(save_dir, "best_val_loss.txt"), "w") as f:
                        f.write(str(best_val))
                print(f" Improvement detected. New best: {best_val:.6f}")
            else:
                wait += 1
                print(f"No significant improvement. Patience: {wait}/{patience}")
                if wait >= patience:
                    print("!!! Early stopping."); break

            if save_dir:
                last_dir = os.path.join(save_dir, "last")
                os.makedirs(last_dir, exist_ok=True)
                self.model.bert.save_pretrained(last_dir)
                self.tokenizer.save_pretrained(last_dir)

        if best_state is not None:
            self.model.load_state_dict(best_state)
            print(f"Model restored to best val loss: {best_val:.6f}")

    def validate(self, val_loader):
        self.model.eval()
        tot = 0.0
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validating", ascii=True, dynamic_ncols=True, leave=False):
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)
                out = self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                tot += out.loss.item()
        self.model.train()
        return tot / max(1, len(val_loader))

    def predict(self, data_loader):
        self.model.eval()
        all_trues, all_probs = [], []
        sig = nn.Sigmoid()
        with torch.no_grad():
            for batch in tqdm(data_loader, desc="Predicting", ascii=True, dynamic_ncols=True, leave=False):
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['labels'].to(device)
                logits = self.model(input_ids=input_ids, attention_mask=attention_mask).logits
                probs = sig(logits)
                all_trues.extend(labels.detach().cpu().numpy())
                all_probs.extend(probs.detach().cpu().numpy())
        return np.array(all_trues), np.array(all_probs)

# ------------------ threshold tuning ------------------
def find_best_thresholds(y_true, y_prob, label_columns, grid=None):
    if grid is None:
        grid = np.linspace(0.05, 0.95, 37)
    best = []
    for i, _ in enumerate(label_columns):
        ys = y_true[:, i].astype(int); ps = y_prob[:, i]
        if len(np.unique(ys)) == 1:
            best.append(0.5); continue
        best_t, best_f1 = 0.5, -1
        for t in grid:
            preds = (ps >= t).astype(int)
            _, _, f1, _ = precision_recall_fscore_support(ys, preds, average='binary', zero_division=0)
            if f1 > best_f1: best_f1, best_t = f1, t
        best.append(best_t)
    return np.array(best)

# ------------------ evaluation & printing ------------------
def evaluate_and_print_big_report(y_true, y_pred, y_prob, label_columns, out_dir,
                                  overall_true, overall_name):
    
    os.makedirs(out_dir, exist_ok=True)

     #Overall probability (AP/ROC)
    overall_prob = 1.0 - np.prod(1.0 - y_prob, axis=1)
    overall_pred = (y_pred.sum(axis=1) > 0).astype(int)

    # header two rows
    roc_auc = roc_auc_score(overall_true, overall_prob)
    acc     = accuracy_score(overall_true, overall_pred)
    print(f"roc_auc: {roc_auc:.10f}")
    print(f"accuracy: {acc:.10f}")
    print("classification report")

    # toxic / non_toxic report
    from sklearn.metrics import classification_report
    rep_bin = classification_report(
        overall_true, overall_pred,
        target_names=['non_toxic', 'toxic'],
        zero_division=0, output_dict=True
    )
    # row：toxic, non_toxic
    row_toxic =   ['toxic',
                   rep_bin['toxic']['precision'],
                   rep_bin['toxic']['recall'],
                   rep_bin['toxic']['f1-score'],
                   int(rep_bin['toxic']['support'])]
    row_nontoxic=['non_toxic',
                   rep_bin['non_toxic']['precision'],
                   rep_bin['non_toxic']['recall'],
                   rep_bin['non_toxic']['f1-score'],
                   int(rep_bin['non_toxic']['support'])]

     # Sub-label lines (specified sequence)
    order = ['obscene_binary', 'threat_binary', 'insult_binary', 'identity_attack_binary']
    pretty = {
        'obscene_binary': 'obscene',
        'threat_binary': 'threat',
        'insult_binary': 'insult',
        'identity_attack_binary': 'identity_hate'
    }
    label_to_idx = {lbl: i for i, lbl in enumerate(label_columns)}
    rows_head = [row_toxic, row_nontoxic]
    for lbl in order:
        i = label_to_idx[lbl]
        yt = y_true[:, i].astype(int)
        yp = y_pred[:, i].astype(int)
        p, r, f1, _ = precision_recall_fscore_support(yt, yp, average='binary', zero_division=0)
        rows_head.append([pretty[lbl], p, r, f1, int(yt.sum())])

    # Average row (for 4 sub-tags)
    micro_p, micro_r, micro_f, _ = precision_recall_fscore_support(y_true, y_pred, average='micro', zero_division=0)
    macro_p, macro_r, macro_f, _ = precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)
    wt_p,    wt_r,    wt_f,   _  = precision_recall_fscore_support(y_true, y_pred, average='weighted', zero_division=0)
    smp_p,   smp_r,   smp_f,  _  = precision_recall_fscore_support(y_true, y_pred, average='samples', zero_division=0)
    rows_tail = [
        ['micro avg',    micro_p, micro_r, micro_f, int(y_true.sum())],
        ['macro avg',    macro_p, macro_r, macro_f, int(y_true.sum())],
        ['weighted avg', wt_p,    wt_r,    wt_f,    int(y_true.sum())],
        ['samples avg',  smp_p,   smp_r,   smp_f,   y_true.shape[0]],
    ]

    # print the precision reall , f1 score and support
    cols = ['label','precision','recall','f1-score','support']
    df_head = pd.DataFrame(rows_head, columns=cols)
    df_tail = pd.DataFrame(rows_tail, columns=cols)
    with pd.option_context('display.float_format', '{:.4f}'.format):
        print(df_head.to_string(index=False))
        print("")  # empty one row
        print(df_tail.to_string(index=False))

    # save CSV
    df_out = pd.concat([df_head, df_tail], ignore_index=True)
    df_out.to_csv(os.path.join(out_dir, "classification_report_like_friend.csv"), index=False)

    return df_out, overall_prob, overall_pred

def evaluate_plots_and_basic_tables(y_true, y_pred, y_prob, label_columns, out_dir,
                                    overall_true, overall_prob, overall_pred, overall_name):
    os.makedirs(out_dir, exist_ok=True)

    # Save per-label metrics
    per_label = []
    for i, label in enumerate(label_columns):
        yt = y_true[:, i].astype(int)
        yp = y_pred[:, i].astype(int)
        pr, rc, f1, _ = precision_recall_fscore_support(yt, yp, average='binary', zero_division=0)
        acc = accuracy_score(yt, yp)
        ap  = average_precision_score(yt, y_prob[:, i]) if len(np.unique(yt)) > 1 else 0.0
        per_label.append({'Label': label, 'Precision': pr, 'Recall': rc, 'F1-Score': f1,
                          'Accuracy': acc, 'AP': ap, 'Support(Pos)': int(yt.sum())})
    pd.DataFrame(per_label).to_csv(os.path.join(out_dir, "per_label_metrics.csv"), index=False)

       # Confusion Matrix (Overall + Four Subcategories)
    cm_items = []
    cm_items.append((overall_true.astype(int), overall_pred.astype(int), overall_name))
    for i, label in enumerate(label_columns):
        cm_items.append((y_true[:, i].astype(int), y_pred[:, i].astype(int), label))

    rows, cols = 2, 3
    fig, axes = plt.subplots(rows, cols, figsize=(15, 10)); axes = axes.ravel()
    for i, (yt, yp, title) in enumerate(cm_items):
        if i >= len(axes): break
        cm = confusion_matrix(yt, yp)
        sns.heatmap(cm, annot=True, fmt='d', ax=axes[i], cmap='Blues')
        axes[i].set_title(f'{title}\nConfusion Matrix')
        axes[i].set_xlabel('Predicted'); axes[i].set_ylabel('Actual')
    for j in range(i+1, len(axes)): axes[j].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "confusion_matrices.png"), dpi=300, bbox_inches='tight')
    plt.close()

    # PR curve
    plt.figure(figsize=(12, 8))
    pr, rc, _ = precision_recall_curve(overall_true, overall_prob)
    ap = average_precision_score(overall_true, overall_prob)
    plt.plot(rc, pr, label=f'{overall_name} (AP={ap:.3f})')
    for i, label in enumerate(label_columns):
        pr, rc, _ = precision_recall_curve(y_true[:, i], y_prob[:, i])
        ap = average_precision_score(y_true[:, i], y_prob[:, i]) if len(np.unique(y_true[:, i])) > 1 else 0.0
        pretty = label.replace('_binary','').replace('identity_attack','identity_hate')
        plt.plot(rc, pr, label=f'{pretty} (AP={ap:.3f})')
    plt.xlabel('Recall'); plt.ylabel('Precision'); plt.title('Precision-Recall Curves')
    plt.legend(); plt.grid(True)
    plt.savefig(os.path.join(out_dir, "pr_curves.png"), dpi=300, bbox_inches='tight')
    plt.close()

    # matrix
    plt.figure(figsize=(8, 7))
    yt_int = y_true.astype(int)
    co = yt_int.T @ yt_int
    idx = [c.replace('_binary', '').replace('identity_attack','identity_hate') for c in label_columns]
    dfc = pd.DataFrame(co, index=idx, columns=idx)
    sns.heatmap(dfc, annot=True, fmt='d', cmap='YlOrRd')
    plt.title('Label Co-occurrence Matrix\n(How often labels appear together)')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "label_cooccurrence.png"), dpi=300, bbox_inches='tight')
    plt.close()

# ------------------ sample viewer ------------------
def _short_clean_text(s, max_len=100):
    s = '' if pd.isna(s) else str(s)
    s = re.sub(r'[\r\n\t]+', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s[:max_len] + ("..." if len(s) > max_len else "")

def show_sample_predictions(val_df, y_pred, y_prob, label_columns, out_dir,
                            overall_pred, overall_prob, n_samples=20, print_n=5):
   
    os.makedirs(out_dir, exist_ok=True)
    n = min(n_samples, len(val_df))
    if n == 0:
        print("No samples in validation set."); return
    idxs = np.random.choice(len(val_df), n, replace=False)

    # save csv include sub label
    rows = []
    for idx in idxs:
        raw = val_df.iloc[idx]['comment_text']
        row = {
            'text': _short_clean_text(raw, 120),
            'overall_pred': int(overall_pred[idx]),
            'overall_prob': float(overall_prob[idx]),
        }
        for i, label in enumerate(label_columns):
            row[f'{label}_pred'] = int(y_pred[idx, i])
            row[f'{label}_prob'] = float(y_prob[idx, i])
        rows.append(row)
    df_out = pd.DataFrame(rows)
    fname = f"sample_predictions_{now_id()}.csv"
    df_out.to_csv(os.path.join(out_dir, fname), index=False)

    # control panel print
    print("\n" + "="*100)
    print(f" SAMPLE PREDICTIONS (showing first {min(print_n, n)} below; full CSV saved)")
    print("="*100)
    for rank, idx in enumerate(idxs[:print_n], 1):
        text = val_df.iloc[idx]['comment_text']
        print(f"\n Sample {rank}:")
        print(f"Text: { _short_clean_text(text, 150) }")
        print("-" * 80)

        # overall
        oprob = float(overall_prob[idx])
        oconf = "HIGH" if oprob > 0.7 or oprob < 0.3 else "MEDIUM"
        if int(overall_pred[idx]) == 0:
            print(pd.DataFrame([{
                'Overall': 'NON-TOXIC',
                'Probability': f"{oprob:.3f}",
                'Confidence': oconf
            }]).to_string(index=False))
        else:
            # print overall
            print(pd.DataFrame([{
                'Overall': 'TOXIC',
                'Probability': f"{oprob:.3f}",
                'Confidence': oconf
            }]).to_string(index=False))
            # print sublabel probability confidence
            mini = []
            for i, label in enumerate(label_columns):
                if int(y_pred[idx, i]) == 1:
                    clean = label.replace('_binary','').replace('identity_attack','identity_hate')
                    prob  = float(y_prob[idx, i])
                    conf  = "HIGH" if prob > 0.7 or prob < 0.3 else "MEDIUM"
                    mini.append({'Sub-Label': clean, 'Probability': f"{prob:.3f}", 'Confidence': conf})
            if mini:
                print(pd.DataFrame(mini).to_string(index=False))
            else:
                print("(No sub-label triggered)")

def export_for_streamlit(model_run_dir: str, label_columns, export_dir: str):

    os.makedirs(export_dir, exist_ok=True)
    hf_src = os.path.join(model_run_dir, "best")   # saved in your training loop
    hf_dst = os.path.join(export_dir, "hf")

    # fresh copy of the HF files
    if os.path.exists(hf_dst):
        shutil.rmtree(hf_dst)
    shutil.copytree(hf_src, hf_dst)

    # copy thresholds and label columns if they exist in the run folder
    thr_src = os.path.join(model_run_dir, "best_thresholds.json")
    if os.path.exists(thr_src):
        shutil.copy2(thr_src, os.path.join(export_dir, "best_thresholds.json"))

    lbl_path = os.path.join(export_dir, "label_columns.txt")
    with open(lbl_path, "w") as f:
        f.write("\n".join(label_columns))

    # small metadata
    with open(os.path.join(export_dir, "config.json"), "w") as f:
        json.dump({
            "model_family": "distilbert",
            "problem_type": "multi_label_classification",
            "max_length": 256
        }, f, indent=2)

    print(f"[BUNDLE] Exported BERT serving bundle to: {os.path.abspath(export_dir)}")

# ------------------ main ------------------
def main():
    # ===== spec =====
    BASE_MODEL_NAME = 'distilbert-base-uncased'
    RESUME_FROM = r"./bert_multilabel_model/2025-09-05_12-55-32/best"  # example： restore point
    EPOCHS = 3
    LR     = 2e-5
    BATCH  = 32 if torch.cuda.is_available() else 4
    MAXLEN = 256 if torch.cuda.is_available() else 128
    SAMPLE_SIZE = 50000   # "None" is run all the data

    print("Loading & preprocessing data...")
    df, label_columns = load_and_preprocess_multilabel_data(CSV_PATH, sample_size=SAMPLE_SIZE)

    # target>0.5
    train_df, val_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['is_toxic'])
    overall_true = (val_df['target'].values > OVERALL_TARGET_THRESHOLD).astype(int)

    # running
    run = now_id()
    model_dir = os.path.join(MODEL_DIR, run)
    out_dir   = os.path.join(OUT_DIR, run)
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)
    print(f"[RUN] model_dir = {model_dir}")
    print(f"[RUN] out_dir   = {out_dir}")

    # pos_weight
    pos_rate = train_df[label_columns].mean().values
    pos_w_np = (1 - pos_rate) / np.clip(pos_rate, 1e-6, 1.0)
    pos_w = torch.tensor(pos_w_np, dtype=torch.float, device=device)
    print("pos_weight per label:", np.round(pos_w_np, 2))

    # Initialisation （can continue）
    start_model = RESUME_FROM if RESUME_FROM else BASE_MODEL_NAME
    print(f"Initializing from: {start_model}")
    clf = MultilabelToxicityClassifier(start_model, label_columns, pos_weight=pos_w)

    # DataLoader
    train_loader, val_loader = create_loaders_from_splits(
        train_df, val_df, label_columns, clf.tokenizer, batch_size=BATCH, max_length=MAXLEN
    )

    # training
    clf.train(train_loader, val_loader, epochs=EPOCHS, learning_rate=LR, patience=2, min_delta=1e-4, save_dir=model_dir)

    # calculate probability
    y_true, y_prob = clf.predict(val_loader)

    # change the value and run again
    best_ts = find_best_thresholds(y_true.astype(int), y_prob, label_columns)
    y_pred = (y_prob >= best_ts[None, :]).astype(int)
    with open(os.path.join(model_dir, "best_thresholds.json"), "w") as f:
        json.dump({lbl: float(t) for lbl, t in zip(label_columns, best_ts)}, f, indent=2)
    print("Best per-label thresholds:", {lbl: round(float(t),3) for lbl, t in zip(label_columns, best_ts)})

    # report classification
    overall_name = f"overall_target>{OVERALL_TARGET_THRESHOLD:.2f}"
    df_report, overall_prob, overall_pred = evaluate_and_print_big_report(
        y_true.astype(int), y_pred, y_prob, label_columns, out_dir,
        overall_true=overall_true, overall_name=overall_name
    )

    # graf
    evaluate_plots_and_basic_tables(
        y_true.astype(int), y_pred, y_prob, label_columns, out_dir,
        overall_true=overall_true, overall_prob=overall_prob, overall_pred=overall_pred, overall_name=overall_name
    )

    # random sample test (optional)
    show_sample_predictions(val_df, y_pred, y_prob, label_columns, out_dir,
                            overall_pred=overall_pred, overall_prob=overall_prob)

    # store label
    with open(os.path.join(model_dir, "label_columns.txt"), "w") as f:
        f.write("\n".join(label_columns))

    export_dir = "./models/bert"          # <— streamlit model
    export_for_streamlit(model_dir, label_columns, export_dir)

    print(f"\n=== COMPLETE ===")
    print(f"Model dir: {os.path.abspath(model_dir)}")
    print(f"Eval  dir: {os.path.abspath(out_dir)}")
    return clf, df_report

if __name__ == "__main__":
    try:
        clf, results = main()
        print("\n=== ALL DONE ===")
    except Exception as e:
        print("Error:", e)
        import traceback; traceback.print_exc()
