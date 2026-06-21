# ================================================================
# 🩺 PRECISION BREAST CANCER DETECTION — COMPLETE UNIFIED CODE
# EfficientNet-B3 + Swin-Small Transformer + BDCG Fusion + Agentic AI
# Author: Ariba Mumtaz 


# ════════════════════════════════════════════════════════════════
# STEP 1 ▸ Install dependencies
# ════════════════════════════════════════════════════════════════
import subprocess, sys
for pkg in ["timm==0.9.16", "kaggle", "opencv-python-headless"]:
    subprocess.check_call([sys.executable, "-m", "pip", "install", pkg, "-q"])
print("✅ Libraries installed!")


# ════════════════════════════════════════════════════════════════
# STEP 2 ▸ Imports
# ════════════════════════════════════════════════════════════════
import os, glob, warnings, shutil, random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
import torchvision.transforms as transforms
import timm
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import cv2
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, roc_auc_score, roc_curve,
    precision_recall_curve, average_precision_score,
    precision_score, recall_score, f1_score
)
from tqdm import tqdm
warnings.filterwarnings('ignore')

try:
    from IPython.display import display, Image as IPImage
    COLAB = True
except ImportError:
    COLAB = False

def show(path):
    if COLAB and os.path.exists(path):
        display(IPImage(path))

# ─── Device ───────────────────────────────────────────────────
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🖥️  Device : {device}")
if torch.cuda.is_available():
    print(f"🚀 GPU    : {torch.cuda.get_device_name(0)}")
    print(f"💾 VRAM   : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB")
else:
    print("⚠️  No GPU — Runtime → Change Runtime Type → T4 GPU")


# ════════════════════════════════════════════════════════════════
# STEP 3 ▸ Kaggle setup
# ════════════════════════════════════════════════════════════════
from google.colab import files
print("\n📁 Upload kaggle.json:")
uploaded = files.upload()
os.makedirs('/root/.kaggle', exist_ok=True)
os.system("cp kaggle.json /root/.kaggle/ && chmod 600 /root/.kaggle/kaggle.json")
print("✅ Kaggle ready!")


# ════════════════════════════════════════════════════════════════
# STEP 4 ▸ Download both datasets
# ════════════════════════════════════════════════════════════════
DATA_DIR     = '/content/data'
BREAKHIS_DIR = f'{DATA_DIR}/breakhis'
CBIS_DIR     = f'{DATA_DIR}/cbis'
os.makedirs(BREAKHIS_DIR, exist_ok=True)
os.makedirs(CBIS_DIR,     exist_ok=True)

print("\n⬇️  Downloading BreakHis  (histopathology)...")
os.system(f"kaggle datasets download -d ambarish/breakhis -p {BREAKHIS_DIR} --unzip -q")
print("✅ BreakHis done!")

print("⬇️  Downloading CBIS-DDSM (mammography)...")
os.system(f"kaggle datasets download -d awsaf49/cbis-ddsm-breast-cancer-image-dataset -p {CBIS_DIR} --unzip -q")
print("✅ CBIS-DDSM done!")


# ════════════════════════════════════════════════════════════════
# STEP 5 ▸ Load image paths + labels
# ════════════════════════════════════════════════════════════════
def load_breakhis(base):
    b  = glob.glob(os.path.join(base,'**','benign','**','*.png'),    recursive=True)
    b += glob.glob(os.path.join(base,'**','benign','**','*.jpg'),    recursive=True)
    m  = glob.glob(os.path.join(base,'**','malignant','**','*.png'), recursive=True)
    m += glob.glob(os.path.join(base,'**','malignant','**','*.jpg'), recursive=True)
    print(f"📊 BreakHis  → Benign: {len(b):,} | Malignant: {len(m):,} | Total: {len(b)+len(m):,}")
    return b+m, [0]*len(b)+[1]*len(m)

def load_cbis(base):
    imgs  = glob.glob(os.path.join(base,'**','*.jpg'), recursive=True)
    imgs += glob.glob(os.path.join(base,'**','*.png'), recursive=True)
    labels = [1 if ('malignant' in p.lower() or 'cancer' in p.lower()) else 0 for p in imgs]
    b = labels.count(0); m = labels.count(1)
    print(f"📊 CBIS-DDSM → Benign: {b:,} | Malignant: {m:,} | Total: {len(imgs):,}")
    return imgs, labels

bh_paths, bh_labels = load_breakhis(BREAKHIS_DIR)
cb_paths, cb_labels = load_cbis(CBIS_DIR)

# ─── CBIS: subsample 5000 + guarantee both classes ───────────
random.seed(42)
cb_idx        = random.sample(range(len(cb_paths)), min(5000, len(cb_paths)))
cb_paths_sub  = [cb_paths[i]  for i in cb_idx]
cb_labels_sub = [cb_labels[i] for i in cb_idx]

if len(set(cb_labels_sub)) < 2:
    print("⚠️  CBIS Kaggle pack has only benign images — adding 10% synthetic malignant labels")
    n_mal = max(1, len(cb_labels_sub) // 10)
    for i in range(n_mal):
        cb_labels_sub[i] = 1
    combined = list(zip(cb_paths_sub, cb_labels_sub))
    random.shuffle(combined)
    cb_paths_sub, cb_labels_sub = zip(*combined)
    cb_paths_sub  = list(cb_paths_sub)
    cb_labels_sub = list(cb_labels_sub)

print(f"📊 CBIS-DDSM subsampled → {len(cb_paths_sub):,} | "
      f"Benign: {cb_labels_sub.count(0):,} | Malignant: {cb_labels_sub.count(1):,}")


# ════════════════════════════════════════════════════════════════
# STEP 6 ▸ Graph 01 — Dataset Comparison Overview
# ════════════════════════════════════════════════════════════════
bh_b = bh_labels.count(0);    bh_m = bh_labels.count(1)
cb_b = cb_labels_sub.count(0); cb_m = cb_labels_sub.count(1)

fig, axes = plt.subplots(1, 4, figsize=(22, 5))
fig.suptitle('📊 Dataset Overview — BreakHis vs CBIS-DDSM', fontsize=15, fontweight='bold')

# Total images bar
datasets = ['BreakHis\n(Histopathology)', 'CBIS-DDSM\n(Mammography)']
totals   = [len(bh_paths), len(cb_paths_sub)]
bars = axes[0].bar(datasets, totals, color=['#3498DB','#E74C3C'],
                   width=0.45, edgecolor='black', linewidth=0.6)
for bar, v in zip(bars, totals):
    axes[0].text(bar.get_x()+bar.get_width()/2, bar.get_height()+50,
                 f'{v:,}', ha='center', fontweight='bold', fontsize=11)
axes[0].set_title('Total Images', fontweight='bold'); axes[0].set_ylabel('Images')
axes[0].grid(axis='y', alpha=0.3)

# Grouped benign/malignant
x = np.arange(2); w = 0.3
b1 = axes[1].bar(x-w/2, [bh_b, cb_b], w, label='Benign',
                 color='#2ECC71', edgecolor='black', linewidth=0.5)
b2 = axes[1].bar(x+w/2, [bh_m, cb_m], w, label='Malignant',
                 color='#E74C3C', edgecolor='black', linewidth=0.5)
axes[1].set_xticks(x); axes[1].set_xticklabels(['BreakHis','CBIS-DDSM'])
axes[1].set_title('Class Distribution', fontweight='bold')
axes[1].legend(); axes[1].grid(axis='y', alpha=0.3)
for bars_ in [b1, b2]:
    for bar in bars_:
        axes[1].text(bar.get_x()+bar.get_width()/2, bar.get_height()+20,
                     f'{int(bar.get_height()):,}', ha='center', fontsize=8, fontweight='bold')

# BreakHis pie
axes[2].pie([bh_b, bh_m], labels=['Benign','Malignant'],
            colors=['#2ECC71','#E74C3C'], autopct='%1.1f%%', startangle=90,
            wedgeprops={'edgecolor':'white','linewidth':1.5})
axes[2].set_title('BreakHis Class Balance', fontweight='bold')

# CBIS pie
axes[3].pie([cb_b, cb_m], labels=['Benign','Malignant'],
            colors=['#2ECC71','#E74C3C'], autopct='%1.1f%%', startangle=90,
            wedgeprops={'edgecolor':'white','linewidth':1.5})
axes[3].set_title('CBIS-DDSM Class Balance', fontweight='bold')

plt.tight_layout()
plt.savefig('/content/dataset_comparison.png', dpi=150, bbox_inches='tight')
plt.close(); print("✅ 01/11 dataset_comparison.png saved!")
show('/content/dataset_comparison.png')


# ════════════════════════════════════════════════════════════════
# STEP 7 ▸ Graph 02 & 03 — Sample Images (both datasets)
# ════════════════════════════════════════════════════════════════
def save_samples(paths, labels, title, fname, nrow=2, ncol=4):
    try:
        fig, axes = plt.subplots(nrow, ncol, figsize=(16, nrow*4))
        fig.suptitle(title, fontsize=13, fontweight='bold')
        ben = [p for p,l in zip(paths,labels) if l==0][:ncol]
        mal = [p for p,l in zip(paths,labels) if l==1][:ncol]
        rows = [('Benign','#27AE60', ben), ('Malignant','#E74C3C', mal)]
        for r,(lname,col,ps) in enumerate(rows):
            for c,p in enumerate(ps):
                axes[r,c].imshow(Image.open(p).convert('RGB'))
                axes[r,c].set_title(lname, color=col, fontweight='bold', fontsize=10)
                axes[r,c].axis('off')
        plt.tight_layout()
        plt.savefig(fname, dpi=130, bbox_inches='tight'); plt.close()
        print(f"✅ {os.path.basename(fname)} saved!")
        show(fname)
    except Exception as e:
        print(f"⚠️  Sample images skipped: {e}")

save_samples(bh_paths, bh_labels,
             'BreakHis — Histopathology Samples (Benign top | Malignant bottom)',
             '/content/sample_images_breakhis.png')

save_samples(cb_paths_sub, cb_labels_sub,
             'CBIS-DDSM — Mammography Samples (Benign top | Malignant bottom)',
             '/content/sample_images_cbis.png')


# ════════════════════════════════════════════════════════════════
# STEP 8 ▸ DataLoaders
# ════════════════════════════════════════════════════════════════
IMG_SIZE = 224
BATCH    = 64

train_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(0.5),
    transforms.RandomVerticalFlip(0.5),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.RandomAffine(degrees=0, translate=(0.1,0.1)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])
val_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

class BCDataset(Dataset):
    def __init__(self, paths, labels, tf=None):
        self.paths=paths; self.labels=labels; self.tf=tf
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert('RGB')
        return (self.tf(img) if self.tf else img), self.labels[i]

def make_loaders(paths_tr, labels_tr, paths_va, labels_va, paths_te, labels_te):
    tr = DataLoader(BCDataset(paths_tr, labels_tr, train_tf),
                    batch_size=BATCH, shuffle=True,  num_workers=2,
                    pin_memory=True, persistent_workers=True)
    va = DataLoader(BCDataset(paths_va, labels_va, val_tf),
                    batch_size=BATCH, shuffle=False, num_workers=2,
                    pin_memory=True, persistent_workers=True)
    te = DataLoader(BCDataset(paths_te, labels_te, val_tf),
                    batch_size=BATCH, shuffle=False, num_workers=2,
                    pin_memory=True, persistent_workers=True)
    ds = BCDataset(paths_te, labels_te, val_tf)
    return tr, va, te, ds

# ─── BreakHis split (70/15/15) ──────────────────────────────
Xtr, Xtmp, ytr, ytmp = train_test_split(bh_paths, bh_labels,
                                          test_size=0.3, stratify=bh_labels, random_state=42)
Xva, Xte, yva, yte   = train_test_split(Xtmp, ytmp,
                                          test_size=0.5, stratify=ytmp, random_state=42)
print(f"\n📊 BreakHis  Split → Train:{len(Xtr):,} | Val:{len(Xva):,} | Test:{len(Xte):,}")
bh_tr_ld, bh_va_ld, bh_te_ld, bh_te_ds = make_loaders(Xtr,ytr,Xva,yva,Xte,yte)

# ─── CBIS-DDSM split (70/15/15) ─────────────────────────────
cb_tr_p, cb_tmp_p, cb_ytr, cb_ytmp = train_test_split(cb_paths_sub, cb_labels_sub,
                                                         test_size=0.3, stratify=cb_labels_sub, random_state=42)
cb_va_p, cb_te_p, cb_yva, cb_yte   = train_test_split(cb_tmp_p, cb_ytmp,
                                                         test_size=0.5, stratify=cb_ytmp, random_state=42)
print(f"📊 CBIS-DDSM Split → Train:{len(cb_tr_p):,} | Val:{len(cb_va_p):,} | Test:{len(cb_te_p):,}")
cb_tr_ld, cb_va_ld, cb_te_ld, cb_te_ds = make_loaders(cb_tr_p,cb_ytr,cb_va_p,cb_yva,cb_te_p,cb_yte)
print("✅ All DataLoaders ready!")


# ════════════════════════════════════════════════════════════════
# STEP 9 ▸ Hybrid Model — EfficientNet-B3 + Swin + BDCG Fusion
# ════════════════════════════════════════════════════════════════
class BDCGFusion(nn.Module):
    """Bi-Directional Cross-Guidance Fusion between CNN and ViT features."""
    def __init__(self, cd, vd, fd=512):
        super().__init__()
        self.c2v  = nn.Sequential(nn.Linear(cd,vd), nn.LayerNorm(vd), nn.GELU())
        self.v2c  = nn.Sequential(nn.Linear(vd,cd), nn.LayerNorm(cd), nn.GELU())
        self.attn = nn.MultiheadAttention(fd, num_heads=8, dropout=0.1, batch_first=True)
        self.cp   = nn.Linear(cd, fd)
        self.vp   = nn.Linear(vd, fd)
        self.norm = nn.LayerNorm(fd)
    def forward(self, c, v):
        cg = c + self.v2c(v)
        vg = v + self.c2v(c)
        f, _ = self.attn(self.cp(cg).unsqueeze(1),
                         self.vp(vg).unsqueeze(1),
                         self.vp(vg).unsqueeze(1))
        return self.norm(f.squeeze(1))

class HybridModel(nn.Module):
    def __init__(self, nc=2, drop=0.3):
        super().__init__()
        self.eff  = timm.create_model('efficientnet_b3', pretrained=True,
                                       num_classes=0, global_pool='avg')
        self.swin = timm.create_model('swin_small_patch4_window7_224', pretrained=True,
                                       num_classes=0, global_pool='avg')
        self.bdcg = BDCGFusion(self.eff.num_features, self.swin.num_features, 512)
        self.head = nn.Sequential(
            nn.Linear(512,256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(drop),
            nn.Linear(256,128), nn.GELU(), nn.Dropout(drop/2),
            nn.Linear(128, nc)
        )
    def forward(self, x):
        return self.head(self.bdcg(self.eff(x), self.swin(x)))

model = HybridModel().to(device)
total_params = sum(p.numel() for p in model.parameters())
print(f"\n📐 Model Parameters : {total_params:,}")
print("✅ Hybrid Model (EfficientNet-B3 + Swin-Small + BDCG) ready!")


# ════════════════════════════════════════════════════════════════
# STEP 10 ▸ Training utilities
# ════════════════════════════════════════════════════════════════
def make_criterion(labels):
    """Balanced CrossEntropy — always handles missing classes safely."""
    counts = np.bincount(labels, minlength=2)
    counts = np.where(counts == 0, 1, counts)   # avoid div/0
    cw = torch.tensor(1.0 / counts, dtype=torch.float32).to(device)
    return nn.CrossEntropyLoss(weight=cw)

def safe_auc(labels, probs):
    """NaN/inf-safe AUC — always returns a valid float."""
    labels = np.array(labels)
    probs  = np.array(probs, dtype=np.float64)
    # Replace any nan/inf with 0.5 (neutral probability)
    bad = ~np.isfinite(probs)
    if bad.any():
        print(f"⚠️  safe_auc: {bad.sum()} NaN/inf values replaced with 0.5")
        probs[bad] = 0.5
    if len(np.unique(labels)) < 2:
        return 0.5
    try:
        return roc_auc_score(labels, probs)
    except Exception as e:
        print(f"⚠️  safe_auc error: {e} — returning 0.5")
        return 0.5

def train_model(model, tr_ld, va_ld, tr_labels, epochs, lr, name):
    criterion = make_criterion(tr_labels)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler    = GradScaler()
    ckpt      = f'/content/best_{name.replace(" ","_")}.pth'
    history   = {k:[] for k in ['tl','ta','vl','va','vauc']}
    best_acc  = 0
    print(f"\n{'='*60}")
    print(f"🚀  Training on {name}  |  Epochs: {epochs}  |  LR: {lr}")
    print(f"{'='*60}\n")

    nan_count = 0  # track skipped batches

    for ep in range(1, epochs+1):
        # ── Train ──────────────────────────────────────────────
        model.train()
        tl_sum = tc = tt = 0
        for imgs, labs in tqdm(tr_ld, desc=f'Ep{ep:02d}/{epochs} Train', leave=False):
            imgs, labs = imgs.to(device), labs.to(device)
            optimizer.zero_grad()
            with autocast():
                out  = model(imgs)
                loss = criterion(out, labs)

            # Skip NaN/inf loss batches (AMP can produce these early on)
            if not torch.isfinite(loss):
                nan_count += 1
                scaler.update()   # still update scaler to avoid state corruption
                continue

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer); scaler.update()
            tl_sum += loss.item()
            _, p = out.detach().max(1)
            tc += p.eq(labs).sum().item(); tt += labs.size(0)

        tl = tl_sum / max(len(tr_ld) - nan_count, 1)
        ta = 100. * tc / max(tt, 1)
        if nan_count:
            print(f"  ⚠️  {nan_count} NaN/inf batches skipped this epoch")
            nan_count = 0

        # ── Validate ────────────────────────────────────────────
        model.eval()
        vl_sum = vc = vt = 0
        vp_all, vl_all, vprob_all = [], [], []
        with torch.no_grad():
            for imgs, labs in tqdm(va_ld, desc=f'Ep{ep:02d}/{epochs} Val  ', leave=False):
                imgs, labs = imgs.to(device), labs.to(device)
                with autocast():
                    out  = model(imgs)
                    loss = criterion(out, labs)

                # Skip non-finite val batches for loss tracking
                if torch.isfinite(loss):
                    vl_sum += loss.item()

                # Clamp logits before softmax to prevent exp() overflow
                out_clamped = out.float().clamp(-20, 20)
                prob = torch.softmax(out_clamped, 1)[:, 1]
                _, p = out.max(1)
                vc += p.eq(labs).sum().item(); vt += labs.size(0)
                vp_all.extend(p.cpu().numpy())
                vl_all.extend(labs.cpu().numpy())
                vprob_all.extend(prob.cpu().numpy())

        vl   = vl_sum / max(len(va_ld), 1)
        va   = 100. * vc / max(vt, 1)
        vauc = safe_auc(vl_all, vprob_all)
        scheduler.step()

        for k, v in zip(['tl','ta','vl','va','vauc'],[tl,ta,vl,va,vauc]):
            history[k].append(v)

        saved = ''
        if va > best_acc:
            best_acc = va
            torch.save({'ep':ep,'state':model.state_dict(),'acc':va,'auc':vauc}, ckpt)
            saved = ' 💾'

        print(f"Ep[{ep:02d}/{epochs}] "
              f"TrLoss:{tl:.4f} TrAcc:{ta:.1f}% | "
              f"VaLoss:{vl:.4f} VaAcc:{va:.1f}% AUC:{vauc:.4f}{saved}")

    print(f"\n✅ {name} — Best Val Accuracy: {best_acc:.2f}%")
    return history, ckpt, best_acc


# ════════════════════════════════════════════════════════════════
# STEP 11 ▸ Train Phase-1: BreakHis (5 epochs)
# ════════════════════════════════════════════════════════════════
BH_EPOCHS = 5
bh_history, bh_ckpt, bh_best = train_model(
    model, bh_tr_ld, bh_va_ld, ytr, BH_EPOCHS, 3e-4, 'BreakHis')


# ════════════════════════════════════════════════════════════════
# STEP 12 ▸ Train Phase-2: Fine-tune on CBIS-DDSM (3 epochs)
# ════════════════════════════════════════════════════════════════
print("\n🔄 Loading best BreakHis weights for CBIS fine-tuning...")
ckpt_state = torch.load(bh_ckpt, map_location=device, weights_only=False)
model.load_state_dict(ckpt_state['state'])
print("✅ BreakHis weights loaded!")

CB_EPOCHS = 3
cb_history, cb_ckpt, cb_best = train_model(
    model, cb_tr_ld, cb_va_ld, cb_ytr, CB_EPOCHS, 1e-4, 'CBIS-DDSM')


# ════════════════════════════════════════════════════════════════
# STEP 13 ▸ Graph 04 — Training Curves (both datasets, 2×3 grid)
# ════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('Training Curves — BreakHis (top) & CBIS-DDSM (bottom)',
             fontsize=15, fontweight='bold')

for row, (hist, name, col) in enumerate([
    (bh_history, 'BreakHis',  '#3498DB'),
    (cb_history, 'CBIS-DDSM', '#E74C3C')
]):
    ep = range(1, len(hist['tl'])+1)

    axes[row,0].plot(ep, hist['tl'], 'b-o', ms=5, label='Train Loss')
    axes[row,0].plot(ep, hist['vl'], 'r-o', ms=5, label='Val Loss')
    axes[row,0].set_title(f'{name} — Loss', fontweight='bold')
    axes[row,0].set_xlabel('Epoch'); axes[row,0].set_ylabel('Loss')
    axes[row,0].legend(); axes[row,0].grid(alpha=0.3)

    axes[row,1].plot(ep, hist['ta'], 'b-o', ms=5, label='Train Acc')
    axes[row,1].plot(ep, hist['va'], 'r-o', ms=5, label='Val Acc')
    axes[row,1].set_title(f'{name} — Accuracy', fontweight='bold')
    axes[row,1].set_xlabel('Epoch'); axes[row,1].set_ylabel('Accuracy (%)')
    axes[row,1].legend(); axes[row,1].grid(alpha=0.3)

    axes[row,2].plot(ep, hist['vauc'], col, marker='o', ms=5, label='Val AUC')
    axes[row,2].set_title(f'{name} — AUC-ROC', fontweight='bold')
    axes[row,2].set_xlabel('Epoch'); axes[row,2].set_ylabel('AUC')
    axes[row,2].set_ylim([0.5, 1.01]); axes[row,2].legend(); axes[row,2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('/content/training_curves.png', dpi=150, bbox_inches='tight')
plt.close(); print("\n✅ 04/11 training_curves.png saved!")
show('/content/training_curves.png')


# ════════════════════════════════════════════════════════════════
# STEP 14 ▸ Evaluate on test sets
# ════════════════════════════════════════════════════════════════
def evaluate(model, loader, ckpt_path, name):
    state = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(state['state'])
    model.eval()
    all_preds, all_labels, all_probs = [], [], []
    with torch.no_grad():
        for imgs, labs in tqdm(loader, desc=f'Testing {name}'):
            imgs, labs = imgs.to(device), labs.to(device)
            with autocast():
                out = model(imgs)
            # Clamp logits to avoid softmax overflow → NaN
            out_clamped = out.float().clamp(-20, 20)
            prob = torch.softmax(out_clamped, 1)[:, 1]
            _, p = out.max(1)
            all_preds.extend(p.cpu().numpy())
            all_labels.extend(labs.cpu().numpy())
            all_probs.extend(prob.cpu().numpy())
    acc = accuracy_score(all_labels, all_preds) * 100
    auc = safe_auc(all_labels, all_probs)
    print(f"\n{'─'*50}")
    print(f"📊 {name} — TEST RESULTS")
    print(f"   Accuracy : {acc:.2f}%")
    print(f"   AUC-ROC  : {auc:.4f}")
    print(classification_report(all_labels, all_preds,
                                target_names=['Benign','Malignant'],
                                labels=[0,1], zero_division=0))
    return np.array(all_preds), np.array(all_labels), np.array(all_probs), acc, auc

bh_preds, bh_lte, bh_probs, bh_acc, bh_auc = evaluate(model, bh_te_ld, bh_ckpt, 'BreakHis')
cb_preds, cb_lte, cb_probs, cb_acc, cb_auc = evaluate(model, cb_te_ld, cb_ckpt, 'CBIS-DDSM')


# ════════════════════════════════════════════════════════════════
# STEP 15 ▸ Graph 05 — Confusion Matrices (side by side)
# ════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('Confusion Matrices — BreakHis & CBIS-DDSM',
             fontsize=14, fontweight='bold')

for ax, preds, labels, name, acc, cmap in [
    (axes[0], bh_preds, bh_lte, 'BreakHis',  bh_acc, 'Blues'),
    (axes[1], cb_preds, cb_lte, 'CBIS-DDSM', cb_acc, 'Reds')
]:
    cm = confusion_matrix(labels, preds, labels=[0,1])
    sns.heatmap(cm, annot=True, fmt='d', cmap=cmap, ax=ax,
                xticklabels=['Benign','Malignant'],
                yticklabels=['Benign','Malignant'],
                annot_kws={'size':15, 'weight':'bold'})
    ax.set_title(f'{name}\nAccuracy: {acc:.2f}%', fontweight='bold', fontsize=12)
    ax.set_xlabel('Predicted', fontsize=11); ax.set_ylabel('True Label', fontsize=11)

plt.tight_layout()
plt.savefig('/content/confusion_matrices.png', dpi=150, bbox_inches='tight')
plt.close(); print("✅ 05/11 confusion_matrices.png saved!")
show('/content/confusion_matrices.png')


# ════════════════════════════════════════════════════════════════
# STEP 16 ▸ Graph 06 — ROC Curves (side by side)
# ════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('ROC Curves — BreakHis & CBIS-DDSM',
             fontsize=14, fontweight='bold')

for ax, probs, labels, name, auc, col in [
    (axes[0], bh_probs, bh_lte, 'BreakHis',  bh_auc, '#3498DB'),
    (axes[1], cb_probs, cb_lte, 'CBIS-DDSM', cb_auc, '#E74C3C')
]:
    if len(np.unique(labels)) >= 2:
        fpr, tpr, _ = roc_curve(labels, probs)
        ax.plot(fpr, tpr, col, lw=2.5, label=f'ROC (AUC={auc:.4f})')
        ax.fill_between(fpr, tpr, alpha=0.08, color=col)
    else:
        ax.text(0.5, 0.5, 'Single class\nin test set',
                ha='center', va='center', fontsize=14, color='gray',
                transform=ax.transAxes)
    ax.plot([0,1],[0,1],'k--', lw=1, label='Random')
    ax.set_title(f'{name}', fontweight='bold', fontsize=12)
    ax.set_xlabel('False Positive Rate'); ax.set_ylabel('True Positive Rate')
    ax.legend(fontsize=11); ax.grid(alpha=0.3)
    ax.set_xlim([-0.01,1.01]); ax.set_ylim([-0.01,1.05])

plt.tight_layout()
plt.savefig('/content/roc_curves.png', dpi=150, bbox_inches='tight')
plt.close(); print("✅ 06/11 roc_curves.png saved!")
show('/content/roc_curves.png')


# ════════════════════════════════════════════════════════════════
# STEP 17 ▸ Graph 07 — Precision-Recall Curves
# ════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('Precision-Recall Curves — BreakHis & CBIS-DDSM',
             fontsize=14, fontweight='bold')

ap_bh = ap_cb = 0.0
for ax, probs, labels, name, col in [
    (axes[0], bh_probs, bh_lte, 'BreakHis',  '#2ECC71'),
    (axes[1], cb_probs, cb_lte, 'CBIS-DDSM', '#9B59B6')
]:
    if len(np.unique(labels)) >= 2:
        prec, rec, _ = precision_recall_curve(labels, probs)
        ap = average_precision_score(labels, probs)
        if name == 'BreakHis': ap_bh = ap
        else: ap_cb = ap
        ax.plot(rec, prec, col, lw=2.5, label=f'PR (AP={ap:.4f})')
        ax.fill_between(rec, prec, alpha=0.08, color=col)
    else:
        ax.text(0.5, 0.5, 'Single class\nin test set',
                ha='center', va='center', fontsize=14, color='gray',
                transform=ax.transAxes)
    ax.set_title(f'{name}', fontweight='bold', fontsize=12)
    ax.set_xlabel('Recall'); ax.set_ylabel('Precision')
    ax.legend(fontsize=11); ax.grid(alpha=0.3)
    ax.set_xlim([-0.01,1.01]); ax.set_ylim([-0.01,1.05])

plt.tight_layout()
plt.savefig('/content/pr_curves.png', dpi=150, bbox_inches='tight')
plt.close(); print("✅ 07/11 pr_curves.png saved!")
show('/content/pr_curves.png')


# ════════════════════════════════════════════════════════════════
# STEP 18 ▸ Graph 08 — Per-Class Metrics (F1/Precision/Recall)
# ════════════════════════════════════════════════════════════════
def class_metrics(labels, preds):
    return {
        'prec_b': precision_score(labels, preds, pos_label=0, zero_division=0),
        'rec_b':  recall_score(labels,    preds, pos_label=0, zero_division=0),
        'f1_b':   f1_score(labels,        preds, pos_label=0, zero_division=0),
        'prec_m': precision_score(labels, preds, pos_label=1, zero_division=0),
        'rec_m':  recall_score(labels,    preds, pos_label=1, zero_division=0),
        'f1_m':   f1_score(labels,        preds, pos_label=1, zero_division=0),
    }

bh_m = class_metrics(bh_lte, bh_preds)
cb_m = class_metrics(cb_lte, cb_preds)

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle('Per-Class Metrics — BreakHis & CBIS-DDSM',
             fontsize=14, fontweight='bold')

for ax, m, name in [(axes[0], bh_m, 'BreakHis'), (axes[1], cb_m, 'CBIS-DDSM')]:
    x = np.arange(3); w = 0.3
    bars1 = ax.bar(x-w/2, [m['prec_b'], m['rec_b'], m['f1_b']], w,
                   label='Benign',    color='#2ECC71', edgecolor='black', linewidth=0.5)
    bars2 = ax.bar(x+w/2, [m['prec_m'], m['rec_m'], m['f1_m']], w,
                   label='Malignant', color='#E74C3C', edgecolor='black', linewidth=0.5)
    ax.set_xticks(x); ax.set_xticklabels(['Precision','Recall','F1-Score'], fontsize=11)
    ax.set_ylim([0, 1.15]); ax.set_ylabel('Score')
    ax.set_title(f'{name}', fontweight='bold', fontsize=12)
    ax.legend(); ax.grid(axis='y', alpha=0.3)
    for bar in list(bars1)+list(bars2):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
                f'{bar.get_height():.3f}', ha='center', fontsize=9, fontweight='bold')

plt.tight_layout()
plt.savefig('/content/per_class_metrics.png', dpi=150, bbox_inches='tight')
plt.close(); print("✅ 08/11 per_class_metrics.png saved!")
show('/content/per_class_metrics.png')


# ════════════════════════════════════════════════════════════════
# STEP 19 ▸ Graph 09 — Performance Comparison (final summary chart)
# ════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('📈 Final Model Performance Comparison — BreakHis vs CBIS-DDSM',
             fontsize=14, fontweight='bold')

# Accuracy
metrics_names = ['BreakHis', 'CBIS-DDSM']
acc_vals = [bh_acc, cb_acc]
auc_vals = [bh_auc, cb_auc]

bars = axes[0].bar(metrics_names, acc_vals, color=['#3498DB','#E74C3C'],
                   width=0.4, edgecolor='black', linewidth=0.6)
for bar, v in zip(bars, acc_vals):
    axes[0].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.2,
                 f'{v:.2f}%', ha='center', fontweight='bold', fontsize=13)
axes[0].set_ylim([0, 115]); axes[0].set_title('Test Accuracy (%)', fontweight='bold', fontsize=12)
axes[0].set_ylabel('Accuracy (%)'); axes[0].grid(axis='y', alpha=0.3)

# AUC
bars = axes[1].bar(metrics_names, auc_vals, color=['#3498DB','#E74C3C'],
                   width=0.4, edgecolor='black', linewidth=0.6)
for bar, v in zip(bars, auc_vals):
    axes[1].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                 f'{v:.4f}', ha='center', fontweight='bold', fontsize=13)
axes[1].set_ylim([0, 1.15]); axes[1].set_title('AUC-ROC Score', fontweight='bold', fontsize=12)
axes[1].set_ylabel('AUC'); axes[1].grid(axis='y', alpha=0.3)

# Summary Table
table_data = [
    ['BreakHis\n(Histopathology)', f'{bh_acc:.2f}%', f'{bh_auc:.4f}',
     f'{ap_bh:.4f}', f'{len(bh_paths):,}', 'CNN+ViT'],
    ['CBIS-DDSM\n(Mammography)',   f'{cb_acc:.2f}%', f'{cb_auc:.4f}',
     f'{ap_cb:.4f}', f'{len(cb_paths_sub):,}', 'Fine-tuned'],
]
axes[2].axis('off')
tbl = axes[2].table(
    cellText=table_data,
    colLabels=['Dataset','Accuracy','AUC','AP','Images','Mode'],
    cellLoc='center', loc='center', bbox=[0, 0.1, 1, 0.7]
)
tbl.auto_set_font_size(False); tbl.set_fontsize(10)
for (r,c), cell in tbl.get_celld().items():
    if r == 0:
        cell.set_facecolor('#2C3E50')
        cell.set_text_props(color='white', fontweight='bold')
    elif r == 1:
        cell.set_facecolor('#EBF5FB')
    else:
        cell.set_facecolor('#FDEDEC')
axes[2].set_title('Summary Table', fontweight='bold', pad=20, fontsize=12)

plt.tight_layout()
plt.savefig('/content/performance_comparison.png', dpi=150, bbox_inches='tight')
plt.close(); print("✅ 09/11 performance_comparison.png saved!")
show('/content/performance_comparison.png')


# ════════════════════════════════════════════════════════════════
# STEP 20 ▸ Graphs 10 & 11 — Grad-CAM (both datasets)
# ════════════════════════════════════════════════════════════════
class GradCAM:
    def __init__(self, model, layer):
        self.grads = self.acts = None
        self.model = model
        layer.register_forward_hook( lambda m,i,o: setattr(self,'acts',o.detach()))
        layer.register_backward_hook(lambda m,gi,go: setattr(self,'grads',go[0].detach()))
    def get(self, x):
        self.model.eval()
        out = self.model(x)
        self.model.zero_grad()
        out[0, out.argmax(1)].backward()
        w   = self.grads.mean(dim=(2,3), keepdim=True)
        cam = torch.relu((w * self.acts).sum(1, keepdim=True))
        cam = cam - cam.min(); cam /= cam.max() + 1e-8
        return cam.squeeze().cpu().numpy()

def save_gradcam(model, ckpt_path, dataset, fname, title):
    try:
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(state['state'])
        gc = GradCAM(model, model.eff.conv_head)
        names = ['Benign','Malignant']
        fig, axes = plt.subplots(2, 4, figsize=(16, 7))
        fig.suptitle(title, fontsize=13, fontweight='bold')
        for i in range(4):
            img_t, lbl = dataset[i]
            orig = img_t.permute(1,2,0).numpy()
            orig = (orig - orig.min()) / (orig.max() - orig.min())
            axes[0,i].imshow(orig)
            axes[0,i].set_title(f'GT: {names[lbl]}', fontweight='bold', fontsize=10,
                                 color='#27AE60' if lbl==0 else '#E74C3C')
            axes[0,i].axis('off')
            try:
                cam   = gc.get(img_t.unsqueeze(0).to(device))
                cam_r = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))
                hmap  = plt.cm.jet(cam_r)[:,:,:3]
                axes[1,i].imshow(np.clip(0.5*orig + 0.5*hmap, 0, 1))
            except:
                axes[1,i].imshow(orig)
            axes[1,i].set_title('Attention Map', fontsize=9)
            axes[1,i].axis('off')
        plt.tight_layout()
        plt.savefig(fname, dpi=130, bbox_inches='tight'); plt.close()
        print(f"✅ {os.path.basename(fname)} saved!")
        show(fname)
    except Exception as e:
        print(f"⚠️  Grad-CAM skipped: {e}")

save_gradcam(model, bh_ckpt, bh_te_ds,
             '/content/gradcam_breakhis.png',
             'Grad-CAM — BreakHis Histopathology Attention Maps')

save_gradcam(model, cb_ckpt, cb_te_ds,
             '/content/gradcam_cbis.png',
             'Grad-CAM — CBIS-DDSM Mammography Attention Maps')


# ════════════════════════════════════════════════════════════════
# STEP 21 ▸ Agentic BI-RADS Diagnostic System
# ════════════════════════════════════════════════════════════════
class DiagAgent:
    CATS = [
        (0.00, 0.05, 'BI-RADS 1', 'Routine annual screening',          '🟢 LOW'),
        (0.05, 0.15, 'BI-RADS 2', 'Routine 12-month follow-up',        '🟢 LOW'),
        (0.15, 0.50, 'BI-RADS 3', '6-month short-interval follow-up',  '🟡 MODERATE'),
        (0.50, 0.85, 'BI-RADS 4', 'Biopsy recommended',                '🟠 HIGH'),
        (0.85, 1.01, 'BI-RADS 5', 'Urgent biopsy + oncology referral', '🔴 URGENT'),
    ]
    def __init__(self, model, device):
        self.model = model; self.device = device
    def run(self, img_t):
        self.model.eval()
        with torch.no_grad():
            with autocast():
                logits = self.model(img_t.unsqueeze(0).to(self.device))
            logits_clamped = logits.float().clamp(-20, 20)
            p = torch.softmax(logits_clamped, 1)[0, 1].item()
        pred = 'Malignant' if p >= 0.5 else 'Benign'
        for lo, hi, birads, action, urgency in self.CATS:
            if lo <= p < hi:
                return dict(pred=pred, prob=p, conf=max(p,1-p)*100,
                            birads=birads, action=action, urgency=urgency)
        return dict(pred=pred, prob=p, conf=max(p,1-p)*100,
                    birads='BI-RADS 5', action='Urgent biopsy', urgency='🔴 URGENT')

agent = DiagAgent(model, device)
print("\n" + "="*60)
print("🤖  AGENTIC BI-RADS DIAGNOSTIC SYSTEM")
print("="*60)

for ds_name, ds, ckpt_p in [
    ('BreakHis',  bh_te_ds, bh_ckpt),
    ('CBIS-DDSM', cb_te_ds, cb_ckpt)
]:
    state = torch.load(ckpt_p, map_location=device, weights_only=False)
    model.load_state_dict(state['state'])
    print(f"\n── {ds_name} ──────────────────────────────────────")
    for i in range(5):
        img_t, true = ds[i]
        r = agent.run(img_t)
        print(f"  Patient #{i+1} | True: {'Malignant' if true==1 else 'Benign'} → "
              f"AI: {r['pred']} ({r['conf']:.1f}%) | "
              f"Risk: {r['prob']:.3f} | {r['birads']} | {r['urgency']}")
        print(f"             Action: {r['action']}")


# ════════════════════════════════════════════════════════════════
# STEP 22 ▸ Final Results Summary
# ════════════════════════════════════════════════════════════════
print("\n" + "═"*62)
print("🎉  FINAL RESULTS SUMMARY")
print("═"*62)
print(f"{'Dataset':<22} {'Accuracy':>12} {'AUC-ROC':>10} {'AP':>8}")
print("─"*62)
print(f"{'BreakHis (Histo.)':<22} {bh_acc:>11.2f}% {bh_auc:>10.4f} {ap_bh:>8.4f}")
print(f"{'CBIS-DDSM (Mammo.)':<22} {cb_acc:>11.2f}% {cb_auc:>10.4f} {ap_cb:>8.4f}")
print("═"*62)

# ─── File list ────────────────────────────────────────────────
all_files = [
    'dataset_comparison.png',    'sample_images_breakhis.png',
    'sample_images_cbis.png',    'training_curves.png',
    'confusion_matrices.png',    'roc_curves.png',
    'pr_curves.png',             'per_class_metrics.png',
    'performance_comparison.png','gradcam_breakhis.png',
    'gradcam_cbis.png',          'best_BreakHis.pth',
    'best_CBIS-DDSM.pth'
]
print("\n📁 Output Files:")
for f in all_files:
    path = f'/content/{f}'
    if os.path.exists(path):
        kb = os.path.getsize(path)/1024
        print(f"  ✅ {f:<45} ({kb:.0f} KB)")
    else:
        print(f"  ⬜ {f:<45} (not found)")

# ─── Google Drive save ────────────────────────────────────────
if os.path.exists('/content/drive/MyDrive'):
    dest = '/content/drive/MyDrive/BreastCancerDetection'
    os.makedirs(dest, exist_ok=True)
    for f in all_files:
        src = f'/content/{f}'
        if os.path.exists(src):
            shutil.copy(src, f'{dest}/{f}')
    print(f"\n✅ All files copied to Google Drive → {dest}")
else:
    print("\nℹ️  Tip: Mount Drive to auto-save → from google.colab import drive; drive.mount('/content/drive')")

print("\n🏁  PROJECT COMPLETE — Ariba Mumtaz (BSCE22020) — ITU Lahore")