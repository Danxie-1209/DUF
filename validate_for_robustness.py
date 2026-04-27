# -*- coding: utf-8 -*-
"""
统一鲁棒性评测脚本（修复版）
- 取“假类”(class=1)概率：二分类 logits -> softmax[:,1]；单 logit -> sigmoid
- 评测期强制关闭 DFM / 其它随机性；可选固定 ICDCA 门控（默认关为 0.0，最“干净”）
- 预处理默认：Resize(256)+CenterCrop(224)（与常见训练 pipeline 更贴近）
"""

import os, sys, argparse, random
os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import numpy as np
import torch
import torch.utils.data
import torchvision.transforms as T
from PIL import Image
from io import BytesIO
from copy import deepcopy
from sklearn.metrics import average_precision_score, accuracy_score
from tqdm import tqdm
import pandas as pd

# 项目内依赖
from options.train_options import TrainOptions
from models import get_model
from calculate_global_ap import cal_global_ap

# ===================== 配置区 ===================== #
MEAN = {
    "imagenet":[0.485,0.456,0.406],
    "clip":[0.48145466,0.4578275,0.40821073]
}
STD  = {
    "imagenet":[0.229,0.224,0.225],
    "clip":[0.26862954,0.26130258,0.27577711]
}

USE_CENTER_CROP = True      # True: Resize(256)+CenterCrop(224)；False: 直接 Resize((224,224))
FIX_ICDCA_GATE  = True      # 评测是否固定 ICDCA 门控
ICDCA_GATE_VAL  = 0.0       # 固定门控值（0.0 最“干净”）
FORCE_DFM_OFF   = True      # 评测是否强制关闭 DFM

# ===================== 基本工具 ===================== #
def set_seed(s=418):
    torch.manual_seed(s); torch.cuda.manual_seed(s)
    np.random.seed(s); random.seed(s)

def png2jpg(img, quality):
    out = BytesIO(); img.save(out, format='jpeg', quality=quality)
    img = Image.open(out); arr = np.array(img); out.close()
    return Image.fromarray(arr)

def gaussian_blur(img, sigma):
    from scipy.ndimage.filters import gaussian_filter
    arr = np.array(img)
    gaussian_filter(arr[:,:,0], output=arr[:,:,0], sigma=sigma)
    gaussian_filter(arr[:,:,1], output=arr[:,:,1], sigma=sigma)
    gaussian_filter(arr[:,:,2], output=arr[:,:,2], sigma=sigma)
    return Image.fromarray(arr)

def find_best_threshold(y_true, y_pred):
    N = y_true.shape[0]
    if y_pred[:N//2].max() <= y_pred[N//2:].min():
        return (y_pred[:N//2].max() + y_pred[N//2:].min()) / 2
    best_acc, best_th = 0.0, 0.0
    for th in y_pred:
        temp = (y_pred >= th).astype(np.float32)
        acc = (temp == y_true).sum() / N
        if acc >= best_acc:
            best_acc, best_th = acc, th
    return best_th

def calculate_acc(y_true, y_pred, thres):
    r_acc = accuracy_score(y_true[y_true==0], y_pred[y_true==0] > thres)
    f_acc = accuracy_score(y_true[y_true==1], y_pred[y_true==1] > thres)
    acc   = accuracy_score(y_true, y_pred > thres)
    return r_acc, f_acc, acc

def recursively_read(rootdir, must_contain, exts=("png","jpg","JPEG","jpeg","bmp","PNG")):
    out=[]
    for r,_,files in os.walk(rootdir):
        for fn in files:
            if '.' in fn and fn.split('.')[-1] in exts and (must_contain in os.path.join(r,fn)):
                out.append(os.path.join(r,fn))
    return out

def get_list(path, must_contain=''):
    import pickle
    if path.endswith(".pickle"):
        with open(path,'rb') as f:
            image_list = pickle.load(f)
        image_list = [p for p in image_list if must_contain in p]
    else:
        image_list = recursively_read(path, must_contain)
    return image_list

# ===================== 数据集 ===================== #
class RealFakeDataset(torch.utils.data.Dataset):
    def __init__(self, real_path, fake_path, max_sample, arch,
                 jpeg_quality=None, gaussian_sigma=None, is_norm=True):
        self.jpeg_quality = jpeg_quality
        self.gaussian_sigma = gaussian_sigma

        if isinstance(real_path,str) and isinstance(fake_path,str):
            real_list, fake_list = self._read_pair(real_path,fake_path,max_sample)
        else:
            real_list, fake_list = [], []
            for rp, fp in zip(real_path, fake_path):
                r,f = self._read_pair(rp, fp, max_sample)
                real_list += r; fake_list += f

        self.total_list = real_list + fake_list
        self.labels = {p:0 for p in real_list}
        self.labels.update({p:1 for p in fake_list})

        stat_from = "imagenet" if str(arch).lower().startswith("imagenet") else "clip"
        if is_norm:
            if USE_CENTER_CROP:
                self.transform = T.Compose([
                    T.Resize(256),
                    T.CenterCrop(224),
                    T.ToTensor(),
                    T.Normalize(mean=MEAN[stat_from], std=STD[stat_from]),
                ])
            else:
                self.transform = T.Compose([
                    T.Resize((224,224)),
                    T.ToTensor(),
                    T.Normalize(mean=MEAN[stat_from], std=STD[stat_from]),
                ])
        else:
            if USE_CENTER_CROP:
                self.transform = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor()])
            else:
                self.transform = T.Compose([T.Resize((224,224)), T.ToTensor()])

    def _read_pair(self, real_path, fake_path, max_sample):
        real_list = get_list(real_path); fake_list = get_list(fake_path)
        if max_sample is not None:
            if max_sample > len(real_list) or max_sample > len(fake_list):
                print("not enough images, max_sample falling to 100"); max_sample = 100
            random.shuffle(real_list); random.shuffle(fake_list)
            real_list = real_list[:max_sample]; fake_list = fake_list[:max_sample]
        else:
            m = min(len(real_list), len(fake_list))
            random.shuffle(real_list); random.shuffle(fake_list)
            real_list = real_list[:m]; fake_list = fake_list[:m]
        assert len(real_list) == len(fake_list)
        return real_list, fake_list

    def __len__(self): return len(self.total_list)

    def __getitem__(self, idx):
        p = self.total_list[idx]
        y = self.labels[p]
        img = Image.open(p).convert("RGB")
        if self.gaussian_sigma is not None: img = gaussian_blur(img, self.gaussian_sigma)
        if self.jpeg_quality   is not None: img = png2jpg(img, self.jpeg_quality)
        x = self.transform(img)
        return x, y

# ===================== 评测函数（修复版） ===================== #
@torch.no_grad()
def validate(model, loader, find_thres=False, data_augment=None, threshold=0.5):
    # --- 关掉模型里可能残留的随机性 ---
    drop_out_rate = getattr(model, 'drop_out_rate', 0.0)
    shuffle_rate  = getattr(model, 'shuffle_rate', 0.0)
    if hasattr(model,'drop_out_rate'): model.drop_out_rate = 0.0
    if hasattr(model,'shuffle_rate'):  model.shuffle_rate  = 0.0

    # --- 评测强制关闭 DFM（若存在） ---
    dfm_backup = None
    if FORCE_DFM_OFF and hasattr(model, 'attention_head') and hasattr(model.attention_head, 'dfm'):
        dfm = model.attention_head.dfm
        dfm_backup = {
            "on_prob":    getattr(dfm, "on_prob", None),
            "mask_ratio": getattr(dfm, "mask_ratio", None),
            "soft":       getattr(dfm, "soft", None),
            "soft_scale": getattr(dfm, "soft_scale", None),
        }
        dfm.on_prob = 0.0
        dfm.mask_ratio = 0.0
        # print("[DFM] eval OFF")

    # --- （可选）评测固定 ICDCA 门控 ---
    gate_backup = []
    vis = None
    try:
        vis = model.model.visual
    except Exception:
        pass
    if FIX_ICDCA_GATE and vis is not None and hasattr(vis, "transformer"):
        for blk in vis.transformer.resblocks:
            g = float(getattr(blk, 'gate_scale', torch.tensor(0.0)).item())
            gate_backup.append(g)
            if hasattr(blk, 'gate_scale'):
                blk.gate_scale.fill_(float(ICDCA_GATE_VAL))

    # --- 前向评测 ---
    y_true, y_pred = [], []
    print("Length of dataset:", len(loader))
    for img, label in loader:
        x = img.cuda(non_blocking=True)
        if data_augment is not None and callable(data_augment):
            x = data_augment(x)
        logits = model(x)  # [B,2] 或 [B]

        # 统一“假类”概率
        if logits.dim() == 2 and logits.size(1) == 2:
            prob_fake = logits.softmax(dim=-1)[:, 1]
        else:
            prob_fake = logits.sigmoid().flatten()

        y_pred += prob_fake.tolist()
        y_true += torch.as_tensor(label).flatten().tolist()

    # --- 恢复状态 ---
    if hasattr(model,'drop_out_rate'): model.drop_out_rate = drop_out_rate
    if hasattr(model,'shuffle_rate'):  model.shuffle_rate  = shuffle_rate
    if dfm_backup is not None:
        dfm.on_prob    = dfm_backup["on_prob"]
        dfm.mask_ratio = dfm_backup["mask_ratio"]
        if dfm_backup["soft"] is not None:       dfm.soft       = dfm_backup["soft"]
        if dfm_backup["soft_scale"] is not None: dfm.soft_scale = dfm_backup["soft_scale"]
    if gate_backup:
        try:
            for blk, g in zip(model.model.visual.transformer.resblocks, gate_backup):
                if hasattr(blk, 'gate_scale'):
                    blk.gate_scale.fill_(float(g))
        except Exception:
            pass

    # --- 统计 ---
    y_true = np.array(y_true); y_pred = np.array(y_pred)
    ap = average_precision_score(y_true, y_pred)
    r0,f0,a0 = calculate_acc(y_true, y_pred, threshold)
    if not find_thres:
        return ap, r0, f0, a0
    th  = find_best_threshold(y_true, y_pred)
    r1,f1,a1 = calculate_acc(y_true, y_pred, th)
    return ap, r0, f0, a0, r1, f1, a1, th, y_pred, y_true

# ===================== 主流程 ===================== #
def main():
    set_seed(418)

    # -------- 解析测试参数 --------
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', type=str, required=False,
                   default="/home/tylg-jsjxy-lx/codes/D3_ckpts/train_lc-dfm/model_epoch_0.pth")
    p.add_argument('--result_folder', type=str, default="/home/tylg-jsjxy-lx/codes/D3_results/train_lc-dfm_test")
    p.add_argument('--test_folders', type=str, nargs='+',
                   default=["/home/tylg-jsjxy-lx/codes/datasets/test/in",
                            "/home/tylg-jsjxy-lx/codes/datasets/test/out"])
    p.add_argument('--batch_size', type=int, default=128)
    p.add_argument('--jpeg_quality', type=lambda s: None if s.lower()=="none" else int(s), default=None)
    p.add_argument('--gaussian_sigma', type=lambda s: None if s.lower()=="none" else float(s), default=None)
    p.add_argument('--max_sample', type=lambda s: None if s.lower()=="none" else int(s), default=None)
    p.add_argument('--arch', type=str, default='clip', help='决定归一化统计: clip/imagenet')
    p.add_argument('--threshold', type=float, default=0.5)
    args = p.parse_args()

    os.makedirs(args.result_folder, exist_ok=True)

    # -------- 用 TrainOptions 构建“与训练一致”的模型 --------
    opt = TrainOptions().parse(print_options=False)
    # >>> 覆盖成与你训练时一致的配置（关键！） <<<
    opt.arch = "CLIP:ViT-L/14"
    opt.head_type = "attention"
    opt.use_dct_branch = True
    opt.fix_backbone = True
    opt.patch_size = [14]
    opt.dct_patch_size = 14
    # 如训练时还有其它显式改动，这里也要同步

    model = get_model(opt)
    model.eval().cuda()

    # -------- 可选：静默 ICDCA 的一次性打印 --------
    try:
        for blk in model.model.visual.transformer.resblocks:
            setattr(blk, "_printed_once", True)
    except Exception:
        pass

    # -------- 加载权重：整模优先 → 再降级到 head-only --------
    print(f"[LOAD] checkpoint: {args.checkpoint}")
    state = torch.load(args.checkpoint, map_location='cpu')
    loaded = False
    try:
        model.load_state_dict(state, strict=True)
        loaded = True
        print("[LOAD] as full model state_dict.")
    except Exception as e_full:
        try:
            if hasattr(model, 'attention_head'):
                model.attention_head.load_state_dict(state)
                loaded = True; print("[LOAD] into attention_head only.")
            elif hasattr(model, 'fc'):
                model.fc.load_state_dict(state)
                loaded = True; print("[LOAD] into fc head only.")
        except Exception as e_head:
            print("[LOAD][full]", repr(e_full))
            print("[LOAD][head]", repr(e_head))
            raise
    assert loaded, "Checkpoint load failed."

    # -------- 构建各验证集 DataLoader 并评测 --------
    is_norm = True
    acc_list, ap_list, bacc_list, thr_list = [], [], [], []
    y_pred_list, y_true_list = [], []

    for root in args.test_folders:
        ds = RealFakeDataset(os.path.join(root, "real"),
                             os.path.join(root, "fake"),
                             args.max_sample, args.arch,
                             jpeg_quality=args.jpeg_quality,
                             gaussian_sigma=args.gaussian_sigma,
                             is_norm=is_norm)
        loader = torch.utils.data.DataLoader(ds, batch_size=args.batch_size,
                                             shuffle=False, num_workers=4, pin_memory=True)

        (ap, r0, f0, a0, r1, f1, a1, th, y_pred, y_true) = validate(
            model, loader, find_thres=True, threshold=args.threshold
        )
        print(f"[{root}] acc@{args.threshold}: {a0:.4f}; ap: {ap:.4f}; "
              f"r0:{r0:.4f} f0:{f0:.4f} | r1:{r1:.4f} f1:{f1:.4f} acc1:{a1:.4f} th@best:{th:.4f}")

        acc_list.append(a0); ap_list.append(ap); bacc_list.append(a1); thr_list.append(th)
        y_pred_list.append(y_pred); y_true_list.append(y_true)

    # -------- 汇总与落盘 --------
    acc_list.append(sum(acc_list)/len(acc_list))
    ap_list.append(sum(ap_list)/len(ap_list))
    bacc_list.append(sum(bacc_list)/len(bacc_list))
    thr_list.append(sum(thr_list)/len(thr_list))

    tag = f'{args.gaussian_sigma}_{args.jpeg_quality}'
    results = {
        f'{tag}_ap': ap_list,
        f'{tag}_acc': acc_list,
        f'{tag}_b_acc': bacc_list,
        f'{tag}_b_threshold': thr_list
    }
    df = pd.DataFrame(results)
    df.to_excel(os.path.join(args.result_folder, 'validation.xlsx'),
                sheet_name='sheet1', index=False)

    np.savez(os.path.join(args.result_folder, f'{tag}_ypred.npz'), *y_pred_list)
    np.savez(os.path.join(args.result_folder, f'{tag}_ytrue.npz'), *y_true_list)

    # 计算 global AP（沿用你原来的接口）
    combined = [[yp, yt] for yp, yt in zip(y_pred_list, y_true_list)]
    cal_global_ap(combined)

if __name__ == '__main__':
    main()
