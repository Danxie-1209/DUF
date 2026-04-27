# -*- coding: utf-8 -*-
# 运行示例：
# CUDA_VISIBLE_DEVICES=0 python -u train.py --name rgb_dct_lsda_full --arch "CLIP:ViT-L/14" \
# --checkpoints_dir "/home/tylg-jsjxy-lx/codes/D3_ckpts" --fix_backbone --head_type attention \
# --batch_size 128 --shuffle --patch_size 14 --niter 5 --gpu_ids 0 \
# --use_dct_branch --dct_block_size 8 --dct_patch_size 14 --dct_heads 8 \
# --shuffle_times 1 --original_times 1 --lr 1e-4 --weight_decay 1e-4 \
# --latent_aug --lsda_alpha 1.0 --lsda_weight 0.05 --lsda_buffer_size 2048 --lsda_same_ratio 0.1

import os, time, numpy as np, pandas as pd, torch
from tensorboardX import SummaryWriter
from tqdm import tqdm
from validate import validate
from data import create_dataloader
from earlystop import EarlyStopping
from networks.trainer import Trainer
from options.train_options import TrainOptions
from models.icdca_inject import (
    set_icdca_gate_scale_last_k, freeze_icdca_except_last_k
)

# ---------------- 基础设置 ----------------
os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
# 若你通过命令行设置 CUDA_VISIBLE_DEVICES，则可把下一行注释掉
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

def get_val_opt():
    val_opt = TrainOptions().parse(print_options=False)
    val_opt.isTrain = False
    val_opt.no_resize = False
    val_opt.no_crop = False
    val_opt.serial_batches = True
    val_opt.data_label = 'val'
    val_opt.jpg_method = ['pil']
    # 取 blur/jpg 的中值，减少验证随机性
    if len(val_opt.blur_sig) == 2:
        b0, b1 = val_opt.blur_sig; val_opt.blur_sig = [(b0 + b1) / 2]
    if len(val_opt.jpg_qual) != 1:
        j = val_opt.jpg_qual; val_opt.jpg_qual = [int((j[0] + j[-1]) / 2)]
    return val_opt

def main():
    # --------------- 随机种子 ---------------
    seed = 418
    torch.manual_seed(seed); torch.cuda.manual_seed(seed)

    # --------------- 训练/验证配置 ---------------
    opt = TrainOptions().parse()
    val_opt = get_val_opt()

    # --------------- 数据加载 ---------------
    # 训练集根目录（按你的实际数据路径）
    real_folders = ["/home/tylg-jsjxy-lx/codes/datasets/train/real"]
    fake_folders = ["/home/tylg-jsjxy-lx/codes/datasets/train/fake"]
    data_loader = create_dataloader(opt, real_folders, fake_folders)

    # 验证集可包含多个根目录
    val_data_root = [
        "/home/tylg-jsjxy-lx/codes/datasets/val/In",
        "/home/tylg-jsjxy-lx/codes/datasets/val/Out"
    ]
    val_loader_list = []
    for root in val_data_root:
        vr = [os.path.join(root, "real")]
        vf = [os.path.join(root, "fake")]
        val_loader_list.append(create_dataloader(val_opt, vr, vf))

    # --------------- 模型/记录器/早停 ---------------
    model = Trainer(opt)
    train_writer = SummaryWriter(os.path.join(opt.checkpoints_dir, opt.name, "train"))
    val_writer = SummaryWriter(os.path.join(opt.checkpoints_dir, opt.name, "val"))
    early_stopping = EarlyStopping(patience=opt.earlystop_epoch, delta=-0.001, verbose=True)

    # --------------- 结构检查（只训练 ICDCA/alpha） ---------------
    try:
        inner = model.model               # nn.Module（Trainer 包裹的内部）
        visual = inner.model.visual       # CLIP 视觉塔
        tot = sum(p.numel() for _, p in visual.named_parameters())
        trainable = sum(p.numel() for n, p in visual.named_parameters() if p.requires_grad)
        icdca_trainable = sum(p.numel() for n, p in visual.named_parameters()
                              if (("icdca" in n) or n.endswith("alpha1") or n.endswith("alpha2")) and p.requires_grad)
        print(f"[CHK] visual: trainable={trainable}/{tot} | icdca(+alpha)={icdca_trainable}")
    except Exception as e:
        print(f"[CHK] post-build check skipped: {e}")

    # --------------- 固定小强度配置（不再热身上坡） ---------------
    # ★ 这些值是稳健起点，你可以微调：
    LAST_K        = 6        # 只开最后 K 个块的 ICDCA 参与训练（通常 4 or 6）
    FIX_GATE      = 0.16     # ICDCA 残差门控强度（0~1），小幅参与
    FIX_DFM_RATIO = 0.00     # DFM 掩蔽比例（0~1），小比例
    FIX_DFM_PROB  = 0.00     # DFM 启用概率（每个 batch 是否应用）
    DFM_TYPE      = "low"    # "low"/"high"：先用 "low" 更利于 OOD

    try:
        # 只让最后 K 层 ICDCA 参与训练，并把 gate 固定为小强度
        freeze_icdca_except_last_k(visual, k=LAST_K)
        set_icdca_gate_scale_last_k(visual, k=LAST_K, t=FIX_GATE)

        # DFM 固定配置
        inner.attention_head.dfm.mask_type  = DFM_TYPE
        inner.attention_head.dfm.mask_ratio = FIX_DFM_RATIO
        inner.attention_head.dfm.on_prob    = FIX_DFM_PROB
        inner.attention_head.dfm.soft       = True
        inner.attention_head.dfm.soft_scale = 0.5

        print(f"[CONST] lastK={LAST_K}, gate={FIX_GATE}, "
              f"dfm_ratio={FIX_DFM_RATIO}, dfm_prob={FIX_DFM_PROB}, dfm_type={DFM_TYPE}")
    except Exception as e:
        print(f"[CONST] setup skipped: {e}")

    # --------------- 训练循环（无热身调度） ---------------
    start_time = time.time()
    print("Length of data loader:", len(data_loader))
    results_dict = {}

    for epoch in range(opt.niter):

        for _, batch in enumerate(tqdm(data_loader)):
            model.total_steps += 1
            model.set_input(batch)
            model.optimize_parameters()

            if model.total_steps % opt.loss_freq == 0:
                print(f"Train loss: {model.loss:.6f} @ step {model.total_steps}")
                train_writer.add_scalar('loss', model.loss, model.total_steps)
                print("Iter time:", (time.time() - start_time) / model.total_steps)

        # 保存
        if epoch % opt.save_epoch_freq == 0:
            print(f'saving the model at the end of epoch {epoch}')
            model.save_networks('model_epoch_best.pth')
            model.save_networks(f'model_epoch_{epoch}.pth')

        # ---------------- 验证：强制关闭 DFM ----------------
        model.eval()
        try:
            _prob_bak = inner.attention_head.dfm.on_prob
            inner.attention_head.dfm.on_prob = 0.0     # ★ 关闭 DFM
            print("[DFM] eval OFF (prob=0.0)")
        except Exception as e:
            print(f"[DFM] eval-off skipped: {e}")
            _prob_bak = None

        # 逐验证集评估
        acc_list, ap_list, b_acc_list, threshold_list = [], [], [], []
        y_pred_list, y_true_list = [], []

        for i, vloader in enumerate(val_loader_list):
            # 你的 validate 签名：validate(model, loader, find_thres=True)
            ap, r0, f0, acc, r1, f1, acc1, th, y_pred, y_true = validate(model.model, vloader, find_thres=True)
            acc_list.append(acc); ap_list.append(ap); b_acc_list.append(acc1); threshold_list.append(th)
            val_writer.add_scalar('accuracy', acc, model.total_steps)
            val_writer.add_scalar('ap', ap, model.total_steps)
            print(f"(Val on {val_data_root[i]} @ epoch {epoch}) acc:{acc:.4f}, ap:{ap:.4f}, "
                  f"r_acc0:{r0:.4f}, f_acc0:{f0:.4f}, r_acc1:{r1:.4f}, f_acc1:{f1:.4f}, acc1:{acc1:.4f}, th:{th:.4f}")
            y_pred_list.append(y_pred); y_true_list.append(y_true)

        # 恢复 DFM 开关
        if _prob_bak is not None:
            inner.attention_head.dfm.on_prob = _prob_bak
        model.train()

        # 记录平均
        ap_mean = sum(ap_list) / max(1, len(ap_list))
        acc_mean = sum(acc_list) / max(1, len(acc_list))
        bacc_mean = sum(b_acc_list) / max(1, len(b_acc_list))
        th_mean = sum(threshold_list) / max(1, len(threshold_list))

        ap_list.append(ap_mean); acc_list.append(acc_mean)
        b_acc_list.append(bacc_mean); threshold_list.append(th_mean)

        results_dict[f'epoch_{epoch}_ap'] = ap_list
        results_dict[f'epoch_{epoch}_acc'] = acc_list
        results_dict[f'epoch_{epoch}_b_acc'] = b_acc_list
        results_dict[f'epoch_{epoch}_b_threshold'] = threshold_list

        # 保存验证曲线
        df = pd.DataFrame(results_dict)
        os.makedirs(os.path.join(opt.checkpoints_dir, opt.name), exist_ok=True)
        df.to_excel(os.path.join(opt.checkpoints_dir, opt.name, 'results.xlsx'),
                    sheet_name='sheet1', index=False)
        print(f"(average Val @ epoch {epoch}) acc: {acc_mean:.4f}; ap: {ap_mean:.4f}")
        np.savez(os.path.join(opt.checkpoints_dir, opt.name, f'y_pred_eval_{epoch}.npz'), *y_pred_list)
        np.savez(os.path.join(opt.checkpoints_dir, opt.name, f'y_true_eval_{epoch}.npz'), *y_true_list)

        # 早停：用 avg acc
        early_stopping(acc_mean, model)
        if early_stopping.early_stop:
            if model.adjust_learning_rate():
                print("Learning rate /10, continue training...")
                early_stopping = EarlyStopping(patience=opt.earlystop_epoch, delta=-0.002, verbose=True)
            else:
                print("Early stopping."); break

if __name__ == '__main__':
    main()
