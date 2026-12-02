# README.md
# Denoising Implicit Feedback based on ReChorus
本项目基于 **ReChorus 推荐系统框架**，复现《Denoising Implicit Feedback for Recommendation》中的去噪训练思想，将原论文 Pointwise 的 T-CE / R-CE 迁移为 Pairwise 的 TBPR、RBPR 损失；并进一步提出**MARBPR（Meta-Reweighted BPR）类别感知自适应加权排序损失**，用于缓解隐式反馈中的假阳性噪声问题。
> 支持模型：BPRMF、NeuMF、SASRec
> 支持数据集：`Grocery_and_Gourmet_Food`、`ML_1MTOPK`
> 损失类型：`bpr`(原生基线) / `tbpr`(截断BPR) / `rbpr`(固定权重BPR) / `arbpr`(自适应A-BPR) / `marbpr`(本文提出MARBPR，仅SASRec可用)

## 环境依赖配置
> 推荐使用conda管理环境，Python版本固定为3.10，适配本项目全部依赖
```bash
# 1. 创建虚拟环境（python=3.10.4，conda会自动小幅升级至3.10.22，不影响运行）
conda create -n mlproject python=3.10.4

# 激活环境
conda activate mlproject
```

```bash
# 2. 安装GPU版本PyTorch（CUDA 10.2）
conda install pytorch==1.12.1 torchvision==0.13.1 torchaudio==0.12.1 cudatoolkit=10.2.89 --override-channels -c https://conda.anaconda.org/pytorch
```

```bash
# ✅ 验证PyTorch与CUDA是否正常
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
# 期望输出：版本1.12.1，且输出True（True代表GPU可用；False代表仅CPU版本）
```

```bash
# 3. 安装其余Python依赖包
pip install numpy==1.22.3 ipython==8.10.0 jupyter==1.0.0 tqdm==4.66.1 pandas==1.4.4 scikit-learn==1.1.3 scipy==1.7.3 pyyaml
# 备注：pickle为Python标准库，无需额外pip安装；yaml功能对应包名pyyaml
```

## 实验运行命令
> 参数说明：
> --loss_type：损失函数选择
> --drop_rate：TBPR损失的截断丢弃比例
> --alpha：RBPR固定降权系数
> --alpha_base：A-BPR / MARBPR自适应基础系数
> --history_max：MARBPR类别窗口大小K（仅marbpr生效）
> --max_seq_len / --num_layers / --num_heads：SASRec序列模型专属超参

```bash
# ===================== Grocery_and_Gourmet_Food 数据集 =====================
# -------- BPRMF --------
# 原生BPR基线
python src/main.py --model_name BPRMF --dataset Grocery_and_Gourmet_Food --gpu 0 --lr 1e-3 --l2 1e-6 --emb_size 64 --num_neg 1 --epoch 100 --batch_size 256 --topk 10,20 --loss_type bpr
# TBPR 截断BPR损失
python src/main.py --model_name BPRMF --dataset Grocery_and_Gourmet_Food --gpu 0 --lr 1e-3 --l2 1e-6 --emb_size 64 --num_neg 1 --epoch 100 --batch_size 256 --topk 10,20 --loss_type tbpr --drop_rate 0.2
# RBPR 固定权重重加权BPR损失
python src/main.py --model_name BPRMF --dataset Grocery_and_Gourmet_Food --gpu 0 --lr 1e-3 --l2 1e-6 --emb_size 64 --num_neg 1 --epoch 100 --batch_size 256 --topk 10,20 --loss_type rbpr --alpha 0.2
# A-BPR 用户自适应加权BPR损失
python src/main.py --model_name BPRMF --dataset Grocery_and_Gourmet_Food --gpu 0 --lr 1e-3 --l2 1e-6 --emb_size 64 --num_neg 1 --epoch 100 --batch_size 256 --topk 10,20 --loss_type arbpr --alpha_base 0.08

# -------- NeuMF --------
# 原生BPR基线
python src/main.py --model_name NeuMF --dataset Grocery_and_Gourmet_Food --gpu 0 --lr 1e-3 --l2 1e-6 --emb_size 64 --num_neg 1 --epoch 100 --batch_size 256 --topk 10,20 --loss_type bpr
# TBPR 截断BPR损失
python src/main.py --model_name NeuMF --dataset Grocery_and_Gourmet_Food --gpu 0 --lr 1e-3 --l2 1e-6 --emb_size 64 --num_neg 1 --epoch 100 --batch_size 256 --topk 10,20 --loss_type tbpr --drop_rate 0.2
# RBPR 固定权重重加权BPR损失
python src/main.py --model_name NeuMF --dataset Grocery_and_Gourmet_Food --gpu 0 --lr 1e-3 --l2 1e-6 --emb_size 64 --num_neg 1 --epoch 100 --batch_size 256 --topk 10,20 --loss_type rbpr --alpha 0.2
# A-BPR 用户自适应加权BPR损失
python src/main.py --model_name NeuMF --dataset Grocery_and_Gourmet_Food --gpu 0 --lr 1e-3 --l2 1e-6 --emb_size 64 --num_neg 1 --epoch 100 --batch_size 256 --topk 10,20 --loss_type arbpr --alpha_base 0.08

# -------- SASRec（序列模型，MARBPR仅在此模型生效） --------
# 原生BPR基线
python src/main.py --model_name SASRec --dataset Grocery_and_Gourmet_Food --gpu 0 --lr 1e-3 --l2 1e-6 --emb_size 64 --num_neg 1 --epoch 100 --batch_size 256 --max_seq_len 20 --topk 10,20 --loss_type bpr --num_layers 1 --num_heads 4
# TBPR 截断BPR损失
python src/main.py --model_name SASRec --dataset Grocery_and_Gourmet_Food --gpu 0 --lr 1e-3 --l2 1e-6 --emb_size 64 --num_neg 1 --epoch 100 --batch_size 256 --max_seq_len 20 --topk 10,20 --loss_type tbpr --drop_rate 0.2 --num_layers 1 --num_heads 4
# RBPR 固定权重重加权BPR损失
python src/main.py --model_name SASRec --dataset Grocery_and_Gourmet_Food --gpu 0 --lr 1e-3 --l2 1e-6 --emb_size 64 --num_neg 1 --epoch 100 --batch_size 256 --max_seq_len 20 --topk 10,20 --loss_type rbpr --alpha 0.2 --num_layers 1 --num_heads 4
# A-BPR 用户自适应加权BPR损失
python src/main.py --model_name SASRec --dataset Grocery_and_Gourmet_Food --gpu 0 --lr 1e-3 --l2 1e-6 --emb_size 64 --num_neg 1 --epoch 100 --batch_size 256 --max_seq_len 20 --topk 10,20 --loss_type arbpr --alpha_base 0.08 --num_layers 1 --num_heads 4
# MARBPR 本文提出类别感知自适应去噪损失（仅SASRec）
python src/main.py --model_name SASRec --dataset Grocery_and_Gourmet_Food --gpu 0 --lr 1e-3 --l2 1e-6 --emb_size 64 --num_neg 1 --epoch 100 --batch_size 256 --max_seq_len 20 --topk 10,20 --loss_type marbpr --alpha_base 0.08 --history_max 20 --num_layers 1 --num_heads 4
```

```bash
# ===================== ML_1MTOPK 数据集 =====================
# -------- BPRMF --------
# 原生BPR基线
python src/main.py --model_name BPRMF --dataset ML_1MTOPK --gpu 0 --lr 1e-3 --l2 1e-6 --emb_size 64 --num_neg 1 --epoch 100 --batch_size 256 --topk 10,20 --loss_type bpr
# TBPR 截断BPR损失
python src/main.py --model_name BPRMF --dataset ML_1MTOPK --gpu 0 --lr 1e-3 --l2 1e-6 --emb_size 64 --num_neg 1 --epoch 100 --batch_size 256 --topk 10,20 --loss_type tbpr --drop_rate 0.2
# RBPR 固定权重重加权BPR损失
python src/main.py --model_name BPRMF --dataset ML_1MTOPK --gpu 0 --lr 1e-3 --l2 1e-6 --emb_size 64 --num_neg 1 --epoch 100 --batch_size 256 --topk 10,20 --loss_type rbpr --alpha 0.2
# A-BPR 用户自适应加权BPR损失
python src/main.py --model_name BPRMF --dataset ML_1MTOPK --gpu 0 --lr 1e-3 --l2 1e-6 --emb_size 64 --num_neg 1 --epoch 100 --batch_size 256 --topk 10,20 --loss_type arbpr --alpha_base 0.08

# -------- NeuMF --------
# 原生BPR基线
python src/main.py --model_name NeuMF --dataset ML_1MTOPK --gpu 0 --lr 1e-3 --l2 1e-6 --emb_size 64 --num_neg 1 --epoch 100 --batch_size 256 --topk 10,20 --loss_type bpr
# TBPR 截断BPR损失
python src/main.py --model_name NeuMF --dataset ML_1MTOPK --gpu 0 --lr 1e-3 --l2 1e-6 --emb_size 64 --num_neg 1 --epoch 100 --batch_size 256 --topk 10,20 --loss_type tbpr --drop_rate 0.2
# RBPR 固定权重重加权BPR损失
python src/main.py --model_name NeuMF --dataset ML_1MTOPK --gpu 0 --lr 1e-3 --l2 1e-6 --emb_size 64 --num_neg 1 --epoch 100 --batch_size 256 --topk 10,20 --loss_type rbpr --alpha 0.2
# A-BPR 用户自适应加权BPR损失
python src/main.py --model_name NeuMF --dataset ML_1MTOPK --gpu 0 --lr 1e-3 --l2 1e-6 --emb_size 64 --num_neg 1 --epoch 100 --batch_size 256 --topk 10,20 --loss_type arbpr --alpha_base 0.08

# -------- SASRec（序列模型，MARBPR仅在此模型生效） --------
# 原生BPR基线
python src/main.py --model_name SASRec --dataset ML_1MTOPK --gpu 0 --lr 1e-3 --l2 1e-6 --emb_size 64 --num_neg 1 --epoch 100 --batch_size 256 --max_seq_len 20 --topk 10,20 --loss_type bpr --num_layers 1 --num_heads 4
# TBPR 截断BPR损失
python src/main.py --model_name SASRec --dataset ML_1MTOPK --gpu 0 --lr 1e-3 --l2 1e-6 --emb_size 64 --num_neg 1 --epoch 100 --batch_size 256 --max_seq_len 20 --topk 10,20 --loss_type tbpr --drop_rate 0.2 --num_layers 1 --num_heads 4
# RBPR 固定权重重加权BPR损失
python src/main.py --model_name SASRec --dataset ML_1MTOPK --gpu 0 --lr 1e-3 --l2 1e-6 --emb_size 64 --num_neg 1 --epoch 100 --batch_size 256 --max_seq_len 20 --topk 10,20 --loss_type rbpr --alpha 0.2 --num_layers 1 --num_heads 4
# A-BPR 用户自适应加权BPR损失
python src/main.py --model_name SASRec --dataset ML_1MTOPK --gpu 0 --lr 1e-3 --l2 1e-6 --emb_size 64 --num_neg 1 --epoch 100 --batch_size 256 --max_seq_len 20 --topk 10,20 --loss_type arbpr --alpha_base 0.08 --num_layers 1 --num_heads 4
# MARBPR 本文提出类别感知自适应去噪损失（仅SASRec）
python src/main.py --model_name SASRec --dataset ML_1MTOPK --gpu 0 --lr 1e-3 --l2 1e-6 --emb_size 64 --num_neg 1 --epoch 100 --batch_size 256 --max_seq_len 20 --topk 10,20 --loss_type marbpr --alpha_base 0.08 --history_max 20 --num_layers 1 --num_heads 4
```

## 项目改动说明
1. 遵循ReChorus原生模块化设计，**不修改Reader、Runner底层代码**，仅在各模型文件（BPRMF.py / NeuMF.py / SASRec.py）中新增损失函数、覆写`calc_loss`接口
2. 物品元数据、类别关系、用户交互统计量的加载逻辑封装在模型`__init__`内部
3. 新增命令行参数 `--loss_type`、`--alpha_base`、`--drop_rate`、`--history_max` 控制损失策略
4. 评估指标复用框架原生HR@10、NDCG@10、HR@20、NDCG@20
