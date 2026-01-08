import argparse
import numpy as np
import torch
import os
from data_loader import load_data
from train import train, load_model

np.random.seed(2020)


# 使用PyTorch检测GPU
def get_available_gpus():
    return [f'cuda:{i}' for i in range(torch.cuda.device_count())]
gpus = get_available_gpus()
np.random.seed(2020)


parser = argparse.ArgumentParser()
parser.add_argument('--dataset', type=str, default='book', help='which dataset to use')
parser.add_argument('--dim', type=int, default=64, help='dimension of entity and relation embeddings')
parser.add_argument('--n_hop', type=int, default=2, help='maximum hops')
parser.add_argument('--n_relations', type=int, default=25, help='numbers of relations')
parser.add_argument('--kge_weight', type=float, default=0.005, help='weight of the KGE term')
parser.add_argument('--l1_weight', type=float, default=0, help='weight of the l1 regularization term')
parser.add_argument('--l2_weight', type=float, default=5e-6, help='weight of the l2 regularization term')
parser.add_argument('--knowledge_weight', type=float, default=0.001, help='weight of the knowledge consistency constraint')
parser.add_argument('--lr', type=float, default=3e-4, help='learning rate')
parser.add_argument('--batch_size', type=int, default=256, help='batch size')
parser.add_argument('--n_epoch', type=int, default=100, help='the number of epochs')
parser.add_argument('--n_memory', type=int, default=32, help='size of aggregate set for each hop')
parser.add_argument('--using_all_hops', type=bool, default=True,
                    help='whether using outputs of all hops or just the last hop when making prediction')
parser.add_argument('--show_topk', type=bool, default=False, help='top_k')
parser.add_argument('--show_loss', type=bool, default=True, help='loss')
parser.add_argument('--load_model', type=str, default=None, help='path to the model file to load')
# 早停机制参数
parser.add_argument('--early_stopping', type=bool, default=True, help='whether to use early stopping')
parser.add_argument('--patience', type=int, default=10, help='number of epochs with no improvement after which training will be stopped')
parser.add_argument('--min_delta', type=float, default=1e-4, help='minimum change in the monitored quantity to qualify as an improvement')
# 负采样参数
parser.add_argument('--negative_ratio', type=int, default=4, help='negative sampling ratio (positive:negative)')
parser.add_argument('--hard_negative', type=bool, default=False, help='whether to use hard negative sampling')
parser.add_argument('--dynamic_negative', type=bool, default=False, help='whether to use dynamic negative sampling')
parser.add_argument('--negative_pool_size', type=int, default=10000, help='size of dynamic negative pool')

print("1##################")
args = parser.parse_args()
print("2##################")

print("3##################")
data_info = load_data(args)
print("4##################")



# 初始化模型、优化器和调度器为None
model = None
optimizer = None
scheduler = None

# 检查是否指定了要加载的模型
if args.load_model is not None:
     try:
         if os.path.exists(args.load_model):
             print(f"正在加载模型: {args.load_model}")
             model, optimizer, scheduler = load_model(args.load_model, data_info)
         else:
             print(f"错误: 指定的模型文件不存在: {args.load_model}")
     except Exception as e:
         print(f"加载模型时出错: {e}")

# 一次性执行命令行参数指定的epoch数量
print(f"\n开始训练{args.n_epoch}个epoch...")
    
# 调用train()函数进行训练，传递现有的模型、优化器和调度器
results, model, optimizer, scheduler = train(args, data_info, existing_model=model, existing_optimizer=optimizer, existing_scheduler=scheduler)#
    
# 显示结果摘要
print("\n=== Training Results Summary ===")
if 'best_epoch' in results:
     print(f"Best Epoch: {results['best_epoch']['epoch']}")
     print(f"Best Test AUC: {results['best_epoch']['test_auc']:.4f}")
     print(f"Best Test ACC: {results['best_epoch']['test_acc']:.4f}")
     print(f"Best Train AUC: {results['best_epoch']['train_auc']:.4f}")
     print(f"Best Train ACC: {results['best_epoch']['train_acc']:.4f}")
    
if 'final_epoch' in results:
     print(f"\nFinal Epoch:")
     print(f"Test AUC: {results['final_epoch']['test_auc']:.4f}")
     print(f"Test ACC: {results['final_epoch']['test_acc']:.4f}")
     print(f"Train AUC: {results['final_epoch']['train_auc']:.4f}")
     print(f"Train ACC: {results['final_epoch']['train_acc']:.4f}")

print(f"\n本次训练epoch数: {args.n_epoch}")
print(f"Dataset: {args.dataset}")
print(f"Embedding Dimension: {args.dim}")
print(f"Number of Hops: {args.n_hop}")

print("程序已退出。")