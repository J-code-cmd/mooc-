import torch
import torch.optim.lr_scheduler as lr_scheduler
import numpy as np
from model import KGAN
import logging
import os
import pickle
import datetime
import matplotlib.pyplot as plt
from matplotlib import rcParams

rcParams['font.sans-serif'] = ['SimHei']
rcParams['axes.unicode_minus'] = False

def load_model(model_path, data_info):
    """
    Load a saved model, optimizer and scheduler from file.
    
    Args:
        model_path: Path to the saved model file
        data_info: Data information tuple containing (train_data, test_data, n_entity, n_relation, aggregate_set, relation_set)
        
    Returns:
        tuple: (model, optimizer, scheduler)
    """
    # Move model to device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load saved data
    checkpoint = torch.load(model_path, map_location=device)
    
    # Extract necessary information
    args = checkpoint['args']
    n_entity = checkpoint['n_entity']
    n_relation = checkpoint['n_relation']
    
    # Create model
    model = KGAN(args, n_entity, n_relation)
    model.to(device)
    
    # Load model state
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Create optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.l2_weight)
    
    # Load optimizer state
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    # Create scheduler
    scheduler = lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.8)
    
    # Load scheduler state if available
    if 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    
    print(f"Model loaded from {model_path}")
    return model, optimizer, scheduler


logging.basicConfig(format="[%(asctime)s] %(levelname)s: %(message)s", level=logging.INFO)


def visualize_results(results, save_dir, timestamp):
    """
    可视化训练结果，包括ACC和AUC的变化曲线
    
    Args:
        results: 训练结果字典
        save_dir: 保存目录
        timestamp: 时间戳
    """
    all_results = results['all_results']
    epochs = [r['epoch'] + 1 for r in all_results]
    
    train_acc = [r['train_acc'] * 100 for r in all_results]
    test_acc = [r['test_acc'] * 100 for r in all_results]
    train_auc = [r['train_auc'] for r in all_results]
    test_auc = [r['test_auc'] for r in all_results]
    train_loss = [r['train_loss'] for r in all_results]
    test_loss = [r['test_loss'] for r in all_results]
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('KGAN模型训练结果可视化', fontsize=16, fontweight='bold')
    
    axes[0, 0].plot(epochs, train_acc, 'b-', label='训练集准确率', linewidth=2, marker='o', markersize=4)
    axes[0, 0].plot(epochs, test_acc, 'r-', label='测试集准确率', linewidth=2, marker='s', markersize=4)
    axes[0, 0].set_xlabel('Epoch', fontsize=12)
    axes[0, 0].set_ylabel('准确率 (%)', fontsize=12)
    axes[0, 0].set_title('准确率变化曲线', fontsize=14, fontweight='bold')
    axes[0, 0].legend(fontsize=10)
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].set_ylim([min(min(train_acc), min(test_acc)) - 5, max(max(train_acc), max(test_acc)) + 5])
    
    axes[0, 1].plot(epochs, train_auc, 'b-', label='训练集AUC', linewidth=2, marker='o', markersize=4)
    axes[0, 1].plot(epochs, test_auc, 'r-', label='测试集AUC', linewidth=2, marker='s', markersize=4)
    axes[0, 1].set_xlabel('Epoch', fontsize=12)
    axes[0, 1].set_ylabel('AUC', fontsize=12)
    axes[0, 1].set_title('AUC变化曲线', fontsize=14, fontweight='bold')
    axes[0, 1].legend(fontsize=10)
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].set_ylim([min(min(train_auc), min(test_auc)) - 0.05, max(max(train_auc), max(test_auc)) + 0.05])
    
    axes[1, 0].plot(epochs, train_loss, 'b-', label='训练集损失', linewidth=2, marker='o', markersize=4)
    axes[1, 0].plot(epochs, test_loss, 'r-', label='测试集损失', linewidth=2, marker='s', markersize=4)
    axes[1, 0].set_xlabel('Epoch', fontsize=12)
    axes[1, 0].set_ylabel('损失值', fontsize=12)
    axes[1, 0].set_title('损失变化曲线', fontsize=14, fontweight='bold')
    axes[1, 0].legend(fontsize=10)
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].set_ylim([min(min(train_loss), min(test_loss)) - 0.1, max(max(train_loss), max(test_loss)) + 0.1])
    
    best_epoch = results['best_epoch']['epoch'] + 1
    best_test_acc = results['best_epoch']['test_acc'] * 100
    best_test_auc = results['best_epoch']['test_auc']
    
    summary_text = f"""
    训练总结:
    - 总训练轮数: {len(epochs)}
    - 最优Epoch: {best_epoch}
    - 最优测试集准确率: {best_test_acc:.2f}%
    - 最优测试集AUC: {best_test_auc:.4f}
    - 最终测试集准确率: {test_acc[-1]:.2f}%
    - 最终测试集AUC: {test_auc[-1]:.4f}
    """
    
    axes[1, 1].axis('off')
    axes[1, 1].text(0.1, 0.5, summary_text, fontsize=12, verticalalignment='center', 
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    axes[1, 1].set_title('训练统计信息', fontsize=14, fontweight='bold')
    
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    
    save_path = os.path.join(save_dir, f'training_results_{timestamp}.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\n📊 训练结果可视化图表已保存至: {save_path}")
    
    plt.show()


def train(args, data_info, existing_model=None, existing_optimizer=None, existing_scheduler=None):
    train_data = data_info[0]
    test_data = data_info[1]
    n_entity = data_info[2]
    n_relation = data_info[3]
    aggregate_set = data_info[4]
    relation_set = data_info[5]

    # 创建保存目录
    save_dir = f'../saved_models/{args.dataset}'
    os.makedirs(save_dir, exist_ok=True)
    
    # 移动模型到设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 检查是否有现有的模型和优化器
    if existing_model is not None and existing_optimizer is not None:
        print("Continuing training from existing model...")
        model = existing_model
        optimizer = existing_optimizer
        if existing_scheduler is not None:
            scheduler = existing_scheduler
            print(f"Using existing scheduler with current learning rate: {optimizer.param_groups[0]['lr']:.6f}")
        else:
            # 添加学习率调度器：每10轮衰减为原来的0.8倍
            scheduler = lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.8)
            print(f"Creating new scheduler with initial learning rate: {optimizer.param_groups[0]['lr']:.6f}")
    else:
        print("Starting new training session...")
        model = KGAN(args, n_entity, n_relation)
        model.to(device)
        # 使用AdamW优化器替代Adam，设置权重衰减参数
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.l2_weight)
        # 添加学习率调度器：每10轮衰减为原来的0.8倍
        scheduler = lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.8)
    
    # 为每次训练生成唯一的模型和结果文件名
    import time
    timestamp = int(time.time())
    model_path = os.path.join(save_dir, f'kgan_model_epoch{args.n_epoch}_{timestamp}.pt')
    results_path = os.path.join(save_dir, f'kgan_results_epoch{args.n_epoch}_{timestamp}.pkl')
    
    # 记录所有epoch的结果
    all_results = []
    
    # 记录损失值
    train_losses = []

    # 初始化最优指标
    best_val_acc = 0.0  # 最大验证准确率
    best_val_loss = float('inf')  # 最小验证损失
    
    # 初始化早停机制变量
    early_stop_counter = 0  # 早停计数器
    
    for step in range(args.n_epoch):
        # 打印epoch开始信息
        print(f"\n\n\n=== Epoch {step + 1}/{args.n_epoch} START ===")
        print(f"当前时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("===================================")
        # training
        np.random.shuffle(train_data)
        start = 0
        epoch_loss = 0
        n_batches = 0
        while start < train_data.shape[0]:
            batch_data = train_data[start:start + args.batch_size]
            items, labels, memories_h, memories_r, memories_t = get_batch_input(args, batch_data, aggregate_set, relation_set, device, model)
            
            loss = model.train_step(items, labels, memories_h, memories_r, memories_t, optimizer)
            epoch_loss += loss
            n_batches += 1
            start += args.batch_size
            if args.show_loss:
                print('%.1f%% %.4f' % (start / train_data.shape[0] * 100, loss))
        
        # 计算平均损失
        avg_loss = epoch_loss / n_batches
        train_losses.append(avg_loss)

        # evaluation
        train_auc, train_acc, _ = evaluation(args, model, train_data, aggregate_set, relation_set, args.batch_size, device)
        test_auc, test_acc, test_loss = evaluation(args, model, test_data, aggregate_set, relation_set, args.batch_size, device)

        epoch_result = {
            'epoch': step,
            'train_auc': train_auc,
            'train_acc': train_acc,
            'test_auc': test_auc,
            'test_acc': test_acc,
            'train_loss': avg_loss,
            'test_loss': test_loss
        }
        all_results.append(epoch_result)
        
        print('epoch: %2d, train_loss: %.5f, train_acc: %.1f%%, test_loss: %.5f, test_acc: %.1f%%' % 
              (step, avg_loss, train_acc*100, test_loss, test_acc*100))

        if args.show_topk:
            topk_eval(args, model, train_data, test_data, aggregate_set, relation_set, device)
    
        # 更新学习率
        scheduler.step()
        # 打印当前学习率
        print(f"Learning rate after epoch {step}: {optimizer.param_groups[0]['lr']:.6f}")

        # 比较当前验证指标与最优指标
        is_best = False
        if test_acc > best_val_acc:
            best_val_acc = test_acc
            is_best = True
            print(f"\n🎉 验证准确率提升至: {test_acc*100:.2f}% (最优)")
        else:
            print(f"\n📊 当前验证准确率: {test_acc*100:.2f}%, 最优: {best_val_acc*100:.2f}%")

        if test_loss < best_val_loss:
            best_val_loss = test_loss
            is_best = True
            print(f"🎉 验证损失降至: {test_loss:.5f} (最优)")
        else:
            print(f"📊 当前验证损失: {test_loss:.5f}, 最优: {best_val_loss:.5f}")

        # 当指标更优时保存模型
        if is_best:
            # 创建最优模型保存路径
            best_model_path = os.path.join(save_dir, f'kgan_model_best_{timestamp}.pt')
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'args': args,
                'n_entity': n_entity,
                'n_relation': n_relation,
                'best_val_acc': best_val_acc,
                'best_val_loss': best_val_loss,
                'best_epoch': step + 1
            }, best_model_path)
            print(f"\n💾 最优模型已保存至: {best_model_path}")
            
            # 如果模型有改进，重置早停计数器
            early_stop_counter = 0
        else:
            # 如果模型没有改进，早停计数器加1
            early_stop_counter += 1
            print(f"\n⏳ 早停计数器: {early_stop_counter}/{args.patience}")
        
        # 检查是否需要早停
        if args.early_stopping and early_stop_counter >= args.patience:
            print(f"\n🛑 早停机制触发！连续 {args.patience} 个epoch没有改进。")
            print(f"\n🔔 训练提前终止，最优模型已保存。")
            break

    # 保存最终模型权重
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'args': args,
        'n_entity': n_entity,
        'n_relation': n_relation
    }, model_path)
    
    # 保存训练结果
    results = {
        'args': args,
        'all_results': all_results,
        'best_epoch': max(all_results, key=lambda x: x['test_auc']),
        'final_epoch': all_results[-1],
        'train_losses': train_losses
    }
    
    with open(results_path, 'wb') as f:
        pickle.dump(results, f)
    

    
    print(f"Model saved to {model_path}")
    print(f"Results saved to {results_path}")
    
    visualize_results(results, save_dir, timestamp)
    
    return results, model, optimizer, scheduler





def get_batch_input(args, batch_data, aggregate_set, relation_set, device, model=None):
    items = torch.tensor(batch_data[:, 1], dtype=torch.long, device=device)
    labels = torch.tensor(batch_data[:, 2], dtype=torch.float, device=device)
    
    memories_h = []
    memories_r = []
    memories_t = []
    
    # 处理用户的记忆信息
    for i in range(args.n_hop):
        m_h = []
        m_r = []
        m_t = []
        
        for user in batch_data[:, 0]:
            h = []
            r = []
            t = []
            
            for relation in list(relation_set):
                h.append(aggregate_set[user][i][relation][0])
                r.append(aggregate_set[user][i][relation][1])
                t.append(aggregate_set[user][i][relation][2])
            
            m_h.append(h)
            m_r.append(r)
            m_t.append(t)
        
        # 转换为tensor并移动到设备
        m_h_tensor = torch.tensor(m_h, dtype=torch.long, device=device)
        m_r_tensor = torch.tensor(m_r, dtype=torch.long, device=device)
        m_t_tensor = torch.tensor(m_t, dtype=torch.long, device=device)
        
        memories_h.append(m_h_tensor)
        memories_r.append(m_r_tensor)
        memories_t.append(m_t_tensor)
    
    # 如果启用了动态负采样且负样本池有内容，混合难例负样本
    if model is not None and hasattr(model, 'update_negative_pool'):
        # 首先更新负样本池
        model.update_negative_pool(items, labels, memories_h, memories_r, memories_t)
        
        # 如果动态负采样启用且负样本池有内容，混合难例负样本
        if model.dynamic_negative and len(model.negative_pool) > 0:
            # 计算当前批次中的正样本数量
            pos_count = int((labels == 1).sum())
            if pos_count == 0:
                return items, labels, memories_h, memories_r, memories_t
            
            # 根据当前正样本数量和负采样比例，计算需要添加的难例负样本数量
            # 确保总负采样比例控制在1:4~1:8之间
            current_neg_count = int((labels == 0).sum())
            current_ratio = current_neg_count / pos_count if pos_count > 0 else 0
            
            # 计算还可以添加的负样本数量
            max_neg_count = pos_count * 8  # 最大负样本比例1:8
            add_neg_count = max_neg_count - current_neg_count
            
            if add_neg_count > 0 and len(model.negative_pool) > 0:
                # 从负样本池中随机采样难例负样本
                sample_count = min(add_neg_count, len(model.negative_pool), pos_count * 2)  # 每次最多添加正样本2倍数量的难例负样本
                if sample_count > 0:
                    # 随机选择负样本池中的样本
                    indices = np.random.choice(len(model.negative_pool), size=sample_count, replace=False)
                    sampled_negatives = [model.negative_pool[i] for i in indices]
                    
                    # 如果样本足够，将它们转换为tensor并添加到当前批次
                    if sampled_negatives:
                        # 从原始批次中获取一些用户信息（用于构建记忆信息）
                        # 注意：这里使用随机用户，实际应该使用与负样本相关的用户
                        # 由于当前负样本池中没有用户信息，我们使用原始批次中的用户
                        users = batch_data[:, 0]
                        
                        # 构建难例负样本的输入数据
                        new_items = []
                        new_labels = []
                        new_memories_h = []
                        new_memories_r = []
                        new_memories_t = []
                        
                        for i in range(args.n_hop):
                            new_m_h = []
                            new_m_r = []
                            new_m_t = []
                            new_memories_h.append(new_m_h)
                            new_memories_r.append(new_m_r)
                            new_memories_t.append(new_m_t)
                        
                        # 处理每个采样的负样本
                        for idx, neg_sample in enumerate(sampled_negatives):
                            # 随机选择一个用户（这是一个简化，实际应该有更好的方式）
                            user = np.random.choice(users)
                            
                            # 添加新的item和label
                            new_items.append(neg_sample['item'])
                            new_labels.append(0)  # 负样本
                            
                            # 添加记忆信息
                            for i in range(args.n_hop):
                                h = []
                                r = []
                                t = []
                                
                                for relation in list(relation_set):
                                    h.append(aggregate_set[user][i][relation][0])
                                    r.append(aggregate_set[user][i][relation][1])
                                    t.append(aggregate_set[user][i][relation][2])
                                
                                new_memories_h[i].append(h)
                                new_memories_r[i].append(r)
                                new_memories_t[i].append(t)
                        
                        # 转换为tensor
                        if new_items:
                            new_items_tensor = torch.tensor(new_items, dtype=torch.long, device=device)
                            new_labels_tensor = torch.tensor(new_labels, dtype=torch.float, device=device)
                            
                            # 转换记忆信息为tensor
                            for i in range(args.n_hop):
                                new_memories_h[i] = torch.tensor(new_memories_h[i], dtype=torch.long, device=device)
                                new_memories_r[i] = torch.tensor(new_memories_r[i], dtype=torch.long, device=device)
                                new_memories_t[i] = torch.tensor(new_memories_t[i], dtype=torch.long, device=device)
                            
                            # 将难例负样本混合到当前批次
                            items = torch.cat([items, new_items_tensor], dim=0)
                            labels = torch.cat([labels, new_labels_tensor], dim=0)
                            
                            for i in range(args.n_hop):
                                memories_h[i] = torch.cat([memories_h[i], new_memories_h[i]], dim=0)
                                memories_r[i] = torch.cat([memories_r[i], new_memories_r[i]], dim=0)
                                memories_t[i] = torch.cat([memories_t[i], new_memories_t[i]], dim=0)
    
    return items, labels, memories_h, memories_r, memories_t


def evaluation(args, model, data, aggregate_set, relation_set, batch_size, device):
    start = 0
    auc_list = []
    acc_list = []
    loss_list = []
    
    model.eval()
    while start < data.shape[0]:
        batch_data = data[start:start + batch_size]
        items, labels, memories_h, memories_r, memories_t = get_batch_input(args, batch_data, aggregate_set, relation_set, device, model)
        
        auc, acc, loss = model.eval_step(items, labels, memories_h, memories_r, memories_t)
        auc_list.append(auc)
        acc_list.append(acc)
        loss_list.append(loss)
        start += batch_size
    model.train()
    
    return float(np.mean(auc_list)), float(np.mean(acc_list)), float(np.mean(loss_list))


def topk_eval(args, model, train_data, test_data, aggregate_set, relation_set, device):
    k_list = [1, 5, 10, 20, 50]
    recall_list = {k: [] for k in k_list}
    precision_list = {k: [] for k in k_list}
    f1_list = {k: [] for k in k_list}
    ndcg_list = {k: [] for k in k_list}

    item_set = set(train_data[:, 1].tolist() + test_data[:, 1].tolist())
    train_record = _get_user_record(args, train_data, True)
    test_record = _get_user_record(args, test_data, False)
    user_list = list(set(train_record.keys()) & set(test_record.keys()))

    model.eval()
    for user in user_list:
        test_item_list = list(item_set - set(train_record[user]))
        item_score_map = dict()
        
        # 生成输入数据
        input_data = _get_topk_feed_data(user, test_item_list)
        
        # 批量处理
        start = 0
        while start < len(test_item_list):
            batch_test_item_list = test_item_list[start:start + args.batch_size]
            batch_input_data = input_data[start:start + args.batch_size]
            
            items, _, memories_h, memories_r, memories_t = get_batch_input(args, batch_input_data, aggregate_set, relation_set, device)
            scores = model.top_k(items, memories_h, memories_r, memories_t)
            
            for item, score in zip(batch_test_item_list, scores):
                item_score_map[item] = score
            
            start += args.batch_size
        
        # 排序并计算指标
        item_score_pair_sorted = sorted(item_score_map.items(), key=lambda x: x[1], reverse=True)
        item_sorted = [i[0] for i in item_score_pair_sorted]
        
        for k in k_list:
            hit_num = len(set(item_sorted[:k]) & set(test_record[user]))
            # recall@k
            recall = hit_num / len(set(test_record[user]))
            recall_list[k].append(recall)
            # precision@k
            precision = hit_num / len(set(item_sorted[:k]))
            precision_list[k].append(precision)
            # f1@k
            if (precision + recall) == 0:
                f1 = 0
            else:
                f1 = 2 * (recall * precision) / (precision + recall)
            f1_list[k].append(f1)
            # ndcg@k
            pos_items = list(test_record[user])
            rank_list = item_sorted[:k]
            ndcg = getNDCG(rank_list, pos_items)
            ndcg_list[k].append(ndcg)
    
    model.train()
    
    # 计算平均指标
    recall_dict = [np.mean(recall_list[k]) for k in k_list]
    precision_dict = [np.mean(precision_list[k]) for k in k_list]
    f1_dict = [np.mean(f1_list[k]) for k in k_list]
    ndcg_dict = [np.mean(ndcg_list[k]) for k in k_list]
    
    _show_recall_info(zip(k_list, recall_dict))
    _show_recall_info(zip(k_list, precision_dict))
    _show_recall_info(zip(k_list, f1_dict))
    _show_recall_info(zip(k_list, ndcg_dict))


def _get_user_record(args, data, is_train):
    user_history_dict = dict()
    for rating in data:
        user = rating[0]
        item = rating[1]
        label = rating[2]
        if is_train or label == 1:
            if user not in user_history_dict:
                user_history_dict[user] = set()
            user_history_dict[user].add(item)
    return user_history_dict


def _get_topk_feed_data(user, items):
    res = list()
    for item in items:
        res.append([user, item, 0])
    return np.array(res)


def _show_recall_info(recall_zip):
    res = ""
    for i, j in recall_zip:
        res += "K@%d:%.4f    " % (i, j)
    logging.info(res)


def getNDCG(rank_list, pos_items):
    relevance = np.ones_like(pos_items)
    if len(pos_items) == 1:
        it2rel = {pos_items[0]: 1}
    else:
        it2rel = {it: r for it, r in zip(pos_items, relevance)}
    
    rank_scores = np.asarray([it2rel.get(it, 0.0) for it in rank_list], dtype=np.float32)
    idcg = getDCG(relevance)
    dcg = getDCG(rank_scores)

    if dcg == 0.0:
        return 0.0
    else:
        ndcg = dcg / idcg
        return ndcg


def getDCG(scores):
    dcg = np.sum(np.divide(np.power(2, scores) - 1, np.log2(np.arange(scores.shape[0], dtype=np.float32) + 2)), dtype=np.float32)
    return dcg