from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import torch
import numpy as np
import os
import argparse
from train import load_model
from data_loader import load_data
from model import KGAN

app = Flask(__name__)

# 启用CORS
CORS(app)

# 全局变量存储模型和数据
model = None
data_info = None
args = None

# 加载模型和数据
def init_model():
    global model, data_info, args
    
    # 配置参数
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='course', help='which dataset to use')
    parser.add_argument('--dim', type=int, default=16, help='dimension of entity and relation embeddings')
    parser.add_argument('--n_hop', type=int, default=2, help='maximum hops')
    parser.add_argument('--n_relations', type=int, default=7, help='numbers of relations')
    parser.add_argument('--n_memory', type=int, default=32, help='size of aggregate set for each hop')
    parser.add_argument('--using_all_hops', type=bool, default=True, help='whether using outputs of all hops or just the last hop when making prediction')
    parser.add_argument('--show_topk', type=bool, default=False, help='top_k')
    parser.add_argument('--show_loss', type=bool, default=True, help='loss')
    parser.add_argument('--load_model', type=str, default=None, help='path to the model file to load')
    parser.add_argument('--early_stopping', type=bool, default=True, help='whether to use early stopping')
    parser.add_argument('--patience', type=int, default=10, help='number of epochs with no improvement after which training will be stopped')
    parser.add_argument('--min_delta', type=float, default=1e-4, help='minimum change in the monitored quantity to qualify as an improvement')
    parser.add_argument('--negative_ratio', type=int, default=4, help='negative sampling ratio (positive:negative)')
    parser.add_argument('--hard_negative', type=bool, default=True, help='whether to use hard negative sampling')
    parser.add_argument('--dynamic_negative', type=bool, default=True, help='whether to use dynamic negative sampling')
    parser.add_argument('--negative_pool_size', type=int, default=10000, help='size of dynamic negative pool')
    
    args = parser.parse_args([])
    
    # 加载数据
    data_info = load_data(args)
    train_data, test_data, n_entity, n_relation, aggregate_set, relation_set = data_info
    
    # 加载训练好的模型（使用最新的模型文件）
    model_files = [
        'kgan_model_best_1767489030.pt',
        'kgan_model_best_1767488383.pt',
        'kgan_model_best_1766732383.pt'
    ]
    
    model_path = None
    for model_file in model_files:
        potential_path = f'../saved_models/course/{model_file}'
        if os.path.exists(potential_path):
            model_path = potential_path
            break
    
    if model_path is None:
        print(f"模型文件不存在，请检查saved_models/course目录")
        exit(1)
    
    model, _, _ = load_model(model_path, data_info)
    model.eval()
    print(f"模型加载成功: {model_path}")

# 推荐API
@app.route('/api/recommend', methods=['GET'])
def recommend():
    global model, data_info, args
    
    # 获取用户ID
    user_id = request.args.get('user_id', type=int)
    if user_id is None:
        return jsonify({'error': '缺少user_id参数'}), 400
    
    # 获取数据信息
    train_data, test_data, n_entity, n_relation, aggregate_set, relation_set = data_info
    
    # 检查用户是否存在
    if user_id not in aggregate_set:
        return jsonify({'error': '用户不存在'}), 404
    
    # 获取所有候选项目
    all_items = set(train_data[:, 1].tolist() + test_data[:, 1].tolist())
    
    # 获取用户已交互的项目
    user_items = set()
    for data in [train_data, test_data]:
        user_data = data[data[:, 0] == user_id]
        user_items.update(user_data[:, 1].tolist())
    
    # 排除已交互的项目
    candidate_items = list(all_items - user_items)
    
    # 如果没有候选项目
    if not candidate_items:
        return jsonify({'error': '没有可推荐的项目'}), 404
    
    # 为用户生成推荐
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 批量处理候选项目
    batch_size = 128
    item_scores = {}
    
    for i in range(0, len(candidate_items), batch_size):
        batch_items = candidate_items[i:i+batch_size]
        current_batch_size = len(batch_items)
        
        # 构造批量输入数据
        batch_data = np.array([[user_id, item, 0] for item in batch_items])
        
        # 获取用户记忆信息
        memories_h = []
        memories_r = []
        memories_t = []
        
        for hop in range(args.n_hop):
            m_h = []
            m_r = []
            m_t = []
            
            # 为当前batch中的每个item构造记忆（都是同一个用户）
            for _ in range(current_batch_size):
                h = []
                r = []
                t = []
                
                for relation in list(relation_set):
                    h.append(aggregate_set[user_id][hop][relation][0])
                    r.append(aggregate_set[user_id][hop][relation][1])
                    t.append(aggregate_set[user_id][hop][relation][2])
                
                m_h.append(h)
                m_r.append(r)
                m_t.append(t)
            
            # 转换为tensor
            m_h_tensor = torch.tensor(m_h, dtype=torch.long, device=device)
            m_r_tensor = torch.tensor(m_r, dtype=torch.long, device=device)
            m_t_tensor = torch.tensor(m_t, dtype=torch.long, device=device)
            
            memories_h.append(m_h_tensor)
            memories_r.append(m_r_tensor)
            memories_t.append(m_t_tensor)
        
        # 构造items tensor
        items_tensor = torch.tensor(batch_items, dtype=torch.long, device=device)
        
        # 调试信息
        print(f"Batch size: {current_batch_size}")
        print(f"Items tensor shape: {items_tensor.shape}")
        for hop in range(args.n_hop):
            print(f"  Hop {hop}: memories_h shape: {memories_h[hop].shape}, memories_r shape: {memories_r[hop].shape}, memories_t shape: {memories_t[hop].shape}")
        
        # 获取推荐分数
        scores = model.top_k(items_tensor, memories_h, memories_r, memories_t)
        
        # 保存分数
        for item, score in zip(batch_items, scores):
            item_scores[item] = float(score)
    
    # 按分数排序，获取top 10推荐
    sorted_items = sorted(item_scores.items(), key=lambda x: x[1], reverse=True)[:10]
    
    # 返回结果
    result = {
        'user_id': user_id,
        'recommendations': [{'item_id': item, 'score': score} for item, score in sorted_items]
    }
    
    return jsonify(result)

# 健康检查API
@app.route('/api/health', methods=['GET'])
def health():
    global model
    return jsonify({'status': 'ok', 'model_loaded': model is not None})

@app.route('/')
def index():
    return send_from_directory('..', 'index.html')

if __name__ == '__main__':
    # 初始化模型
    init_model()
    
    # 解决UnicodeDecodeError问题
    import socket
    socket.getfqdn = lambda name: name
    
    # 启动Flask应用
    app.run(host='127.0.0.1', port=5000, debug=True, use_reloader=False)