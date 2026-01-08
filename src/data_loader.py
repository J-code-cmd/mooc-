import collections
import os
import numpy as np
import random


def load_data(args):
    train_data, test_data, user_history_dict = load_rating(args)
    n_entity, n_relation, kg, relation_set = load_kg(args)
    aggregate_set = get_aggregate_set(args, kg, user_history_dict, relation_set, n_entity)
    return train_data, test_data, n_entity, n_relation, aggregate_set, relation_set



def load_rating(args):
    import os
    import numpy as np
    
    # 使用当前文件的绝对路径来构造数据文件路径
    current_dir = os.path.dirname(os.path.abspath(__file__))
    rating_file = os.path.join(current_dir, '..', 'data', args.dataset, 'ratings_final')
    if os.path.exists(rating_file + '.npy'):
        rating_np = np.load(rating_file + '.npy')
        
    else:
        rating_np = np.loadtxt(rating_file + '.txt', dtype=np.int32)
        np.save(rating_file + '.npy', rating_np)
        

    return dataset_split(rating_np, args)



def build_entity_relation_map(kg):
    """
    Build entity-relation and relation-entity maps for hard negative sampling.
    """
    entity_relation_map = collections.defaultdict(list)
    relation_entity_map = collections.defaultdict(list)
    
    for head, relation, tail in kg:
        entity_relation_map[head].append((tail, relation))
        entity_relation_map[tail].append((head, relation))  # Assume relations are bidirectional for sampling
        relation_entity_map[relation].append(head)
        relation_entity_map[relation].append(tail)
    
    return entity_relation_map, relation_entity_map

def generate_hard_negatives(positive_samples, kg, entity_relation_map, relation_entity_map, negative_ratio):
    """
    Generate hard negative samples by replacing entities with similar ones (same relation type).
    """
    hard_negatives = []
    
    for user, item, label in positive_samples:
        if label == 1:  # Only generate negatives for positive samples
            # Get all relations connected to this item
            item_relations = entity_relation_map.get(item, [])
            
            if item_relations:
                # For each positive sample, generate multiple hard negatives
                for _ in range(negative_ratio):
                    # Choose a random relation connected to the item
                    tail, relation = random.choice(item_relations)
                    
                    # Get all entities connected by this relation
                    candidate_entities = relation_entity_map.get(relation, [])
                    
                    if candidate_entities:
                        # Choose a different entity with the same relation (hard negative)
                        new_item = random.choice(candidate_entities)
                        while new_item == item:  # Ensure it's different from original item
                            new_item = random.choice(candidate_entities)
                        
                        hard_negatives.append([user, new_item, 0])
    
    return np.array(hard_negatives)

def dataset_split(rating_np, args=None):
    print('splitting dataset ...')

    test_ratio = 0.2
    n_ratings = rating_np.shape[0]

    test_indices = np.random.choice(n_ratings, size=int(n_ratings * test_ratio), replace=False)
    train_indices = list(set(range(n_ratings)) - set(test_indices))

    user_history_dict = dict()
    for i in train_indices:
        user = rating_np[i][0]
        item = rating_np[i][1]
        rating = rating_np[i][2]
        if rating == 1:
            if user not in user_history_dict:
                user_history_dict[user] = []
            user_history_dict[user].append(item)

    train_indices = [i for i in train_indices if rating_np[i][0] in user_history_dict]
    test_indices = [i for i in test_indices if rating_np[i][0] in user_history_dict]

    train_data = rating_np[train_indices]
    test_data = rating_np[test_indices]
    
    # Apply hard negative sampling if enabled
    if args and args.hard_negative:
        # 确保负采样比例在1:4~1:8之间
        negative_ratio = max(4, min(8, args.negative_ratio))
        print(f"Generating hard negatives with ratio 1:{negative_ratio}...")
        
        # Load KG data for hard negative sampling
        current_dir = os.path.dirname(os.path.abspath(__file__))
        kg_file = os.path.join(current_dir, '..', 'data', args.dataset, 'kg_final')
        if os.path.exists(kg_file + '.npy'):
            kg_np = np.load(kg_file + '.npy')
        else:
            kg_np = np.loadtxt(kg_file + '.txt', dtype=np.int32)
            np.save(kg_file + '.npy', kg_np)
        
        # Build entity-relation maps
        entity_relation_map, relation_entity_map = build_entity_relation_map(kg_np)
        
        # Get positive samples from train data
        positive_train = train_data[train_data[:, 2] == 1]
        
        # Generate hard negatives
        hard_negatives = generate_hard_negatives(positive_train, kg_np, entity_relation_map, relation_entity_map, negative_ratio)
        
        # Combine positive samples with hard negatives
        train_data = np.vstack([positive_train, hard_negatives])
        
        print(f"Original positive samples: {len(positive_train)}")
        print(f"Generated hard negatives: {len(hard_negatives)}")
        print(f"New train data size: {len(train_data)}")
        print(f"Hard negative ratio: 1:{len(hard_negatives)/len(positive_train):.2f}")
        print(f"Note: Dynamic negative sampling will add additional hard negatives during training to reach total ratio 1:4~1:8")

    return train_data, test_data, user_history_dict



def load_kg(args):
    print('reading KG file ...')

    # 使用当前文件的绝对路径来构造数据文件路径
    current_dir = os.path.dirname(os.path.abspath(__file__))
    kg_file = os.path.join(current_dir, '..', 'data', args.dataset, 'kg_final')
    if os.path.exists(kg_file + '.npy'):
        kg_np = np.load(kg_file + '.npy')
    else:
        kg_np = np.loadtxt(kg_file + '.txt', dtype=np.int32)
        np.save(kg_file + '.npy', kg_np)

    n_entity = len(set(kg_np[:, 0]) | set(kg_np[:, 2]))
    relation_set = set(kg_np[:, 1])
    n_relation = len(set(kg_np[:, 1]))

    kg = construct_kg(kg_np)

    return n_entity, n_relation, kg, relation_set



def construct_kg(kg_np):
    print('constructing knowledge graph ...')
    kg = collections.defaultdict(list)
    for head, relation, tail in kg_np:
        kg[head].append((tail, relation))
    return kg



def get_aggregate_set(args, kg, user_history_dict, relation_set, n_entity):

    aggregate_set = collections.defaultdict(list)

    for user in user_history_dict:
        for h in range(args.n_hop):

            if h == 0:
                tails_of_last_hop = user_history_dict[user]
            else:
                tails_of_aggregation_R = aggregate_set[user][-1]
                tails_of_last_hop=[]
                for relation in list(relation_set):
                    t=tails_of_aggregation_R[relation][2]
                    tails_of_last_hop = t + tails_of_last_hop

            _aggregation_R=[]
            for relation in list(relation_set):
                h=[]
                r=[]
                t=[]
                for entity in tails_of_last_hop:
                    if entity == n_entity:
                        continue
                    for tail_and_relation in kg[entity]:
                        if tail_and_relation[1] == relation:
                            h.append(entity)
                            r.append(tail_and_relation[1])
                            t.append(tail_and_relation[0])
                if len(r) == 0:
                    _aggregation_R.append([[n_entity],[relation],[n_entity]])
                else:
                    _aggregation_R.append([h,r,t])

            for relation in list(relation_set):
                replace = len(_aggregation_R[relation][0]) < args.n_memory
                indices = np.random.choice(len(_aggregation_R[relation][0]), size=args.n_memory, replace=replace)
                _aggregation_R[relation][0] = [_aggregation_R[relation][0][i] for i in indices]
                _aggregation_R[relation][1] = [_aggregation_R[relation][1][i] for i in indices]
                _aggregation_R[relation][2] = [_aggregation_R[relation][2][i] for i in indices]
            aggregate_set[user].append(_aggregation_R)

    return aggregate_set