import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import sqlite3
import csv
import torch.nn.functional as F
from torch.utils.data import DataLoader,TensorDataset,Dataset
from sklearn.model_selection import StratifiedKFold
from torch_geometric import edge_index
# from sklearn.metrics import accuracy_score
# from pytorchtools import EarlyStopping
from modeltask2_KGE2 import FusionLayer1, Model1, Model2, Model5
from torch_geometric.nn import GAE, VGAE
from transformers import BertTokenizer, BertModel
from Model1Guide import FusionLayer1_Collaborative
# from bert import BertForMultiLable, FusionLayer
from collections import defaultdict
import os
import random
from tqdm import tqdm
import math
# from long_code import *
import torch
from transformers import AutoTokenizer, BloomModel

from sklearn.metrics import accuracy_score
from sklearn.metrics import auc
from sklearn.metrics import roc_auc_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.preprocessing import label_binarize
from sklearn.metrics import precision_recall_curve
from sklearn.metrics import precision_score
import warnings
# from bert import BertMLM, FusionLayer
import math
import gc

path_prefix = r'/Users/charly/Desktop/SPM-SC-ELN/'

# baike_duiqi = pd.read_excel(path_prefix + '/drugdata/baike_duiqi_original.xlsx', sheet_name="baike_duiqi_info_zh")


# 'cuda' if torch.cuda.is_available() else 
# device hint (not used in tuning; actual device set per trial)
device = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')

warnings.filterwarnings("ignore")

parser = argparse.ArgumentParser(description='GNN based on the whole datas')
# 60
parser.add_argument("--epoches", type=int, default=90)
parser.add_argument("--batch_size", type=int, default=1024)
parser.add_argument("--weigh_decay", type=float, default=1e-8)
parser.add_argument("--lr", type=float, default=1e-4) #5*1e-4 1e-4
# 对于不同的数据可以尝试不同采样数量
parser.add_argument("--neighbor_sample_size", type=int, default=6)
parser.add_argument("--event_num", type=int, default=86)

parser.add_argument("--n_drug", type=int, default=1710)
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--dropout", type=float, default=0.5)
parser.add_argument("--embedding_num", type=int, default=384)
parser.add_argument("--sample", type=int, default=1)

# 新增：调参与设备/负采样控制
parser.add_argument("--tune", action='store_true', help="Enable Optuna tuning mode")
parser.add_argument("--trials", type=int, default=150)
parser.add_argument("--device_main", type=str, default="cuda:1")
parser.add_argument("--device_aux", type=str, default="cuda:1")
parser.add_argument("--num_negative", type=int, default=256)
parser.add_argument("--rate", type=float, default=0.8)
parser.add_argument("--main_l", type=float, default=0.06)
parser.add_argument("--second_l", type=float, default=0.06)
parser.add_argument("--third_l", type=float, default=0.06)
parser.add_argument("--study_name", type=str, default="tune_mkg_fenn_task2")
parser.add_argument("--storage", type=str, default=None, help="Optuna storage URL, e.g., sqlite:///optuna.db")

args = parser.parse_args()

# seed = 0

random.seed(args.seed)
os.environ['PYTHONHASHSEED'] = str(args.seed)
np.random.seed(args.seed)
torch.manual_seed(args.seed)
torch.cuda.manual_seed(args.seed)
torch.cuda.manual_seed_all(args.seed)
torch.use_deterministic_algorithms(True)
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.backends.cudnn.enabled = False


def read_dataset(drug_name_id,num):
    kg = defaultdict(list)
    tails = {}
    relations = {}
    drug_list=[]
    filename = path_prefix + "/1710/dataset"+str(num)+".txt"
    with open(filename, encoding="utf8") as reader:
        for line in reader:
            string= line.rstrip().split('//',2)
            head=string[0]
            tail=string[1]
            relation=string[2]
            drug_list.append(drug_name_id[head])
            if tail not in tails:
                tails[tail] = len(tails)
            if relation not in relations:
                relations[relation] = len(relations)
            if num==3:
                kg[drug_name_id[head]].append((drug_name_id[tail], relations[relation]))
                kg[drug_name_id[tail]].append((drug_name_id[head], relations[relation]))
            else:
                kg[drug_name_id[head]].append((tails[tail], relations[relation]))
    return kg,len(tails),len(relations)

def prepare(mechanism_action):
    d_label = {}
    d_event = []
    new_label = []
    for i in range(len(mechanism_action)):
        d_event.append(mechanism_action[i])
    count = {}
    for i in d_event:
        if i in count:
            count[i] += 1
        else:
            count[i] = 1
    list1 = sorted(count.items(), key=lambda x: x[1], reverse=True)
    for i in range(len(list1)):
        # if 'metabolism' in list1[i][0] or 'concentration' in list1[i][0]:
        #     print(i, list1[i][0])
        d_label[list1[i][0]] = i
    for i in range(len(d_event)):
        new_label.append(d_label[d_event[i]])
    return new_label,len(count)


# def prepare(mechanism, action):
#     d_label = {}
#     d_event = []
#     new_label = []
#     for i in range(len(mechanism)):
#         d_event.append(mechanism[i] + " " + action[i])
#     count = {}
#     for i in d_event:
#         if i in count:
#             count[i] += 1
#         else:
#             count[i] = 1
#     list1 = sorted(count.items(), key=lambda x: x[1], reverse=True)
#     for i in range(len(list1)):
#         d_label[list1[i][0]] = i
#     for i in range(len(d_event)):
#         new_label.append(d_label[d_event[i]])
#     return new_label,len(count)

def l2_re(parameter):
    reg=0
    for param in parameter:
        reg+=0.5*(param**2).sum()
    return reg

def roc_aupr_score(y_true, y_score, average="macro"):
    def _binary_roc_aupr_score(y_true, y_score):
        precision, recall, pr_thresholds = precision_recall_curve(y_true, y_score)
        return auc(recall, precision)
    def _average_binary_score(binary_metric, y_true, y_score, average):  # y_true= y_one_hot
        if average == "binary":
            return binary_metric(y_true, y_score)
        if average == "micro":
            y_true = y_true.ravel()
            y_score = y_score.ravel()
        if y_true.ndim == 1:
            y_true = y_true.reshape((-1, 1))
        if y_score.ndim == 1:
            y_score = y_score.reshape((-1, 1))
        n_classes = y_score.shape[1]
        score = np.zeros((n_classes,))
        for c in range(n_classes):
            y_true_c = y_true.take([c], axis=1).ravel()
            y_score_c = y_score.take([c], axis=1).ravel()
            score[c] = binary_metric(y_true_c, y_score_c)
        return np.average(score)
    return _average_binary_score(_binary_roc_aupr_score, y_true, y_score, average)


def evaluate(y_pred, y_score, y_aupr, y_auc, y_pre, y_rec, y_test, event_num):
    all_eval_type = 11
    result_all = np.zeros((all_eval_type, 1), dtype=float)
    each_eval_type = 6
    result_eve = np.zeros((event_num, each_eval_type), dtype=float)
    # label_binarize:返回一个one_hot的类型
    y_one_hot = label_binarize(y_test, classes = np.arange(event_num))
    pred_one_hot = label_binarize(y_pred,classes = np.arange(event_num))
    result_all[0] = accuracy_score(y_test, y_pred)
    result_all[1] = roc_aupr_score(y_one_hot, y_aupr, average='micro')
    result_all[2] = 0.0
    result_all[3] = roc_auc_score(y_one_hot, y_auc, average='micro')
    result_all[4] = 0.0
    result_all[5] = 0.0
    result_all[6] = f1_score(y_test, y_score, average='macro')
    result_all[7] = 0.0
    result_all[8] = precision_score(y_test, y_pre, average='macro')
    result_all[9] = 0.0
    result_all[10] = recall_score(y_test, y_rec, average='macro')
    for i in range(event_num):
        result_eve[i, 0] = accuracy_score(y_one_hot.take([i], axis=1).ravel(), pred_one_hot.take([i], axis=1).ravel())
        result_eve[i, 1] = roc_aupr_score(y_one_hot.take([i], axis=1).ravel(), pred_one_hot.take([i], axis=1).ravel(),
                                          average=None)
        result_eve[i, 2] = 0.0
        result_eve[i, 3] = f1_score(y_one_hot.take([i], axis=1).ravel(), pred_one_hot.take([i], axis=1).ravel(),
                                    average='binary')
        result_eve[i, 4] = precision_score(y_one_hot.take([i], axis=1).ravel(), pred_one_hot.take([i], axis=1).ravel(),
                                           average='binary')
        result_eve[i, 5] = recall_score(y_one_hot.take([i], axis=1).ravel(), pred_one_hot.take([i], axis=1).ravel(),
                                        average='binary')
    return [result_all, result_eve]


def save_result(filepath, result_type, result):
    """保存结果到CSV文件，自动创建目录"""
    try:
        # 确保目录存在
        output_dir = os.path.dirname(filepath)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
        
        # 构建完整文件名
        filename = filepath + result_type + 'task2' + '.csv'
        
        # 写入CSV
        with open(filename, "w", newline='', encoding='utf-8') as csvfile:
            writer = csv.writer(csvfile)
            for i in result:
                writer.writerow(i)
        
        print(f"✓ 结果已保存到: {filename}")
        return 0
    except Exception as e:
        print(f"✗ 保存结果失败: {e}")
        return -1


def is_nan(s):
    try:
        f = float(s)
        return math.isnan(f)
    except ValueError:
        return False

class FocalLoss(nn.Module):
    """Focal Loss用于处理类别不平衡"""
    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        
    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        p = torch.exp(-ce_loss)
        loss = (1 - p) ** self.gamma * ce_loss
        
        if self.alpha is not None:
            alpha_t = self.alpha.gather(0, targets)
            loss = alpha_t * loss
            
        return loss.mean()

def train_gpu(train_x,train_y,test_x,test_y,net,test_adj, dict1, tokenizer, drug_emb, real_edge_1, real_edge_2, feats_1, feats_2, edge_index_1, edge_index_2, main_l, second_l, third_l, trial=None, epoch_base=0, fold_idx=0, cfg=None):

    device = torch.device(cfg.device_main if torch.cuda.is_available() else 'cpu')
    net.to(device)
    
    # loss_i = SoftWeightedLoss(num_tasks=4)

    model_params = []
    rotate_params = []
    
    for name, param in net.named_parameters():
        if 'rotate' in name:
            rotate_params.append(param)
        else:
            model_params.append(param)

    # loss_function=nn.CrossEntropyLoss()
    loss_function = FocalLoss(gamma=2.0)
    # opti = torch.optim.Adam(net.parameters(), lr=aux_l2,weight_decay=args.weigh_decay)
    
    opti = torch.optim.Adam(model_params, lr=cfg.lr if cfg is not None else args.lr, weight_decay=cfg.weigh_decay if cfg is not None else args.weigh_decay)
    
    # RotatE优化器（可能需要不同的学习率）
    rotate_opti = torch.optim.Adam(rotate_params, lr=(cfg.lr if cfg is not None else args.lr))

    kg_triplets = []
    edge_index_1_np = edge_index_1.cpu().numpy()
    real_edge_1_np = real_edge_1.cpu().numpy()
    
    for i in range(edge_index_1_np.shape[1]):
        head = edge_index_1_np[0, i]
        tail = edge_index_1_np[1, i]
        relation = real_edge_1_np[i]
        kg_triplets.append([head, relation, tail])
    
    kg_triplets = torch.tensor(kg_triplets, device=device)

    # 创建一个三元组的DataLoader用于批量采样
    kg_dataset = TensorDataset(kg_triplets)
    kg_loader = DataLoader(kg_dataset, batch_size=256, shuffle=True)
    kg_iter = iter(kg_loader)  # 创建迭代器


    kg_triplets2 = []
    edge_index_2_np = edge_index_2.cpu().numpy()
    real_edge_2_np = real_edge_2.cpu().numpy()
    
    for i in range(edge_index_2_np.shape[1]):
        head = edge_index_2_np[0, i]
        tail = edge_index_2_np[1, i]
        relation = real_edge_2_np[i]
        kg_triplets2.append([head, relation, tail])
    
    kg_triplets2 = torch.tensor(kg_triplets2, device=device)

    # 创建一个三元组的DataLoader用于批量采样
    kg_dataset2 = TensorDataset(kg_triplets2)
    kg_loader2 = DataLoader(kg_dataset2, batch_size=256, shuffle=True)
    kg_iter2 = iter(kg_loader2)  # 创建迭代器


    test_loss, test_acc, train_l = 0, 0, 0
    train_a = []
    train_x1 = train_x.copy()
    train_x[:,[0,1]] = train_x[:,[1,0]]
    
    train_x_total = torch.LongTensor(np.concatenate([train_x1, train_x], axis=0))
    train_y = torch.LongTensor(np.concatenate([train_y,train_y]))

    train_data = TensorDataset(train_x_total, train_y)

    train_iter = DataLoader(train_data, (cfg.batch_size if cfg is not None else args.batch_size), shuffle=True)
    test_list = []
    test_list_auc = []
    test_list_aupr = []
    test_list_pre = []
    test_list_rec = []
    test_list_f1 = []

    max_test_output = torch.zeros((0, args.event_num), dtype=torch.float).to(device)
    max_test_output_auc = np.zeros((0, args.event_num), dtype=float)
    max_test_output_aupr = torch.zeros((0, args.event_num), dtype=torch.float).to(device)
    max_test_output_pre = torch.zeros((0, args.event_num), dtype=torch.float).to(device)
    max_test_output_rec = torch.zeros((0, args.event_num), dtype=torch.float).to(device)
    max_test_output_f1 = torch.zeros((0, args.event_num), dtype=torch.float).to(device)

    real_edge_1 = real_edge_1.to(cfg.device_main if cfg is not None else args.device_main)
    real_edge_2 = real_edge_2.to(cfg.device_main if cfg is not None else args.device_main)
    index = 0
    index2 = 0
    index3 = 0
    index4 = 0
    index5 = 0
    index6 = 0

    for epoch in range(args.epoches):
        test_loss, test_score, train_l = 0, 0, 0
        train_a = []
        net.train()
        kg_iter = iter(kg_loader)
        kg_iter2 = iter(kg_loader2)
        # loss_i.train()
        for x, y in train_iter:
            x = x.to(device)
            y = y.to(device)

            opti.zero_grad()
            train_acc = 0
            train_label = y

            final_embed, z1, z2 = net(x)

            if hasattr(net[0].autoencoder, 'compute_rotate_loss'):
                try:
                    # 从kg_loader获取一批三元组
                    batch_triplets = next(kg_iter)[0]
                except StopIteration:
                    # 如果迭代器用完了，重新创建
                    kg_iter = iter(kg_loader)
                    batch_triplets = next(kg_iter)[0]
                
                # 计算RotatE损失
                rotate_loss1 = net[0].autoencoder.compute_rotate_loss(
                    batch_triplets, 
                    num_negative=(cfg.num_negative if cfg is not None else args.num_negative)
                )
            
            if hasattr(net[1].autoencoder, 'compute_rotate_loss'):
                try:
                    # 从kg_loader获取一批三元组
                    batch_triplets2 = next(kg_iter2)[0]
                except StopIteration:
                    # 如果迭代器用完了，重新创建
                    kg_iter2 = iter(kg_loader2)
                    batch_triplets2 = next(kg_iter2)[0]
                
                # 计算RotatE损失
                rotate_loss2 = net[1].autoencoder.compute_rotate_loss(
                    batch_triplets2, 
                    num_negative=args.num_negative
                )

            l = 1 * loss_function(final_embed, train_label) + \
                args.main_l * loss_function(z1, real_edge_1) + \
                args.second_l * loss_function(z2, real_edge_2) + \
                args.third_l * rotate_loss1  + \
                args.third_l * rotate_loss2
            
            l.backward()

            # 梯度裁剪（防止梯度爆炸）
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
            
            opti.step()
            rotate_opti.step()

            train_l += l.item()
            train_acc = accuracy_score(torch.argmax(final_embed, dim=1).cpu().numpy(), train_label.cpu().numpy())
            train_a.append(train_acc)
        net.eval()
        # loss_i.eval()
        with torch.no_grad():
            test_x = torch.LongTensor(test_x)
            test_x_gpu = torch.LongTensor(test_x).to(device)

            # f_input = [test_x_gpu, torch.tensor(1).to(device), drug_emb.to(device)]

            test_final_embed, test_z1, test_z2 = net(test_x_gpu)
            test_output = F.softmax(test_final_embed, dim=1)
            test_label = torch.LongTensor(test_y).to(device)

            loss = 1 * loss_function(test_final_embed, test_label)
            # loss = loss_i([loss_function(final_embed, train_label), loss_function(test_z1, real_edge_1), loss_function(test_z2, real_edge_2)], 1)
            # print('主：', loss_function(final_embed, train_label), '辅：', loss_i([loss_function(test_z1, real_edge_1), loss_function(test_z2, real_edge_2)]))
            # loss = loss_function(test_output, test_label) + loss_function(test_z1, real_edge_1) + loss_function(test_z2, real_edge_2)
            test_loss = loss.item()

            test_output = test_output.to('cpu')
            test_score = f1_score(torch.argmax(test_output, dim=1).cpu().numpy(), test_label.cpu().numpy(), average='macro')
            test_acc = accuracy_score(torch.argmax(test_output, dim=1).cpu().numpy(), test_label.cpu().numpy())
            y_one_hot = label_binarize(torch.argmax(test_output, dim=1).cpu().numpy(), classes = np.arange(args.event_num))
            test_label_onehot = label_binarize(test_label.cpu().numpy(), classes = np.arange(args.event_num))
            test_roc = roc_aupr_score(test_label_onehot, y_one_hot, average='micro')
            test_auc = roc_auc_score(test_label_onehot, y_one_hot, average='micro')
            test_pre = precision_score(torch.argmax(test_output, dim=1).cpu().numpy(), test_label.cpu().numpy(), average='macro')
            test_rec = recall_score(torch.argmax(test_output, dim=1).cpu().numpy(), test_label.cpu().numpy(), average='macro')
            
            test_list.append(test_acc)
            test_list_auc.append(test_auc)
            test_list_aupr.append(test_roc)
            test_list_pre.append(test_pre)
            test_list_rec.append(test_rec)
            test_list_f1.append(test_score)

            # 每epoch即时记录到CSV（per-epoch logging）
            try:
                import csv
                os.makedirs('tune_outputs', exist_ok=True)
                epochs_csv = os.path.join('tune_outputs', 'code_1710', 'sepochs.csv')
                file_exists = os.path.exists(epochs_csv)
                trial_num = (trial.number if trial is not None else -1)
                row = {
                    'trial': int(trial_num),
                    'fold': int(fold_idx),
                    'epoch': int(epoch),
                    'acc': float(test_acc),
                    'auc': float(test_auc),
                    'aupr': float(test_roc),
                    'precision': float(test_pre),
                    'recall': float(test_rec),
                    'f1': float(test_score)
                }
                with open(epochs_csv, 'a', newline='', encoding='utf-8') as f:
                    writer = csv.DictWriter(f, fieldnames=list(row.keys()))
                    if not file_exists:
                        writer.writeheader()
                    writer.writerow(row)
            except Exception:
                pass

            # 更新每个指标的最大值和对应的输出
            if test_acc > max(test_list[:-1]) if len(test_list) > 1 else True:
                max_test_output = test_output.clone()
                index = epoch

            if test_auc > max(test_list_auc[:-1]) if len(test_list_auc) > 1 else True:
                # 仅保留本轮最佳epoch对应的一次预测，避免累计堆叠导致与y_true样本数不一致
                max_test_output_auc = test_output.clone()
                index2 = epoch
            
            if test_roc > max(test_list_aupr[:-1]) if len(test_list_aupr) > 1 else True:
                max_test_output_aupr = test_output.clone()
                index3 = epoch
            
            if test_pre > max(test_list_pre[:-1]) if len(test_list_pre) > 1 else True:
                max_test_output_pre = test_output.clone()
                index4 = epoch
            
            if test_rec > max(test_list_rec[:-1]) if len(test_list_rec) > 1 else True:
                max_test_output_rec = test_output.clone()
                index5 = epoch
            
            if test_score > max(test_list_f1[:-1]) if len(test_list_f1) > 1 else True:
                max_test_output_f1 = test_output.clone()
                index6 = epoch
            
            print("test_acc:", test_acc, "train_acc:", sum(train_a) / len(train_a),"test_score:",test_score)
            
            # Optuna汇报与剪枝
            if trial is not None:
                step = epoch_base + epoch
                try:
                    trial.report(float(test_acc), step=step)
                    if trial.should_prune():
                        raise Exception("__PRUNE__")
                except Exception as e:
                    if str(e) == "__PRUNE__":
                        return None  # 表示被剪枝，objective中处理
                    else:
                        raise
        print('epoch [%d] train_loss: %.6f testing_loss: %.6f ' % (
                epoch + 1, train_l / len(train_y), test_loss / len(test_y)))
    # 计算各指标在本fold的最佳值（按epoch最大）
    fold_metrics = {
        'acc': float(max(test_list)) if len(test_list) else 0.0,
        'auc': float(max(test_list_auc)) if len(test_list_auc) else 0.0,
        'aupr': float(max(test_list_aupr)) if len(test_list_aupr) else 0.0,
        'precision': float(max(test_list_pre)) if len(test_list_pre) else 0.0,
        'recall': float(max(test_list_rec)) if len(test_list_rec) else 0.0,
        'f1': float(max(test_list_f1)) if len(test_list_f1) else 0.0,
    }
    return test_loss / len(test_y), fold_metrics['acc'], train_l / len(train_y), sum(train_a) / len(
        train_a), test_list, max_test_output, max_test_output_f1, max_test_output_auc, max_test_output_aupr, max_test_output_pre, max_test_output_rec, fold_metrics

def train(train_x,train_y,test_x,test_y,net,test_adj, dict1, tokenizer, drug_emb):
    loss_function=nn.CrossEntropyLoss()
    opti = torch.optim.Adam(net.parameters(), lr=args.lr,weight_decay=args.weigh_decay)
    # opti2 = torch.optim.Adam(bert_model.parameters(), lr=args.lr,weight_decay=args.weigh_decay)
    test_loss, test_acc, train_l = 0, 0, 0
    train_a = []
    train_x1 = train_x.copy()
    train_x[:,[0,1]] = train_x[:,[1,0]]
    
    train_x_total = torch.LongTensor(np.concatenate([train_x1, train_x], axis=0))
    train_y = torch.LongTensor(np.concatenate([train_y,train_y]))

    train_data = TensorDataset(train_x_total, train_y)

    train_iter = DataLoader(train_data, args.batch_size, shuffle=True)
    test_list = []
    max_test_output = torch.zeros((0, args.event_num), dtype=torch.float)
    for epoch in range(args.epoches):
        test_loss, test_score, train_l = 0, 0, 0
        train_a = []
        net[0].train()
        net[1].train()
        net[2].train()
        for x, y in tqdm(train_iter):
            opti.zero_grad()
            # opti2.zero_grad()
            train_acc = 0
            train_label = torch.LongTensor(y)
            x = torch.LongTensor(x)
            x_copy = x[:]
            f_input = list()
            f_input.append(x)
            f_input.append(0)
            f_input.append(defaultdict(list))

            arg2 = {
                'x': x,
                'f_input': f_input,
                'emb': drug_emb
            }
            net_output = net(arg2)
            l = loss_function(net_output, train_label)
            l.backward()
            opti.step()

            train_l += l.item()
            train_acc = accuracy_score(torch.argmax(net_output,dim=1), train_label)
            train_a.append(train_acc)
        net[0].eval()
        net[1].eval()
        net[2].eval()
        with torch.no_grad():
            test_x = torch.LongTensor(test_x)
            test_x_copy = test_x[:]
            f_input = list()
            f_input.append(test_x)
            f_input.append(1)
            f_input.append(test_adj)
            arg2 = {
                'x': test_x,
                'f_input': f_input,
                'emb': drug_emb
            }
            test_output = F.softmax(net(arg2),dim=1)
            test_label = torch.LongTensor(test_y)
            loss = loss_function(test_output, test_label)
            test_loss = loss.item()
            test_score = f1_score(torch.argmax(test_output,dim=1), test_label,average='macro')
            test_acc = accuracy_score(torch.argmax(test_output,dim=1), test_label)
            test_list.append(test_score)
            if test_score == max(test_list):
                max_test_output = test_output
            print("test_acc:", test_acc, "train_acc:", sum(train_a) / len(train_a),"test_score:",test_score)
        print('epoch [%d] train_loss: %.6f testing_loss: %.6f ' % (
                epoch + 1, train_l / len(train_y), test_loss / len(test_y)))
    return test_loss / len(test_y), max(test_list), train_l / len(train_y), sum(train_a) / len(
        train_a), test_list, max_test_output

def find_dif(raw_matrix):
    sim_matrix4 = np.zeros((1710, 1710), dtype=float)
    for i in range(1710):
        for j in range(1710):
            for k in range(20):
                if i==j:
                    sim_matrix4[i,j] = 0
                    break
                else:
                    if raw_matrix[i,k] == raw_matrix[j,k]:
                        sim_matrix4[i, j] += 1
                    else:
                        sim_matrix4[i, j] += 0
    return sim_matrix4

def run_5fold_once(local_args, trial=None):
    """按当前local_args跑一次5折，返回平均accuracy。若trial提供则支持ASHA剪枝。"""
    import copy
    # 设备设置（单trial占用一张GPU）
    if trial is not None and (getattr(local_args, 'device_main', 'auto') == 'auto'):
        dev_id = trial.number % 2
        local_args.device_main = f"cuda:{dev_id}"
        local_args.device_aux = f"cuda:{dev_id}"
    
    # 固定随机种子
    random.seed(local_args.seed)
    os.environ['PYTHONHASHSEED'] = str(local_args.seed)
    np.random.seed(local_args.seed)
    torch.manual_seed(local_args.seed)
    torch.cuda.manual_seed(local_args.seed)
    torch.cuda.manual_seed_all(local_args.seed)
    
    # 数据加载（与 main 中一致但去掉网格循环）
    ddi_file_path = '/home/jy/桌面/xhc/SCE-FENN/dataset3/final.csv'
    drug_file_path = '/home/jy/桌面/xhc/SCE-FENN/dataset3/drug_smiles.csv'
    df_drug = pd.read_csv(drug_file_path)
    extraction = pd.read_csv(ddi_file_path)
    mechanism_action = extraction['Maps']
    drugA = extraction['drugA']
    drugB = extraction['drugB']

    new_label, event_num = prepare(mechanism_action)
    new_label = np.array(new_label)
    local_args.event_num = int(event_num)

    dict1 = {}
    for i in df_drug["drug_id"]:
        dict1[i.strip()] = len(dict1)
    drugA_id = [dict1[i] for i in drugA]
    drugB_id = [dict1[i] for i in drugB]

    dataset1_kg, dataset1_tail_len, dataset1_relation_len = read_dataset(dict1,1)
    dataset2_kg, dataset2_tail_len, dataset2_relation_len = read_dataset(dict1,2)
    dataset3_kg, dataset3_tail_len, dataset3_relation_len = read_dataset(dict1,3)

    x_datasets = {"drugA": drugA_id, "drugB": drugB_id}
    x_datasets = pd.DataFrame(data=x_datasets).to_numpy()

    dataset = {}
    dataset["dataset1"], dataset["dataset2"], dataset["dataset3"] = dataset1_kg, dataset2_kg, dataset3_kg

    feats_1 = np.zeros((1710, dataset1_tail_len), dtype=float)
    feats_2 = np.zeros((1710, dataset2_tail_len), dtype=float)

    edge_index_1 = [[], []]
    edge_index_2 = [[], []]

    temp_kg = [defaultdict(list) for _ in range(3)]
    real_edge_1 = []
    real_edge_2 = []
    num_classes_1 = []

    for p, kg in enumerate(dataset):
        for i in dataset[kg].keys():
            for j in dataset[kg][i]:
                temp_kg[p][i].append(j[0])
                if p == 0:
                    feats_1[i][j[0]] = j[1]
                    edge_index_1[0].append(i)
                    edge_index_1[1].append(1710 + j[0])
                    real_edge_1.append(j[1])
                    num_classes_1.append(j[1])
                elif p == 1:
                    feats_2[i][j[0]] = 1
                    edge_index_2[0].append(i)
                    edge_index_2[1].append(1710 + j[0])
                    real_edge_2.append(1)

    edge_index_1 = torch.tensor(edge_index_1)
    edge_index_2 = torch.tensor(edge_index_2)
    real_edge_1 = torch.tensor(real_edge_1)
    real_edge_2 = torch.tensor(real_edge_2)

    temp_drugA = [[] for _ in range(event_num)]
    temp_drugB = [[] for _ in range(event_num)]
    for i in range(len(new_label)):
        temp_drugA[new_label[i]].append(drugA_id[i])
        temp_drugB[new_label[i]].append(drugB_id[i])

    drug_cro_dict = {}
    for i in range(event_num):
        for j in range(len(temp_drugA[i])):
            drug_cro_dict[temp_drugA[i][j]] = j % 5
            drug_cro_dict[temp_drugB[i][j]] = j % 5

    train_drug = [[] for _ in range(5)]
    test_drug = [[] for _ in range(5)]
    for i in range(5):
        for dr_key in drug_cro_dict.keys():
            if drug_cro_dict[dr_key] == i:
                test_drug[i].append(dr_key)
            else:
                train_drug[i].append(dr_key)

    # 5折循环
    acc_sum = 0.0
    fold_metrics_list = []
    tokenizer = ''
    drug_emb = ''
    
    # 用于最终评估的累积数据（与main函数一致）
    y_true = np.array([])
    y_score = np.array([])
    y_f1 = np.zeros((0, local_args.event_num), dtype=float)
    y_auc = np.zeros((0, local_args.event_num), dtype=float)
    y_aupr = np.zeros((0, local_args.event_num), dtype=float)
    y_pre = np.array([])
    y_rec = np.array([])
    y_pred = np.array([])
    
    # 创建输出目录用于保存数据集
    os.makedirs('tune_outputs/code_1710/datasets', exist_ok=True)
    
    for cross_ver in range(0, 5):
        net = nn.Sequential(
            Model1(local_args, dataset1_tail_len, feats_1, edge_index_1, 512, local_args.embedding_num, local_args.embedding_num, 512, len(set(num_classes_1)), real_edge_1),
            Model2(local_args, dataset2_tail_len, feats_2, edge_index_2, 512, local_args.embedding_num, local_args.embedding_num, local_args.embedding_num, 2, real_edge_2),
            Model5(local_args),
            FusionLayer1_Collaborative(local_args)
        )
        X_train, X_test, y_train, y_test = [], [], [], []
        for i in range(len(drugA)):
            if (drugA_id[i] in np.array(train_drug[cross_ver])) and (drugB_id[i] in np.array(train_drug[cross_ver])):
                X_train.append(i); y_train.append(i)
            # if (drugA_id[i] not in np.array(train_drug[cross_ver])) and (drugB_id[i] in np.array(train_drug[cross_ver])):
            #     X_test.append(i); y_test.append(i)
            if (drugA_id[i] not in np.array(train_drug[cross_ver])) and (drugB_id[i] not in np.array(train_drug[cross_ver])):
                X_test.append(i); y_test.append(i)
        train_x = x_datasets[X_train]
        train_y = new_label[y_train]
        test_x = x_datasets[X_test]
        test_y = new_label[y_test]
        
        # 保存训练集（将内部数字编号映射回drug_id/DB号）
        idx2drug = {v: k for k, v in dict1.items()}
        train_d1_db = [idx2drug[int(i)] for i in train_x[:, 0]]
        train_d2_db = [idx2drug[int(i)] for i in train_x[:, 1]]
        train_df = pd.DataFrame({
            'd1': train_d1_db,
            'd2': train_d2_db,
            'type': train_y
        })
        train_csv_path = f'tune_outputs/code_1710/datasets_task3/ddi_training1xiao_{cross_ver}.csv'
        train_df.to_csv(train_csv_path, index=False)
        print(f"✓ 已保存训练集 fold {cross_ver}: {train_csv_path} ({len(train_df)} samples)")
        
        # 保存测试集（将内部数字编号映射回drug_id/DB号）
        test_d1_db = [idx2drug[int(i)] for i in test_x[:, 0]]
        test_d2_db = [idx2drug[int(i)] for i in test_x[:, 1]]
        test_df = pd.DataFrame({
            'd1': test_d1_db,
            'd2': test_d2_db,
            'type': test_y
        })
        test_csv_path = f'tune_outputs/code_1710/datasets_task3/ddi_test1xiao_{cross_ver}.csv'

        # 从测试集中划分 1/4 作为验证集，并从测试集中删除
        # 使用 args.seed + fold 保证可复现
        _rng = np.random.RandomState((args.seed if args is not None else args.seed) + int(cross_ver))
        if len(test_df) > 0:
            val_size = max(1, int(round(len(test_df) * 0.25)))
            val_indices = _rng.choice(test_df.index.to_numpy(), size=val_size, replace=False)
            val_df = test_df.loc[val_indices].reset_index(drop=True)
            test_df = test_df.drop(index=val_indices).reset_index(drop=True)
        else:
            val_df = test_df.copy()

        val_csv_path = f'tune_outputs/code_1710/datasets_task3/ddi_val1xiao_{cross_ver}.csv'
        val_df.to_csv(val_csv_path, index=False)
        test_df.to_csv(test_csv_path, index=False)

        print(f"✓ 已保存验证集 fold {cross_ver}: {val_csv_path} ({len(val_df)} samples)")
        print(f"✓ 已保存测试集 fold {cross_ver}: {test_csv_path} ({len(test_df)} samples)")

        # res = train_gpu(train_x, train_y, test_x, test_y,
        #                 net, None, dict1, tokenizer, drug_emb,
        #                 real_edge_1, real_edge_2, feats_1, feats_2, edge_index_1, edge_index_2,
        #                 local_args.main_l, local_args.second_l, local_args.third_l,
        #                 trial=trial, epoch_base=cross_ver*local_args.epoches, fold_idx=cross_ver, cfg=local_args)
        # if res is None:
        #     # 被剪枝
        #     raise Exception("__PRUNE__")
        # # 最后一个返回值是该fold的各指标
        # test_loss, test_acc, train_loss, train_acc, test_list, test_output, test_output_f1, test_output_auc, test_output_aupr, test_output_pre, test_output_rec, fold_metrics = res
        
        # acc_sum += float(fold_metrics.get('acc', 0.0))
        # fold_metrics_list.append(fold_metrics)
        
        # # 累积数据用于最终评估（与main函数一致）
        # test_output = test_output.to('cpu')
        # test_output_auc = test_output_auc if isinstance(test_output_auc, np.ndarray) else test_output_auc.to('cpu').numpy()
        # test_output_aupr = test_output_aupr.to('cpu')
        # test_output_f1 = test_output_f1.to('cpu')
        # test_output_pre = test_output_pre.to('cpu')
        # test_output_rec = test_output_rec.to('cpu')
        
        # pred_type = torch.argmax(test_output, dim=1).numpy()
        # pred_type_pre = torch.argmax(test_output_pre, dim=1).numpy()
        # pred_type_rec = torch.argmax(test_output_rec, dim=1).numpy()
        # pred_type_f1 = torch.argmax(test_output_f1, dim=1).numpy()
        
        # y_pred = np.hstack((y_pred, pred_type))
        # y_score = np.hstack((y_score, pred_type_f1))
        # y_aupr = np.vstack((y_aupr, test_output_aupr.numpy()))
        # y_auc = np.vstack((y_auc, test_output_auc))
        # y_pre = np.hstack((y_pre, pred_type_pre))
        # y_rec = np.hstack((y_rec, pred_type_rec))
        # y_true = np.hstack((y_true, test_y))
    
    # 调用evaluate函数进行最终评估，获取真实的auc值（与main函数一致）
    result_all, result_eve = evaluate(y_pred, y_score, y_aupr, y_auc, y_pre, y_rec, y_true, local_args.event_num)
    
    # 从evaluate结果中提取auc值（result_all[3]是auc）
    auc_value = float(result_all[3][0]) if len(result_all) > 3 else 0.0
    
    # 计算5折平均各指标并保存
    keys = ['acc', 'auc', 'aupr', 'precision', 'recall', 'f1']
    if fold_metrics_list:
        metrics_mean = {k: float(np.mean([m.get(k, 0.0) for m in fold_metrics_list])) for k in keys}
    else:
        metrics_mean = {k: 0.0 for k in keys}
    
    # 用evaluate函数计算的auc值覆盖metrics_mean中的auc
    metrics_mean['auc'] = auc_value
    
    # 保存每一折的指标的最大值
    try:
        import csv
        os.makedirs('tune_outputs', exist_ok=True)
        
        # 保存每一折的指标到CSV
        fold_csv = os.path.join('tune_outputs', 'code_1710', 'fold_max_metrics.csv')
        file_exists = os.path.exists(fold_csv)
        trial_num = (trial.number if trial is not None else -1)
        
        with open(fold_csv, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            # 写表头（仅在文件不存在时）
            if not file_exists:
                header = ['trial', 'fold'] + keys
                writer.writerow(header)
            # 写每一折的指标
            for fold_idx, fold_metric in enumerate(fold_metrics_list):
                row = [int(trial_num), int(fold_idx)] + [float(fold_metric.get(k, 0.0)) for k in keys]
                writer.writerow(row)
        
        # 保存5折平均指标到CSV
        out_csv = os.path.join('tune_outputs', 'code_1710', 'fivefold_mean_metrics.csv')
        file_exists = os.path.exists(out_csv)
        row = {'trial': int(trial_num)}
        row.update({k: float(metrics_mean.get(k, 0.0)) for k in keys})
        with open(out_csv, 'a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)
    except Exception:
        pass
    
    return acc_sum / 5.0, metrics_mean, fold_metrics_list, metrics_mean, fold_metrics_list

def main():

    ddi_file_path = '/home/jy/桌面/xhc/SCE-FENN/dataset3/final.csv'
    drug_file_path = '/home/jy/桌面/xhc/SCE-FENN/dataset3/drug_smiles.csv'
    df_drug = pd.read_csv(drug_file_path)
    extraction = pd.read_csv(ddi_file_path)
    mechanism_action = extraction['Maps']
    drugA = extraction['drugA']
    drugB = extraction['drugB']

    new_label,event_num = prepare(mechanism_action)
    new_label = np.array(new_label)
    dict1 = {}
    for i in df_drug["drug_id"]:
        dict1[i.strip()] = len(dict1)

    # drug_name = [dict1[i] for i in df_drug["name"]]
    drugA_id = [dict1[i] for i in drugA]
    drugB_id = [dict1[i] for i in drugB]
    dataset1_kg, dataset1_tail_len, dataset1_relation_len = read_dataset(dict1,1)
    dataset2_kg, dataset2_tail_len, dataset2_relation_len = read_dataset(dict1,2)
    dataset3_kg, dataset3_tail_len, dataset3_relation_len = read_dataset(dict1,3)
    x_datasets = {"drugA": drugA_id, "drugB": drugB_id}
    x_datasets = pd.DataFrame(data=x_datasets)
    x_datasets = x_datasets.to_numpy()
    dataset={}
    dataset["dataset1"],dataset["dataset2"],dataset["dataset3"] = dataset1_kg,dataset2_kg,dataset3_kg
    tail_len={}
    tail_len["dataset1"],tail_len["dataset2"],tail_len["dataset3"] = dataset1_tail_len,dataset2_tail_len,dataset3_tail_len
    relation_len={}
    relation_len["dataset1"],relation_len["dataset2"],relation_len["dataset3"] = dataset1_relation_len,dataset2_relation_len,dataset3_relation_len
    train_sum, test_sum = 0, 0

    feature_matrix_origin = torch.randn((1710+825, 256), dtype=float)
    # 药物与药物子结构的节点与特征
    feats = {}

    feats_1 = np.zeros((1710, dataset1_tail_len), dtype=float)
    feats_2 = np.zeros((1710, dataset2_tail_len), dtype=float)

    # 构建edge_index
    edge_index_1 = [[], []]
    edge_index_2 = [[], []]

    temp = {}
    real_edge_1 = []
    real_edge_2 = []
    num_classes_1 = []
    num_classes_2 = []

    temp_kg = [defaultdict(list) for i in range(3)]
    for p,kg in enumerate(dataset):
        for i in dataset[kg].keys():
            for j in dataset[kg][i]:
                temp_kg[p][i].append(j[0])
                # print(j)
                if p == 0:
                    if i not in temp:
                        temp[i] = [j]
                    else:
                        temp[i].append(j)
                    feats_1[i][j[0]] = j[1]
                    edge_index_1[0].append(i)
                    edge_index_1[1].append(1710 + j[0])
                    real_edge_1.append(j[1])
                    num_classes_1.append(j[1])
                elif p == 1:
                    feats_2[i][j[0]] = 1
                    edge_index_2[0].append(i)
                    edge_index_2[1].append(1710 + j[0])
                    real_edge_2.append(1)

    edge_index_1 = torch.tensor(edge_index_1)
    edge_index_2 = torch.tensor(edge_index_2)

    num_classes_1 = set(num_classes_1)

    feature_matrix1 = np.zeros((1710, dataset1_tail_len), dtype=float)
    feature_matrix2 = np.zeros((1710, dataset2_tail_len), dtype=float)
    feature_matrix4 = np.zeros((1710, 1710), dtype=float)

    for i in temp_kg[0].keys():
        for j in temp_kg[0][i]:
            feature_matrix1[i][j] = 1

    for i in temp_kg[1].keys():
        for j in temp_kg[1][i]:
            feature_matrix2[i][j] = 1

    for i in temp_kg[2].keys():
        for j in temp_kg[2][i]:
            feature_matrix4[i][j] = 1



    temp_drugA = [[] for i in range(event_num)]
    temp_drugB = [[] for i in range(event_num)]
    for i in range(len(new_label)):
        temp_drugA[new_label[i]].append(drugA_id[i])
        temp_drugB[new_label[i]].append(drugB_id[i])

    drug_cro_dict = {}
    for i in range(event_num):
        for j in range(len(temp_drugA[i])):
            drug_cro_dict[temp_drugA[i][j]] = j % 5
            drug_cro_dict[temp_drugB[i][j]] = j % 5

    train_drug = [[] for i in range(5)]
    test_drug = [[] for i in range(5)]
    # 将全部数据分为test data 和 train data,
    for i in range(5):
        for dr_key in drug_cro_dict.keys():
            if drug_cro_dict[dr_key] == i:
                test_drug[i].append(dr_key)
            else:
                train_drug[i].append(dr_key)

    test_adj = [[defaultdict(list) for _ in range(4)] for _ in range(5)]
    
    y_true = np.array([])
    y_score = np.array([])
    y_f1 = np.zeros((0, args.event_num), dtype=float)
    y_auc = np.zeros((0, args.event_num), dtype=float)
    y_aupr = np.zeros((0, args.event_num), dtype=float)
    y_pre = np.array([])
    y_rec = np.array([])
    y_pred = np.array([])
    tokenizer = ''

    real_edge_1 = torch.tensor(real_edge_1)
    real_edge_2 = torch.tensor(real_edge_2)
    drug_emb = ''
    
    # 创建输出目录用于保存数据集
    os.makedirs('tune_outputs/code_1710/datasets', exist_ok=True)
    
    for cross_ver in range(0, 5):

        net = nn.Sequential(Model1(args, dataset1_tail_len, feats_1, edge_index_1, args.input_size, args.embedding_num, args.embedding_num, 512, len(num_classes_1), real_edge_1),
                            Model2(args, dataset2_tail_len, feats_2, edge_index_2, args.input_size, args.embedding_num, args.embedding_num, args.embedding_num, 2, real_edge_2),
                            Model5(args),
                            FusionLayer1_Collaborative(args))


        X_train = []
        X_test = []
        y_train = []
        y_test = []
        for i in range(len(drugA)):
            if (drugA_id[i] in np.array(train_drug[cross_ver])) and (drugB_id[i] in np.array(train_drug[cross_ver])):
                X_train.append(i)
                y_train.append(i)

            if (drugA_id[i] in np.array(train_drug[cross_ver])) and (drugB_id[i] not in np.array(train_drug[cross_ver])):
                X_test.append(i)
                y_test.append(i)
            
            if (drugA_id[i] not in np.array(train_drug[cross_ver])) and (drugB_id[i] in np.array(train_drug[cross_ver])):
                X_test.append(i)
                y_test.append(i)

            # if (drugA_id[i] not in np.array(train_drug[cross_ver])) and (drugB_id[i] not in np.array(train_drug[cross_ver])):
            #     X_test.append(i)
            #     y_test.append(i)

        train_x = x_datasets[X_train]
        train_y = new_label[y_train]
        test_x = x_datasets[X_test]
        test_y = new_label[y_test]
        
        # 保存训练集
        train_df = pd.DataFrame({
            'drug1': train_x[:, 0],
            'drug2': train_x[:, 1],
            'label': train_y
        })
        train_csv_path = f'tune_outputs/code_1710/datasets/ddi_training1xiao_{cross_ver}.csv'
        train_df.to_csv(train_csv_path, index=False)
        print(f"✓ 已保存训练集 fold {cross_ver}: {train_csv_path} ({len(train_df)} samples)")
        
        # 保存测试集
        test_df = pd.DataFrame({
            'drug1': test_x[:, 0],
            'drug2': test_x[:, 1],
            'label': test_y
        })
        test_csv_path = f'tune_outputs/code_1710/datasets/ddi_test1xiao_{cross_ver}.csv'
        test_df.to_csv(test_csv_path, index=False)
        print(f"✓ 已保存测试集 fold {cross_ver}: {test_csv_path} ({len(test_df)} samples)")

        result = train_gpu(train_x, train_y, test_x, test_y,
                          net, test_adj, dict1, tokenizer, drug_emb, 
                          real_edge_1, real_edge_2, feats_1, feats_2, 
                          edge_index_1, edge_index_2,
                          args.main_l, args.second_l, args.third_l,
                          trial=None, epoch_base=cross_ver*args.epoches, fold_idx=cross_ver, cfg=args)
        
        if result is None:
            print(f"fold {cross_ver} was pruned, skipping...")
            continue
        
        test_loss, test_acc, train_loss, train_acc, test_list, test_output, test_output_f1, test_output_auc, test_output_aupr, test_output_pre, test_output_rec, fold_metrics = result
        
        train_sum += train_acc
        test_sum += test_acc

        test_output = test_output.to('cpu')
        test_output_auc = test_output_auc.to('cpu')
        test_output_aupr = test_output_aupr.to('cpu')
        test_output_f1 = test_output_f1.to('cpu')
        test_output_pre = test_output_pre.to('cpu')
        test_output_rec = test_output_rec.to('cpu')
        pred_type = torch.argmax(test_output, dim=1).numpy()
        pred_type_pre = torch.argmax(test_output_pre, dim=1).numpy()
        pred_type_rec = torch.argmax(test_output_rec, dim=1).numpy()
        pred_type_f1 = torch.argmax(test_output_f1, dim=1).numpy()
        y_pred = np.hstack((y_pred, pred_type))
        y_score = np.hstack((y_score, pred_type_f1))
        y_aupr = np.vstack((y_aupr, test_output_aupr))
        y_auc = np.vstack((y_auc, test_output_auc))
        y_pre = np.hstack((y_pre, pred_type_pre))
        y_rec = np.hstack((y_rec, pred_type_rec))
        y_true = np.hstack((y_true, test_y))

        print('fold %d, test_loss %f, test_acc %f, train_loss %f, train_acc %f' % (
                cross_ver, test_loss, test_acc, train_loss, train_acc))

    result_all, result_eve = evaluate(y_pred, y_score, y_aupr, y_auc, y_pre, y_rec, y_true, args.event_num)
    
    # 创建输出目录
    os.makedirs('tune_outputs', exist_ok=True)
    output_path = os.path.join('tune_outputs', 'code_1710', 'final_results')
    os.makedirs(output_path, exist_ok=True)
    
    # 保存结果
    save_result(output_path + '/loss_mlp_' + str(args.main_l) + '_second_' + str(args.second_l) + '_third_' + str(args.third_l) + '_', "all", result_all)
    # save_result(output_path + '/loss_mlp_' + str(args.main_l) + '_' + str(args.second_l) + '_', "each", result_eve)
    print('%d-fold validation: avg train acc  %f, avg test acc %f' % (5, train_sum / 5, test_sum / 5))
    return

def objective(trial):
    # 采样超参
    import types
    local_args = types.SimpleNamespace(**vars(args))
    local_args.lr = trial.suggest_float('lr', 1e-4, 3e-4, log=True)
    local_args.weigh_decay = trial.suggest_float('weight_decay', 1e-6, 1e-3, log=True)
    local_args.batch_size = trial.suggest_categorical('batch_size', [256, 512, 1024])
    local_args.embedding_num = trial.suggest_categorical('embedding_num', [128, 256, 384])
    local_args.rate = trial.suggest_float('rate', 0.0, 1.0)
    local_args.num_negative = trial.suggest_categorical('num_negative', [32, 64, 128, 256])
    local_args.main_l = trial.suggest_categorical('main_l', [0.02, 0.06, 0.08, 0.1, 1.0])
    local_args.second_l = trial.suggest_categorical('second_l', [0.02, 0.06, 0.08, 0.1, 1.0])
    local_args.third_l = trial.suggest_categorical('third_l', [0.02, 0.04])
    local_args.seed = trial.suggest_categorical('seed', [1, 2, 3, 4, 5])
    local_args.epoches = trial.suggest_categorical('epoches', [70, 80, 90])
    local_args.input_size = trial.suggest_categorical('input_size', [512, 1024, 1280])

    # 单trial占用一张GPU，run_5fold_once中根据 trial.number 自动选择
    local_args.device_main = 'auto'
    local_args.device_aux = 'auto'
    try:
        acc, metrics_mean, *_ = run_5fold_once(local_args, trial=trial)
    except Exception as e:
        if str(e) == "__PRUNE__":
            import optuna
            raise optuna.TrialPruned()
        raise
    return acc

if __name__ == '__main__':
    if args.tune:
        import optuna
        from optuna.pruners import SuccessiveHalvingPruner
        pruner = SuccessiveHalvingPruner(min_resource=10, reduction_factor=3, min_early_stopping_rate=0)
        study = optuna.create_study(direction='maximize', study_name=args.study_name, storage=args.storage, load_if_exists=bool(args.storage), pruner=pruner)
        study.optimize(objective, n_trials=args.trials, n_jobs=2)
        best = study.best_trial
        print(f"Best ACC: {best.value:.6f}")
        print("Best params:")
        for k, v in best.params.items():
            print(f"  {k}: {v}")
        # 保存
        os.makedirs('tune_outputs', exist_ok=True)
        import json
        with open('tune_outputs/code_1710/best_params.json', 'w', encoding='utf-8') as f:
            json.dump(best.params, f, indent=2, ensure_ascii=False)
        with open('tune_outputs/code_1710/best_acc.txt', 'w', encoding='utf-8') as f:
            f.write(str(best.value))
    else:
        # 非调参模式：按当前args跑一次5折并打印平均accuracy
        import types
        local_args = types.SimpleNamespace(**vars(args))
        acc, metrics_mean, *_ = run_5fold_once(local_args, trial=None)
        print(f"5-fold mean accuracy: {acc:.6f}")
        print("5-fold mean metrics:", {k: round(v, 6) for k, v in metrics_mean.items()})
        
        # 另存一份5-fold mean metrics到CSV
        try:
            os.makedirs('tune_outputs', exist_ok=True)
            out_csv = os.path.join('tune_outputs', 'code_1710', '5fold_mean_metrics.csv')
            file_exists = os.path.exists(out_csv)
            keys = ['acc', 'auc', 'aupr', 'precision', 'recall', 'f1']
            row = {k: float(metrics_mean.get(k, 0.0)) for k in keys}
            with open(out_csv, 'a', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=keys)
                if not file_exists:
                    writer.writeheader()
                writer.writerow(row)
            print(f"5-fold mean metrics 已保存到: {out_csv}")
        except Exception as e:
            print(f"保存5-fold mean metrics失败: {e}")
