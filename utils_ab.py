import numpy as np
import torch.nn as nn
import json
import os
import glob
import pandas as pd
import errno
from torch.utils.data import DataLoader
from dataset_ab import USPTODataset_matrix,USPTODataset_test
from dataset_ab2 import USPTODataset_matrix2,USPTODataset_mit,USPTODataset_test2,USPTODataset_test_mit, MolGraph
from dgl.data.utils import Subset
import torch
from chemprop.features import BatchMolGraph
from torch.utils.data.distributed import DistributedSampler

def param_count(model: nn.Module) -> int:
    return sum(param.numel() for param in model.parameters() if param.requires_grad)

def get_site_templates(args):
    with open('%s/site_template.json' % args.data_dir, 'r') as f:
        args.site_templates = json.load(f)
    return args


def get_configure(args):
    # with open(args.config_path, 'r') as f:
    #     config = json.load(f)
    global AtomTemplate_n, BondTemplate_n
    AtomTemplate_n = len(pd.read_csv('%s/atom_templates.csv' % args.data_dir))
    BondTemplate_n = len(pd.read_csv('%s/bond_templates.csv' % args.data_dir))
    args.AtomTemplate_n = AtomTemplate_n
    args.BondTemplate_n = BondTemplate_n

    return args


def mkdir_p(path):
    try:
        os.makedirs(path)
        print('Created directory %s'% path)
    except OSError as exc:
        if exc.errno == errno.EEXIST and os.path.isdir(path):
            print('Directory %s already exists.' % path)
        else:
            raise

def average_models(args):
    avg_model = None
    model_paths = [path for path in glob.glob('%s*.pth' % args.model_dir) if 'cycle' in path]
    print ('Averaging models...')
    model_paths = sorted(model_paths, key= lambda x: int(x.split('.pth')[0].split('cycle')[1]))
    for i, path in enumerate(model_paths):
        model = torch.load(path)
        model_weights = model['model_state_dict']
        if i == 0:
            avg_model = model_weights
        else:
            for (k, v) in avg_model.items():
                avg_model[k].mul_(i).add_(model_weights[k]).div_(i + 1)
    torch.save({'model_state_dict': avg_model}, 'models/USPTO50K_molqm_batt_Aatt_BE20260323_600_matrixs/Retro_%s_cycle.pth' % args.dataset)
    return



def make_labels(graphs, labels, masks):
    atom_labels = []
    bond_labels = []
    for g, label, m in zip(graphs, labels, masks):
        n_atoms = g[0].n_atoms
        n_bonds = g[0].n_bonds
        atom_label, bond_label = [0]*(n_atoms), [0]*n_bonds
        if m == 1:
            for l in label:
                label_type = l[0]
                label_idx = l[1]
                label_template = l[2]
                if label_type == 'a':
                    atom_label[label_idx] = label_template
                else:
                    bond_label[label_idx] = label_template
        atom_labels += atom_label
        bond_labels += bond_label
    return torch.LongTensor(atom_labels), torch.LongTensor(bond_labels)

def make_labels_mit(mols, labels, masks):
    atom_labels = []
    bond_labels = []
    a_masks = []
    b_masks = []
    for g, label, m in zip(mols, labels, masks):
        n_atoms = g[0].n_atoms
        n_bonds = g[0].n_bonds
        atom_label, bond_label = [0]*n_atoms, [0]*n_bonds
        a_mask, b_mask = [0]*n_atoms, [0]*n_bonds
        if m == 1:
            for l in label:
                label_idx = l[1]
                label_type = l[0]
                label_template = l[2]
                a_mask = [m] * n_atoms
                b_mask = [m] * n_bonds
                if label_type == 'a':
                    atom_label[label_idx] = label_template
                else:
                    bond_label[label_idx] = label_template
        atom_labels += atom_label
        bond_labels += bond_label
        a_masks += a_mask
        b_masks += b_mask
    return torch.LongTensor(atom_labels), torch.LongTensor(bond_labels),a_masks, b_masks

def flatten_list(t):
    return torch.LongTensor([item for sublist in t for item in sublist])

def load_dataloader(args):
    if args.mode == 'train':
        dataset = USPTODataset_matrix(args)

        train_set, val_set, test_set = Subset(dataset, dataset.train_ids), Subset(dataset, dataset.val_ids), Subset(dataset, dataset.test_ids)

        train_loader = DataLoader(dataset=train_set, batch_size=args.batch_size, shuffle=True,
                                  collate_fn=collate_molbatch, num_workers=args.num_workers)
        val_loader = DataLoader(dataset=val_set, batch_size=args.batch_size,
                                collate_fn=collate_molbatch, num_workers=args.num_workers)
        test_loader = DataLoader(dataset=test_set, batch_size=args.batch_size,
                                 collate_fn=collate_molbatch, num_workers=args.num_workers)
        return train_loader, val_loader, test_loader
    else:
        test_set = USPTODataset_test(args)
        test_loader = DataLoader(dataset=test_set, batch_size=args.batch_size,
                                 collate_fn=collate_molbatch_test, num_workers=args.num_workers)
        return test_loader


def load_dataloader2(args):

    if args.mode == 'train':
        dataset = USPTODataset_matrix2(args)

        train_set, val_set, test_set = Subset(dataset, dataset.train_ids), Subset(dataset, dataset.val_ids), Subset(dataset,dataset.test_ids)
        if args.use_class:
            train_loader = DataLoader(dataset=train_set, batch_size=args.batch_size, shuffle=True,
                                      collate_fn=collate_molbatch_class, num_workers=args.num_workers)
            val_loader = DataLoader(dataset=val_set, batch_size=args.batch_size,
                                    collate_fn=collate_molbatch_class, num_workers=args.num_workers)
            test_loader = DataLoader(dataset=test_set, batch_size=args.batch_size,
                                     collate_fn=collate_molbatch_class, num_workers=args.num_workers)
            return train_loader, val_loader, test_loader
        else:

            train_loader = DataLoader(dataset=train_set, batch_size=args.batch_size, shuffle=True,
                                  collate_fn=collate_molbatch2, num_workers=args.num_workers)
            val_loader = DataLoader(dataset=val_set, batch_size=args.batch_size,
                                collate_fn=collate_molbatch2, num_workers=args.num_workers)
            test_loader = DataLoader(dataset=test_set, batch_size=args.batch_size,
                                 collate_fn=collate_molbatch2, num_workers=args.num_workers)
            return train_loader, val_loader, test_loader
    else:
        test_set = USPTODataset_test2(args)
        if args.use_class:
            test_loader = DataLoader(dataset=test_set, batch_size=args.batch_size,
                                collate_fn=collate_molbatch_test_class, num_workers=args.num_workers)
        else:
            test_loader = DataLoader(dataset=test_set, batch_size=args.batch_size,
                                     collate_fn=collate_molbatch_test2, num_workers=args.num_workers)
        return test_loader


def load_dataloader_mit(args):
    if args.mode == 'train':
        dataset = USPTODataset_mit(args)

        train_set, val_set, test_set = Subset(dataset, dataset.train_ids), Subset(dataset, dataset.val_ids), Subset(dataset, dataset.test_ids)
        train_sampler = DistributedSampler(train_set)
        valid_sampler = DistributedSampler(val_set)
        test_sampler=DistributedSampler(test_set)
        if args.use_class:
            train_loader = DataLoader(dataset=train_set, batch_size=args.batch_size, shuffle=True,
                                      collate_fn=collate_molbatch2_mit, num_workers=args.num_workers)
            val_loader = DataLoader(dataset=val_set, batch_size=args.batch_size,
                                    collate_fn=collate_molbatch2_mit, num_workers=args.num_workers)
            test_loader = DataLoader(dataset=test_set, batch_size=args.batch_size,
                                     collate_fn=collate_molbatch2_mit, num_workers=args.num_workers)
            return train_loader, val_loader, test_loader
        else:
            train_loader = DataLoader(dataset=train_set, batch_size=args.batch_size, sampler=train_sampler,num_workers=args.num_workers,
                                  collate_fn=collate_molbatch2_mit)
            val_loader = DataLoader(dataset=val_set, batch_size=args.batch_size,sampler=valid_sampler,num_workers=args.num_workers,
                                collate_fn=collate_molbatch2_mit)
            test_loader = DataLoader(dataset=test_set, batch_size=args.batch_size,sampler=test_sampler,num_workers=args.num_workers,
                                 collate_fn=collate_molbatch2_mit)
            return train_loader, val_loader, test_loader
    else:
        test_set = USPTODataset_test_mit(args)
        if args.use_class:
            test_loader = DataLoader(dataset=test_set, batch_size=args.batch_size,
                                     collate_fn=collate_molbatch_test2_mit, num_workers=args.num_workers)
        else:
            test_loader = DataLoader(dataset=test_set, batch_size=args.batch_size,
                                    collate_fn=collate_molbatch_test2_mit, num_workers=args.num_workers)
        return test_loader



def collate_molbatch(data):
    smiles, graphs, labels, masks,matrix,qm_a,qm_b = map(list, zip(*data))
    atom_labels, bond_labels = make_labels(graphs, labels, masks)
    batch_graph = [BatchMolGraph([g[0] for g in graphs])]
    adj=[]
    dis=[]
    clb=[]
    for mat in matrix:
        adj.append(mat[0])
        dis.append(mat[1])
        clb.append(mat[2])

    return smiles, batch_graph,adj,dis,clb,(qm_a,qm_b), atom_labels, bond_labels

def collate_molbatch2(data):
    smiles,graphs, labels, masks,matrixs,qm_a,qm_b, BE_matrix = map(list, zip(*data))
    # atom_labels, bond_labels = make_labels(graphs, labels, masks)
    atom_labels, bond_labels, a_mask, b_mask = make_labels_mit(graphs, labels, masks)
    # batch_graph = mols
    batch_graph = [BatchMolGraph([g[0] for g in graphs])]
    # qma=[]
    # qmb=[]
    # for i, mqm in enumerate(mol_qm):
    #     acn=qm_a[i].size()[0]
    #     bcn = qm_b[i].size()[0]
    #     tm1=torch.FloatTensor(mqm).unsqueeze(0).repeat(acn,1)
    #     tm2 = torch.FloatTensor(mqm).unsqueeze(0).repeat(bcn, 1)
    #     # qm_a[i]=torch.concat((qm_a[i],tm1),dim=1)
    #     # qm_b[i] =torch.concat((qm_b[i],tm2),dim=1)
    #     qma.append(tm1)
    #     qmb.append(tm2)
    def z_score_normalize(matrix):
        """
        Z-score 标准化，使均值为0，标准差为1
        :param matrix: 输入矩阵（numpy.array）
        :return: 标准化后的矩阵
        """
        mean = np.mean(matrix)
        std = np.std(matrix)
        if std == 0:  # 避免分母为0
            return np.zeros_like(matrix)
        normalized = (matrix - mean) / std
        return normalized
    adj_matrix=[]
    dis_matrix=[]
    clb_matrix=[]
    for i, mat in enumerate(matrixs):
        adj_matrix.append(mat[0])
        dis_matrix.append(z_score_normalize(mat[1]))
        clb_matrix.append(z_score_normalize(mat[2]))
    qm_a = torch.cat(qm_a, dim=0)
    qm_b = torch.cat(qm_b, dim=0)
    return smiles, batch_graph,adj_matrix,dis_matrix,clb_matrix,(qm_a,qm_b), atom_labels, bond_labels, BE_matrix, (a_mask, b_mask)

def collate_molbatch2_mit(data):
    smiles,graphs, labels, masks,matrixs,qm_a,qm_b, BE_matrix = map(list, zip(*data))
    # atom_labels, bond_labels = make_labels(graphs, labels, masks)
    atom_labels, bond_labels, a_mask, b_mask = make_labels_mit(graphs, labels, masks)
    # batch_graph = mols
    batch_graph = [BatchMolGraph([g[0] for g in graphs])]
    # qma=[]
    # qmb=[]
    # for i, mqm in enumerate(mol_qm):
    #     acn=qm_a[i].size()[0]
    #     bcn = qm_b[i].size()[0]
    #     tm1=torch.FloatTensor(mqm).unsqueeze(0).repeat(acn,1)
    #     tm2 = torch.FloatTensor(mqm).unsqueeze(0).repeat(bcn, 1)
    #     # qm_a[i]=torch.concat((qm_a[i],tm1),dim=1)
    #     # qm_b[i] =torch.concat((qm_b[i],tm2),dim=1)
    #     qma.append(tm1)
    #     qmb.append(tm2)
    # def z_score_normalize(matrix):
    #     """
    #     Z-score 标准化，使均值为0，标准差为1
    #     :param matrix: 输入矩阵（numpy.array）
    #     :return: 标准化后的矩阵
    #     """
    #     mean = np.mean(matrix)
    #     std = np.std(matrix)
    #     if std == 0:  # 避免分母为0
    #         return np.zeros_like(matrix)
    #     normalized = (matrix - mean) / std
    #     return normalized
    # adj_matrix=[]
    # dis_matrix=[]
    # clb_matrix=[]
    # for i, mat in enumerate(matrixs):
    #     adj_matrix.append(mat[0])
    #     dis_matrix.append(z_score_normalize(mat[1]))
    #     clb_matrix.append(z_score_normalize(mat[2]))
    qm_a = torch.cat(qm_a, dim=0)
    qm_b = torch.cat(qm_b, dim=0)
    return smiles, batch_graph,None,None,None,(qm_a,qm_b), atom_labels, bond_labels, BE_matrix, (a_mask, b_mask)


def collate_molbatch_class(data):
    smiles, graphs, labels, masks,matrixs,qm_a,qm_b,classes, BE_matrix = map(list, zip(*data))
    atom_labels, bond_labels, a_mask, b_mask = make_labels_mit(graphs, labels, masks)
    batch_graph = [BatchMolGraph([g[0] for g in graphs])]
    tm_a=[]
    tm_b=[]
    def z_score_normalize(matrix):
        """
        Z-score 标准化，使均值为0，标准差为1
        :param matrix: 输入矩阵（numpy.array）
        :return: 标准化后的矩阵
        """
        mean = np.mean(matrix)
        std = np.std(matrix)
        if std == 0:  # 避免分母为0
            return np.zeros_like(matrix)
        normalized = (matrix - mean) / std
        return normalized
    adj_matrix=[]
    dis_matrix=[]
    clb_matrix=[]
    for i, mat in enumerate(matrixs):
        adj_matrix.append(mat[0])
        dis_matrix.append(z_score_normalize(mat[1]))
        clb_matrix.append(z_score_normalize(mat[2]))
    for i, mqm in enumerate(classes):
        acn=qm_a[i].size()[0]
        bcn = qm_b[i].size()[0]
        tm1=torch.FloatTensor([mqm]).unsqueeze(0).repeat(acn,1)
        tm2 = torch.FloatTensor([mqm]).unsqueeze(0).repeat(bcn, 1)
        # tm_a.append(tm1)
        # tm_b.append(tm2)
        qm_a[i]=torch.concat((qm_a[i],tm1),dim=1)
        qm_b[i] =torch.concat((qm_b[i],tm2),dim=1)
    qm_a = torch.cat(qm_a, dim=0)
    qm_b = torch.cat(qm_b, dim=0)
    return smiles, batch_graph,adj_matrix,dis_matrix,clb_matrix,(qm_a,qm_b), atom_labels, bond_labels, BE_matrix, (a_mask, b_mask)

def collate_molbatch_test(data):
    smiles, graphs, rxns,labels = map(list, zip(*data))

    batch_graph = [BatchMolGraph([g[0] for g in graphs])]
    return smiles, batch_graph, rxns,labels


def collate_molbatch_test_class(data):
    qm_a: object
    smiles, graphs, rxns,labels, matrixs, qm_a,qm_b, classes, BE_matrix = map(list, zip(*data))

    batch_graph = [BatchMolGraph([g[0] for g in graphs])]
    tm_a = []
    tm_b = []
    def z_score_normalize(matrix):
        """
        Z-score 标准化，使均值为0，标准差为1
        :param matrix: 输入矩阵（numpy.array）
        :return: 标准化后的矩阵
        """
        mean = np.mean(matrix)
        std = np.std(matrix)
        if std == 0:  # 避免分母为0
            return np.zeros_like(matrix)
        normalized = (matrix - mean) / std
        return normalized

    adj_matrix = []
    dis_matrix = []
    clb_matrix = []
    for i, mat in enumerate(matrixs):
        adj_matrix.append(mat[0])
        dis_matrix.append(z_score_normalize(mat[1]))
        clb_matrix.append(z_score_normalize(mat[2]))
    for i, mqm in enumerate(classes):
        acn = graphs[i][0].n_atoms
        bcn = graphs[i][0].n_bonds
        tm1 = torch.FloatTensor([mqm]).unsqueeze(0).repeat(acn, 1)
        tm2 = torch.FloatTensor([mqm]).unsqueeze(0).repeat(bcn, 1)
        tm_a.append(tm1)
        tm_b.append(tm2)
        qm_a[i] = torch.concat((qm_a[i], tm1), dim=1)
        qm_b[i] = torch.concat((qm_b[i], tm2), dim=1)
    qm_a = torch.cat(qm_a, dim=0)
    qm_b = torch.cat(qm_b, dim=0)
    return smiles, batch_graph, labels,adj_matrix,dis_matrix,clb_matrix, (qm_a,qm_b), BE_matrix


#new new_25/11/10
def collate_molbatch_test2(data):
    # smiles, graphs, labels,_ , qm_a,qm_b = map(list, zip(*data))
    smiles, graphs,_ , labels, matrixs,  qm_a, qm_b, BE_matrix= map(list, zip(*data))

    batch_graph = [BatchMolGraph([g[0] for g in graphs])]
    tm_a = []
    tm_b = []
    adj_matrix = []
    dis_matrix = []
    clb_matrix = []

    def z_score_normalize(matrix):
        """
        Z-score 标准化，使均值为0，标准差为1
        :param matrix: 输入矩阵（numpy.array）
        :return: 标准化后的矩阵
        """
        mean = np.mean(matrix)
        std = np.std(matrix)
        if std == 0:  # 避免分母为0
            return np.zeros_like(matrix)
        normalized = (matrix - mean) / std
        return normalized

    adj_matrix = []
    dis_matrix = []
    clb_matrix = []
    for i, mat in enumerate(matrixs):
        adj_matrix.append(mat[0])
        dis_matrix.append(z_score_normalize(mat[1]))
        clb_matrix.append(z_score_normalize(mat[2]))
    qm_a = torch.cat(qm_a, dim=0)
    qm_b = torch.cat(qm_b, dim=0)
    return smiles, batch_graph, labels,adj_matrix,dis_matrix,clb_matrix,(qm_a,qm_b), BE_matrix

def collate_molbatch_test2_mit(data):
    # smiles, graphs, labels,_ , qm_a,qm_b = map(list, zip(*data))
    smiles, graphs,_ , labels, matrixs,  qm_a, qm_b, BE_matrix= map(list, zip(*data))

    batch_graph = [BatchMolGraph([g[0] for g in graphs])]
    # tm_a = []
    # tm_b = []
    # adj_matrix = []
    # dis_matrix = []
    # clb_matrix = []

    # def z_score_normalize(matrix):
    #     #     """
    #     #     Z-score 标准化，使均值为0，标准差为1
    #     #     :param matrix: 输入矩阵（numpy.array）
    #     #     :return: 标准化后的矩阵
    #     #     """
    #     #     mean = np.mean(matrix)
    #     #     std = np.std(matrix)
    #     #     if std == 0:  # 避免分母为0
    #     #         return np.zeros_like(matrix)
    #     #     normalized = (matrix - mean) / std
    #     #     return normalized
    #     #
    #     # adj_matrix = []
    #     # dis_matrix = []
    #     # clb_matrix = []
    #     # for i, mat in enumerate(matrixs):
    #     #     adj_matrix.append(mat[0])
    #     #     dis_matrix.append(z_score_normalize(mat[1]))
    #     #     clb_matrix.append(z_score_normalize(mat[2]))
    qm_a = torch.cat(qm_a, dim=0)
    qm_b = torch.cat(qm_b, dim=0)
    return smiles, batch_graph, labels, None, None, None, (qm_a, qm_b), BE_matrix