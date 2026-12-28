import os, time
import numpy as np

from rdkit import Chem

import torch
import torch.nn as nn
import dgl
import pickle
from collections import defaultdict
import pandas as pd
# from utils import predict

def get_id_template(a, class_n):
    class_n = class_n # no template
    edit_idx = a//class_n
    template = a%class_n
    return (edit_idx, template)

def output2edit(out, top_num):
    class_n = out.size(-1)
    readout = out.cpu().detach().numpy()
    readout = readout.reshape(-1)
    output_rank = np.flip(np.argsort(readout))
    output_rank = [r for r in output_rank if get_id_template(r, class_n)[1] != 0][:top_num]
    
    selected_edit = [get_id_template(a, class_n) for a in output_rank]
    selected_proba = [readout[a] for a in output_rank]
     
    return selected_edit, selected_proba


def output2edit_mit(out, top_num):
    class_n = out.shape[1]
    readout = out
    readout = readout.reshape(-1)
    output_rank = np.flip(np.argsort(readout))
    output_rank = [r for r in output_rank if get_id_template(r, class_n)[1] != 0][:top_num]

    selected_edit = [get_id_template(a, class_n) for a in output_rank]
    selected_proba = [readout[a] for a in output_rank]

    return selected_edit, selected_proba
    
def combined_edit(atom_out, bond_out, top_num):
    edit_id_a, edit_proba_a = output2edit(atom_out, top_num)
    edit_id_b, edit_proba_b = output2edit(bond_out, top_num)
    edit_id_c = edit_id_a + edit_id_b
    edit_type_c = ['a'] * top_num + ['b'] * top_num
    edit_proba_c = edit_proba_a + edit_proba_b
    edit_rank_c = np.flip(np.argsort(edit_proba_c))[:top_num]
    edit_type_c = [edit_type_c[r] for r in edit_rank_c]
    edit_id_c = [edit_id_c[r] for r in edit_rank_c]
    edit_proba_c = [edit_proba_c[r] for r in edit_rank_c]
    
    return edit_type_c, edit_id_c, edit_proba_c
    
def get_bg_partition(bg):
    sg = bg.remove_self_loop()
    gs = dgl.unbatch(sg)
    nodes_sep = [0]
    edges_sep = [0]
    for g in gs:
        nodes_sep.append(nodes_sep[-1] + g.num_nodes())
        edges_sep.append(edges_sep[-1] + g.num_edges())
    return gs, nodes_sep[1:], edges_sep[1:]

def get_bg_scope(bg):
    sg = bg.remove_self_loop()
    gs = dgl.unbatch(sg)
    nodes_sep = []
    st=0
    for g in gs:
        nodes_sep.append((st , g.num_nodes()))
        st+=g.num_nodes()

    return nodes_sep


def get_edit_smarts_retro(smiles):
    mol = Chem.MolFromSmiles(smiles)
    A = [a.GetSymbol() for a in mol.GetAtoms()]
    B = []
    for bond in mol.GetBonds():
        bond_smart = bond.GetSmarts()
        if bond_smart == '':
            if bond.GetIsAromatic():
                bond_smart = '@'
            else:
                bond_smart = '-'
        u, v = bond.GetBeginAtom().GetIdx(), bond.GetEndAtom().GetIdx()
        B += ['%s%s%s' % (A[u], bond_smart, A[v]), '%s%s%s' % (A[v], bond_smart, A[u])]
    return A, B

def mask_prediction(smiles, atom_logits, bond_logits, site_templates):
    atom_smarts, bond_smarts = get_edit_smarts_retro(smiles)
    atom_mask, bond_mask = torch.zeros_like(atom_logits), torch.zeros_like(bond_logits)
    for i, smarts in enumerate(atom_smarts):
        if smarts in site_templates:
            atom_mask[i][site_templates[smarts]] = 1
    for i, smarts in enumerate(bond_smarts):
        if smarts in site_templates:
            bond_mask[i][site_templates[smarts]] = 1
    return atom_logits*atom_mask, bond_logits*bond_mask



    
def write_edits(args, model, test_loader):
    model.eval()
    with open(args.result_path, 'w') as f:
        f.write('Test_id\tProduct\t%s\n' % '\t'.join(['Prediction %s' % (i+1) for i in range(args.top_num)]))
        with torch.no_grad():
            for batch_id, data in enumerate(test_loader):
                smiles_list, bg, labels,batch_adj,batch_dis,batch_clb, qms, BE_matrix= data
                BE_matrix = [torch.tensor(t, dtype=torch.float32).to(args.device) for t in BE_matrix]
                batch_adj = [torch.tensor(t, dtype=torch.float32).to(args.device) for t in batch_adj]
                batch_dis = [torch.tensor(t, dtype=torch.float32).to(args.device) for t in batch_dis]
                batch_clb = [torch.tensor(t, dtype=torch.float32).to(args.device) for t in batch_clb]

                batch_atom_logits, batch_bond_logits = model(bg, qms, batch_adj, batch_dis, batch_clb)

                batch_atom_logits = nn.Softmax(dim = 1)(batch_atom_logits)
                batch_bond_logits = nn.Softmax(dim = 1)(batch_bond_logits)
                nodes_sep = bg[0].a_scope
                edges_sep = bg[0].b_scope
                start_node = 0
                start_edge = 0
                print('\rWriting test molecule batch %s/%s' % (batch_id, len(test_loader)), end='', flush=True)
                for single_id in range(len(nodes_sep)):
                    smiles = smiles_list[single_id]
                    test_id = (batch_id * args.batch_size) + single_id
                    atom_logits = batch_atom_logits[start_node:start_node + nodes_sep[single_id][1], :]
                    bond_logits = batch_bond_logits[start_edge:start_edge + edges_sep[single_id][1], :]
                    atom_logits, bond_logits = mask_prediction(smiles, atom_logits, bond_logits, args.site_templates)
                    pred_types, pred_sites, pred_scores = combined_edit(atom_logits, bond_logits, args.top_num)
                    f.write('%s\t%s\t%s\n' % (test_id, smiles, '\t'.join(['(%s, %s, %s, %.3f)' % (pred_types[i], pred_sites[i][0], pred_sites[i][1], pred_scores[i]) for i in range(args.top_num)])))
                    start_node += nodes_sep[single_id][1]
                    start_edge += edges_sep[single_id][1]
    print ()
    return





def write_edits2(args, model, test_loader):
    model.eval()
    moleculars = []
    classes = []
    with open(args.result_path, 'w') as f:
        f.write('Test_id\tProduct\t%s\n' % '\t'.join(['Prediction %s' % (i+1) for i in range(args.top_num)]))
        with torch.no_grad():
            for batch_id, data in enumerate(test_loader):
                smiles_list, bg, rxns,labels = data
                batch_atom_logits, batch_bond_logits,batch_atom_feats,batch_bond_feats = model(bg)

                batch_atom_logits = nn.Softmax(dim = 1)(batch_atom_logits)
                batch_bond_logits = nn.Softmax(dim = 1)(batch_bond_logits)
                nodes_sep = bg[0].a_scope
                edges_sep = bg[0].b_scope
                start_node = 0
                start_edge = 0
                print('\rWriting test molecule batch %s/%s' % (batch_id, len(test_loader)), end='', flush=True)
                for single_id in range(len(nodes_sep)):
                    smiles = smiles_list[single_id]
                    test_id = (batch_id * args.batch_size) + single_id
                    atom_feats = batch_atom_feats[start_node:start_node + nodes_sep[single_id][1]].cpu().numpy()
                    bond_feats = batch_bond_feats[start_edge:start_edge + edges_sep[single_id][1]].cpu().numpy()
                    atom_logits = batch_atom_logits[start_node:start_node + nodes_sep[single_id][1], :].cpu().numpy()
                    bond_logits = batch_bond_logits[start_edge:start_edge + edges_sep[single_id][1], :].cpu().numpy()
                    lab = labels[single_id]
                    if lab == []:
                        continue
                    prob=[]
                    for km in lab:
                        ab, site, cls = km
                        if ab =='a':
                            prob.append(atom_logits[site][cls])
                        else:
                            prob.append(bond_logits[site][cls])
                    print(prob)
                    idk=max(prob)
                    if idk <0.2:
                        continue
                    ab, site, cls = lab[0]
                    if ab == 'a':
                        fp = atom_feats[site]
                        moleculars.append(fp)
                        classes.append(ab + str(cls))
                    else:
                        fp = bond_feats[site]
                        moleculars.append(fp)
                        classes.append(ab + str(cls))
                    start_node += nodes_sep[single_id][1]
                    start_edge += edges_sep[single_id][1]
    moleculars = np.array(moleculars)
    feats_dict = {'mol_feats': moleculars, 'mol_cls': classes}
    file = open('./data/test_feats2.pkl', 'wb')
    pickle.dump(feats_dict, file)
    print()
    return


def write_edits_mit(args, model, test_loader):
    model.eval()
    with open(args.result_path, 'w') as f:
        f.write('Test_id\tProduct\t%s\n' % '\t'.join(['Prediction %s' % (i+1) for i in range(args.top_num)]))
        with torch.no_grad():
            for batch_id, data in enumerate(test_loader):
                # smiles_list, bg, labels,qms = data
                smiles_list, bg, labels, batch_adj, batch_dis, batch_clb, qms, BE_matrix = data
                batch_atom_logits, batch_bond_logits = model(bg,qms, batch_adj,batch_dis,batch_clb)

                batch_atom_logits = nn.Softmax(dim = 1)(batch_atom_logits)
                batch_bond_logits = nn.Softmax(dim = 1)(batch_bond_logits)
                nodes_sep = bg[0].a_scope
                edges_sep = bg[0].b_scope
                start_node = 0
                start_edge = 0
                print('\rWriting test molecule batch %s/%s' % (batch_id, len(test_loader)), end='', flush=True)
                for single_id in range(len(nodes_sep)):
                    smiles = smiles_list[single_id]
                    test_id = (batch_id * args.batch_size) + single_id
                    atom_logits = batch_atom_logits[start_node:start_node + nodes_sep[single_id][1], :]
                    bond_logits = batch_bond_logits[start_edge:start_edge + edges_sep[single_id][1], :]
                    atom_logits, bond_logits = mask_prediction(smiles, atom_logits, bond_logits, args.site_templates)
                    pred_types, pred_sites, pred_scores = combined_edit(atom_logits, bond_logits, args.top_num)
                    f.write('%s\t%s\t%s\n' % (test_id, smiles, '\t'.join(['(%s, %s, %s, %.3f)' % (pred_types[i], pred_sites[i][0], pred_sites[i][1], pred_scores[i]) for i in range(args.top_num)])))
                    start_node += nodes_sep[single_id][1]
                    start_edge += edges_sep[single_id][1]
    print ()
    return

