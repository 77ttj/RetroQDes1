import numpy as np

from rdkit import Chem
from collections import defaultdict
import pandas as pd
import torch
import torch.nn as nn
from chemprop.models.model import MoleculeModel
from argparse import ArgumentParser
from LocalTemplate.template_decoder import *
from utils_ab import *
import pickle
from qmdesc import ReactivityDescriptorHandler
from tqdm import tqdm
from qm_scaler import *
from rdkit.Chem import Draw
from rdkit.Chem import rdChemReactions


def get_qmdesc(sets,smiles,normalize=True,in_train=False):
    if os.path.exists('./data/%s_qmdesc.pickle' % sets):
        with open('./data/%s_qmdesc.pickle' % sets, 'rb') as file:
            df = pickle.load(file)
    else:
        handler = ReactivityDescriptorHandler()
        results=[]
        for smi in tqdm(smiles):
            results.append(handler.predict(smi))
        df = pd.DataFrame(results)
        invalid = check_chemprop_out(df)
        # FIXME remove invalid molecules from reaction dataset
        print(invalid)

        # df.to_pickle('./data/%s_qmdesc.pickle' % sets)

    if not normalize:
        return df

    if in_train:
        df, scalers = min_max_normalize(df)
        pickle.dump(scalers, open('./data/scalers.pkl', 'wb'))
    else:
        scalers = pickle.load(open('./data/scalers.pkl', 'rb'))
        df, _ = min_max_normalize(df, scalers=scalers)

    # df.to_pickle('../data/%s_qmdesc_norm.pkl' % sets)
    return df


def get_id_template(a, class_n):
    class_n = class_n  # no template
    edit_idx = a // class_n
    template = a % class_n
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

#2024/12/19 new
def get_k_predictions(input_pred):
    atom_templates = pd.read_csv('./data/USPTO_50K/atom_templates.csv')
    bond_templates = pd.read_csv('./data/USPTO_50K/bond_templates.csv' )
    template_infos = pd.read_csv('./data/USPTO_50K/template_infos.csv')
    raw_prediction = input_pred
    all_prediction = defaultdict(list)
    class_prediction = []
    args={}
    args['atom_templates'] = {atom_templates['Class'][i]: atom_templates['Template'][i] for i in
                              atom_templates.index}
    args['bond_templates'] = {bond_templates['Class'][i]: bond_templates['Template'][i] for i in
                              bond_templates.index}
    args['template_infos'] = {template_infos['Template'][i]: {'edit_site': eval(template_infos['edit_site'][i]),
                                                              'change_H': eval(template_infos['change_H'][i]),
                                                              'change_C': eval(template_infos['change_C'][i]),
                                                              'change_S': eval(template_infos['change_S'][i])} for i in
                              template_infos.index}
    product = raw_prediction[0]
    predictions = raw_prediction[1:]
    for prediction in predictions:
        mol, pred_site, template, template_info, score = read_prediction(product, prediction,
                                                                         args['atom_templates'],
                                                                         args['bond_templates'],
                                                                         args['template_infos'], raw=True)
        local_template = '>>'.join(['(%s)' % smarts for smarts in template.split('_')[0].split('>>')])
        # decoded_smiles = decode_localtemplate(mol, pred_site, local_template, template_info)
        try:
            decoded_smiles = decode_localtemplate(mol, pred_site, local_template, template_info)
            if decoded_smiles == None or str((decoded_smiles, score)) in all_prediction:
                continue
        except Exception as e:
            print (e)
            continue
        if '.' in decoded_smiles:
            str_list = sorted(decoded_smiles.strip().split('.'))
            mols=[]
            for smi in str_list:
                mol =Chem.MolFromSmiles(smi)
                mols.append(mol)
            if None in mols:
                print('valid smiles:', str_list)
                continue
            all_prediction['.'.join(str_list)].append((score,local_template))
        else:
            mol=Chem.MolFromSmiles(decoded_smiles)
            if mol:
                all_prediction[decoded_smiles].append((score, local_template))
            else:
                print('valid smiles:',decoded_smiles)


        if len(all_prediction) >= 50:
            break
    return all_prediction

def merge(reactant_d):
    ret = []
    for reactant, l in reactant_d.items():
        ss, ts = zip(*l)
        ret.append((reactant, sum(ss), list(ts)[0]))
    reactants, scores, templates = zip(*sorted(ret,key=lambda item : item[1], reverse=True))
    return list(reactants), list(scores), list(templates)


def write_one_edits(args, model, smi_data):
    model.eval()

    with torch.no_grad():

        bg, qms = smi_data
        smiles=bg[0][0]
        batch_atom_logits, batch_bond_logits = model(bg,qms)

        batch_atom_logits = nn.Softmax(dim = 1)(batch_atom_logits)
        batch_bond_logits = nn.Softmax(dim = 1)(batch_bond_logits)

        atom_logits = batch_atom_logits
        bond_logits = batch_bond_logits
        atom_logits, bond_logits = mask_prediction(smiles, atom_logits, bond_logits, args.site_templates)
        pred_types, pred_sites, pred_scores = combined_edit(atom_logits, bond_logits, args.top_num)
        raw_predictions=[smiles]+[(pred_types[i], pred_sites[i][0], pred_sites[i][1], round(pred_scores[i],3)) for i in range(args.top_num)]
    results=get_k_predictions(raw_predictions)
    reactants, scores, templates = merge(results)
    # print (reactants)
    # print(templates)
    return reactants,templates



def inputs(inp_smi):
    parser = ArgumentParser('LocalRetro training arguements')
    parser.add_argument('-g', '--gpu', default='cuda:2', help='GPU device to use')
    parser.add_argument('-d', '--dataset', default='USPTO_50K', help='Dataset to use')
    parser.add_argument('-c', '--config', default='default_config.json', help='Configuration of model')
    parser.add_argument('-b', '--batch-size', type=int, default=16, help='Batch size of dataloader')
    parser.add_argument('-nw', '--num-workers', type=int, default=8, help='Number of processes for data loading')
    parser.add_argument('-k', '--top_num', default=100, help='Num. of predictions to write')
    parser.add_argument('-pe', '--print-every', type=int, default=20,
                        help='Print the training progress every X mini-batches')
    parser.add_argument('--use_class', type=bool, default=False,
                        help='Print the training progress every X mini-batches')
    parser.add_argument('--hidden_size', type=int, default=900, help='Print the training progress every X mini-batches')
    parser.add_argument('--node_out_feats', type=int, default=600,
                        help='Print the training progress every X mini-batches')
    parser.add_argument('--num_heads', type=int, default=6, help='Print the training progress every X mini-batches')
    parser.add_argument('--activation', default='ReLU')
    parser.add_argument('--depth', type=int, default=6, help='Print the training progress every X mini-batches')
    parser.add_argument('--bias', type=bool, default=False)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--featurizer', type=bool, default=False,
                        help='Print the training progress every X mini-batches')
    parser.add_argument('--atom_attention', type=bool, default=False)
    parser.add_argument('--bond_attention', type=bool, default=True)
    parser.add_argument('--bond_fast_attention', type=bool, default=False)
    parser.add_argument('--no_features_scaling', type=bool, default=True)
    parser.add_argument('--f_scale', type=float, default=0.45, help='The scale of matrices added the attention weight')
    parser.add_argument('--overwrite_default_atom_features', type=bool, default=False)
    parser.add_argument('--overwrite_default_bond_features', type=bool, default=False)
    parser.add_argument('--use_input_features', type=bool, default=True)
    parser.add_argument('--number_of_molecules', type=int, default=1)
    parser.add_argument('--mpn_shared', type=bool, default=False)
    parser.add_argument('--atom_messages', type=bool, default=False)
    parser.add_argument('--undirected', type=bool, default=False)
    parser.add_argument('--distance', type=bool, default=False)
    parser.add_argument('--adjacency', type=bool, default=False)
    parser.add_argument('--coulomb', type=bool, default=False)
    parser.add_argument('--normalize_matrices', type=bool, default=True)

    args = parser.parse_args()
    args.mode = 'test'
    args.device = torch.device(args.gpu) if torch.cuda.is_available() else torch.device('cpu')

    # model_name = 'Retro_model_cycle9.pth'
    # args.model_path = './models/USPTOMIT_molqm_tb/%s' % model_name
    model_name = 'RetroModel_29.pth'
    args.model_path = './models/USPTO50k_molqm_batt/%s' % model_name

    args.data_dir = './data/%s' % args.dataset
    args = get_configure(args)
    args = get_site_templates(args)
    model = MoleculeModel(args)
    model = model.to(args.device)
    # model.load_state_dict(torch.load(args.model_path, map_location=args.device)['model_state_dict'])
    model.load_state_dict(torch.load(args.model_path, map_location=args.device))
    smiles = [[inp_smi]]
    qmdesc = get_qmdesc('pred', smiles[0], in_train=False)
    mol = Chem.MolFromSmiles(smiles[0][0])
    num_atoms = mol.GetNumAtoms()

    num_bonds = mol.GetNumBonds()
    qm_series = qmdesc.iloc[0]
    partial_charge = torch.FloatTensor(qm_series['partial_charge'].reshape(-1, 1))[:num_atoms, :]
    fukui_elec = torch.FloatTensor(qm_series['fukui_elec'].reshape(-1, 1))[:num_atoms, :]
    fukui_neu = torch.FloatTensor(qm_series['fukui_neu'].reshape(-1, 1))[:num_atoms, :]
    nmr = torch.FloatTensor(qm_series['NMR'].reshape(-1, 1))[:num_atoms, :]
    bond_distance = qm_series['distance_matrix']  # 44,44
    bond_order = qm_series['bond_order']
    dist = np.zeros((num_bonds * 2, 1), dtype=float)
    bond_od = np.zeros((num_bonds * 2, 1), dtype=float)

    for i in range(num_bonds):
        bond = mol.GetBondWithIdx(i)
        u = bond.GetBeginAtomIdx()
        v = bond.GetEndAtomIdx()
        dist[2 * i, :] = bond_distance[u, v]
        dist[2 * i + 1, :] = bond_distance[u, v]
        bond_od[2 * i, :] = bond_order[u, v]
        bond_od[2 * i + 1, :] = bond_order[u, v]
    x_node = torch.cat((partial_charge, fukui_elec, fukui_neu, nmr), dim=1)  # num_atoms,4
    qm_atom = x_node
    qm_bond = torch.cat((torch.FloatTensor(dist), torch.FloatTensor(bond_od)), dim=1)
    smiles_data = (smiles, (qm_atom, qm_bond))
    reactants,templates=write_one_edits(args, model, smiles_data)
    reactions = []
    for sm in reactants:
        mol = Chem.MolFromSmiles(sm)
        Chem.Kekulize(mol)
        smi = Chem.MolToSmiles(mol, kekuleSmiles=True)
        react = inp_smi + '>>' + smi
        reactions.append(react)
    return reactions

def draw_reactions(reaction):
    rxn = rdChemReactions.ReactionFromSmarts(reaction,useSmiles=True)
    img=Draw.ReactionToImage(rxn,subImgSize=(800, 400))
    # img.show()
    mkdir_p('./results')
    img.save('./results/reaction_Lpa1-2.png')

if __name__ == '__main__':
    reactions = inputs('CCC[C@@H](CN)[C@H](CC1=CC=C(CCN(CCOC2=CC=C(C[C@H](C(=O)O)[C@H]3CCN(C(=O)OCC4=CC=CC=C4)C3)C=C2)CC2=CC=C(C[C@H](C(=O)OC(C)(C)C)[C@H]3CCNC3)C=C2)C=C1)C(=O)O')
    print(reactions)
    draw_reactions(reactions[9])