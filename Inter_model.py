import pandas as pd
import numpy as np
import os
import torch
from rdkit import Chem
import dgl
from torch import nn
from utils_ab import *
from qm_scaler import *
from qmdesc import ReactivityDescriptorHandler
import pickle
from tqdm import tqdm
from dgllife.utils import smiles_to_bigraph
from LocalTemplate.template_decoder import *
from get_edit import *

torch.manual_seed(123)
torch.cuda.manual_seed(123)

def get_qmdesc(sets,smiles,normalize=True,in_train=True):
    # if os.path.exists('../data/%s_qmdesc.pickle' % sets):
    #     with open('../data/%s_qmdesc.pickle' % sets, 'rb') as file:
    #         df = pickle.load(file)
    # else:
    handler = ReactivityDescriptorHandler()
    results=[]
    for smi in smiles:
        results.append(handler.predict(smi))
    df = pd.DataFrame(results)
    invalid = check_chemprop_out(df)
    # FIXME remove invalid molecules from reaction dataset
    # print(invalid)

    if not normalize:
        return df

    if in_train:
        df, scalers = min_max_normalize(df)
        pickle.dump(scalers, open('./onestep/data/scalers.pkl', 'wb'))
    else:
        scalers = pickle.load(open('./onestep/data/train_scalers.pkl', 'rb'))
        df, _ = min_max_normalize(df, scalers=scalers)

    # df.to_pickle('../data/%s_qmdesc_norm.pickle' % sets)
    return df



def merge(reactant_d):
    ret = []
    for reactant, l in reactant_d.items():
        ss, ts = zip(*l)
        ret.append((reactant, sum(ss), list(ts)[0]))
    reactants, scores, templates = zip(*sorted(ret,key=lambda item : item[1], reverse=True))
    return list(reactants), list(scores), list(templates)



class Template_Model(object):
    def __init__(self,args):
        super(Template_Model, self).__init__()

        args = init_featurizer(args)
        args = get_site_templates(args)
        atom_templates = pd.read_csv('./onestep/data/%s/atom_templates.csv' % args['dataset'])
        bond_templates = pd.read_csv('./onestep/data/%s/bond_templates.csv' % args['dataset'])
        template_infos = pd.read_csv('./onestep/data/%s/template_infos.csv' % args['dataset'])
        class_test = './onestep/data/%s/class_test.csv' % args['dataset']
        if os.path.exists(class_test):
            args['rxn_class_given'] = True
            args['templates_class'] = pd.read_csv('./data/%s/template_rxnclass.csv' % args['dataset'])
            args['test_rxn_class'] = pd.read_csv(class_test)['class']
        else:
            args['rxn_class_given'] = False
        args['atom_templates'] = {atom_templates['Class'][i]: atom_templates['Template'][i] for i in
                                  atom_templates.index}
        args['bond_templates'] = {bond_templates['Class'][i]: bond_templates['Template'][i] for i in
                                  bond_templates.index}
        args['template_infos'] = {template_infos['Template'][i]: {'edit_site': eval(template_infos['edit_site'][i]),
                                                                  'change_H': eval(template_infos['change_H'][i]),
                                                                  'change_C': eval(template_infos['change_C'][i]),
                                                                  'change_S': eval(template_infos['change_S'][i])} for i in template_infos.index}
        self.args=args

        self.model = load_model(args)

        self.device = args['device']


    def run(self,x,topk=50):


        smiles_list = [x]


        bg,qms=self.load_data(smiles_list)
        batch_atom_logits, batch_bond_logits, _ = self.model(bg, qms)
        sg = bg.remove_self_loop()

        batch_atom_logits = nn.Softmax(dim=1)(batch_atom_logits)
        batch_bond_logits = nn.Softmax(dim=1)(batch_bond_logits)
        graphs, nodes_sep, edges_sep = get_bg_partition(bg)
        start_node = 0
        start_edge = 0
        raw_predictions = {}
        for single_id, (graph, end_node, end_edge) in enumerate(zip(graphs, nodes_sep, edges_sep)):
            smiles = smiles_list[single_id]
            test_id = single_id
            atom_logits = batch_atom_logits[start_node:end_node]
            bond_logits = batch_bond_logits[start_edge:end_edge]
            atom_logits, bond_logits = mask_prediction(smiles, atom_logits, bond_logits, self.args['site_templates'])
            pred_types, pred_sites, pred_scores = combined_edit(graph, atom_logits, bond_logits, self.args['top_num'])
            start_node = end_node
            start_edge = end_edge
            raw_predictions[int(test_id)] = [smiles] + [
                (pred_types[i], pred_sites[i][0], pred_sites[i][1], round(pred_scores[i], 4)) for i in
                range(topk)]
        # multi_processing
        result_dict = {}
        # with multiprocessing.Pool(processes=10) as pool:
        #     tasks = range(len(raw_predictions))
        #     for result in tqdm(pool.imap_unordered(partial_func, tasks), total=len(tasks),
        #                        desc='Decoding LocalRetro predictions'):
        #         result_dict[result[0]] = result[1]

        results=[]
        for i in range(len(smiles_list)):
            result = self.get_k_predictions(raw_predictions[i])
            results.append(result)
        if len(results[0])==0:
            return None
        reactants, scores, templates = merge(results[0])

        total = sum(scores)
        scores = [s / total for s in scores]
        scores = [elem if not pd.isnull(elem) else None for elem in scores]
        if None in scores:
            return None
        return {'reactants': reactants,
                'scores': scores,
                'template': templates}

    def load_data(self,smiles):
        qmdesc = get_qmdesc('test', smiles, in_train=False)
        graphs = []
        qm_atom = []
        qm_bond = []
        smiles_to_graph = partial(smiles_to_bigraph, add_self_loop=True)
        for i, smi in enumerate(smiles):
            g = smiles_to_graph(smi, node_featurizer=self.args['node_featurizer'],
                                edge_featurizer=self.args['edge_featurizer'], canonical_atom_order=False)

            mol = Chem.MolFromSmiles(smi)
            num_atoms = mol.GetNumAtoms()
            num_bonds = mol.GetNumBonds()
            qm_series = qmdesc.iloc[i]
            partial_charge = torch.FloatTensor(qm_series['partial_charge'].reshape(-1, 1))[:num_atoms, :]
            fukui_elec = torch.FloatTensor(qm_series['fukui_elec'].reshape(-1, 1))[:num_atoms, :]
            fukui_neu = torch.FloatTensor(qm_series['fukui_neu'].reshape(-1, 1))[:num_atoms, :]
            nmr = torch.FloatTensor(qm_series['NMR'].reshape(-1, 1))[:num_atoms, :]
            bond_distance = qm_series['distance_matrix']  # 44,44
            dist = np.zeros((num_bonds * 2, 1), dtype=float)
            for i in range(num_bonds):
                bond = mol.GetBondWithIdx(i)
                u = bond.GetBeginAtomIdx()
                v = bond.GetEndAtomIdx()
                dist[2 * i, :] = bond_distance[u, v]
                dist[2 * i + 1, :] = bond_distance[u, v]
            x_node = torch.cat((partial_charge, fukui_elec, fukui_neu, nmr), dim=1)  # num_atoms,4
            qm_atom.append(x_node)
            qm_bond.append(torch.FloatTensor(dist))
            graphs.append(g)

        qm_bond = torch.cat(qm_bond, dim=0)
        qnodes = torch.cat(qm_atom, dim=0)
        bg = dgl.batch(graphs)
        bg.set_n_initializer(dgl.init.zero_initializer)
        bg.set_e_initializer(dgl.init.zero_initializer)
        qms = (qnodes, qm_bond)

        return bg,qms

    def get_k_predictions(self,input_pred):
        raw_prediction = input_pred
        all_prediction = defaultdict(list)
        class_prediction = []
        product = raw_prediction[0]
        predictions = raw_prediction[1:]
        for prediction in predictions:
            mol, pred_site, template, template_info, score = read_prediction(product, prediction,
                                                                             self.args['atom_templates'],
                                                                             self.args['bond_templates'],
                                                                             self.args['template_infos'], raw=True)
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


            if len(all_prediction) >= self.args['top_k']:
                break
        return all_prediction