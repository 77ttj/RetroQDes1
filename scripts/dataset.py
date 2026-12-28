import os
import pandas as pd
import numpy as np
from rdkit import Chem
from rdkit.Chem.BRICS import FindBRICSBonds, BreakBRICSBonds
from rdkit.Chem import ChemicalFeatures
from rdkit.Chem import MACCSkeys
from rdkit import RDConfig
from rdkit import RDLogger
import torch
from tqdm import tqdm
from rdkit.Chem import AllChem
import sklearn
import dgl.backend as F
from dgl.data.utils import save_graphs, load_graphs
import dgl

from qmdesc import ReactivityDescriptorHandler

from tqdm import tqdm

from dataset_ab import BOND_FDIM

fdefName = os.path.join(RDConfig.RDDataDir,'BaseFeatures.fdef')
factory = ChemicalFeatures.BuildFeatureFactory(fdefName)
import pickle
from multiprocessing import Pool
from qm_scaler import *



def maccskeys_emb(mol):
    return list(MACCSkeys.GenMACCSKeys(mol))

def pharm_property_types_feats(mol,factory=factory):
    types = [i.split('.')[1] for i in factory.GetFeatureDefs().keys()]
    feats = [i.GetType() for i in factory.GetFeaturesForMol(mol)]
    result = [0] * len(types)
    for i in range(len(types)):
        if types[i] in list(set(feats)):
            result[i] = 1
    return result


def onek_encoding_unk(value, choices):
    encoding = [0] * (len(choices) + 1)
    index = choices.index(value) if value in choices else -1
    encoding[index] = 1

    return encoding
def bond_features(bond: Chem.rdchem.Bond):
    if bond is None:
        fbond = [1] + [0] * (BOND_FDIM - 1)
    else:
        bt = bond.GetBondType()
        fbond = [
            0,  # bond is not None
            bt == Chem.rdchem.BondType.SINGLE,
            bt == Chem.rdchem.BondType.DOUBLE,
            bt == Chem.rdchem.BondType.TRIPLE,
            bt == Chem.rdchem.BondType.AROMATIC,
            (bond.GetIsConjugated() if bt is not None else 0),
            (bond.IsInRing() if bt is not None else 0)
        ]
        fbond += onek_encoding_unk(int(bond.GetStereo()), list(range(6)))

    return fbond

def GetBricsBonds(mol):
    brics_bonds = list()
    brics_bonds_rules = list()
    bonds_tmp = FindBRICSBonds(mol)
    bonds = [sorted(b[0]) for b in bonds_tmp]

    for bond in mol.GetBonds():
        a1 = bond.GetBeginAtom().GetIdx()
        a2 = bond.GetEndAtom().GetIdx()
        aa = [a1, a2]
        if mol.GetAtomWithIdx(a1).IsInRing() and not mol.GetAtomWithIdx(a2).IsInRing():
            if sorted(aa) not in bonds:
                bonds.append(aa)


        if mol.GetAtomWithIdx(a2).IsInRing() and not mol.GetAtomWithIdx(a1).IsInRing():
            if sorted(aa) not in bonds:
                bonds.append(aa)

    for item in bonds:  # item[0] is bond, item[1] is brics type
        brics_bonds.append([int(item[0]), int(item[1])])
        brics_bonds_rules.append([[int(item[0]), int(item[1])], bond_features(mol.GetBondBetweenAtoms(int(item[0]), int(item[1])))])
        brics_bonds.append([int(item[1]), int(item[0])])
        brics_bonds_rules.append([[int(item[1]), int(item[0])], bond_features(mol.GetBondBetweenAtoms(int(item[0]), int(item[1])))])

    result = []
    for bond in mol.GetBonds():
        beginatom = bond.GetBeginAtomIdx()
        endatom = bond.GetEndAtomIdx()
        if [beginatom, endatom] in brics_bonds:
            result.append([bond.GetIdx(), beginatom, endatom])

    return result, brics_bonds_rules


def GetFragmentFeats(mol):
    break_bonds = [mol.GetBondBetweenAtoms(i[0][0], i[0][1]).GetIdx() for i in FindBRICSBonds(mol)]

    for bond in mol.GetBonds():
        a1 = bond.GetBeginAtom().GetIdx()
        a2 = bond.GetEndAtom().GetIdx()
        bond_id=bond.GetIdx()
        if mol.GetAtomWithIdx(a1).IsInRing() and not mol.GetAtomWithIdx(a2).IsInRing():
            if bond_id not in break_bonds:
                break_bonds.append(bond_id)

        if mol.GetAtomWithIdx(a2).IsInRing() and not mol.GetAtomWithIdx(a1).IsInRing():
            if bond_id not in break_bonds:
                break_bonds.append(bond_id)

    if break_bonds == []:
        tmp = mol
    else:
        tmp = Chem.FragmentOnBonds(mol, break_bonds, addDummies=False)
    frags_idx_lst = Chem.GetMolFrags(tmp)
    result_ap = {}
    result_p = {}
    pharm_id = 0
    for frag_idx in frags_idx_lst:
        for atom_id in frag_idx:
            result_ap[atom_id] = pharm_id
        try:
            mol_pharm = Chem.MolFromSmiles(Chem.MolFragmentToSmiles(mol, frag_idx))
            emb_0 = maccskeys_emb(mol_pharm)
            emb_1 = pharm_property_types_feats(mol_pharm)
        except Exception:
            emb_0 = [0 for i in range(167)]
            emb_1 = [0 for i in range(27)]

        result_p[pharm_id] = emb_0 + emb_1

        pharm_id += 1
    return result_ap, result_p



def canonicalize_rxn(rxn):
    canonicalized_smiles = []
    r, p = rxn.split('>>')
    for s in [r, p]:
        mol = Chem.MolFromSmiles(s)
        [atom.SetAtomMapNum(0) for atom in mol.GetAtoms()]
        canonicalized_smiles.append(Chem.MolToSmiles(mol))
    return '>>'.join(canonicalized_smiles)

def pharm_graph(smi,add_self_loop=False):
    mol=Chem.MolFromSmiles(smi)
    result_ap, result_p = GetFragmentFeats(mol)
    reac_idx, bbr = GetBricsBonds(mol)
    graph = dgl.DGLGraph()
    f_pharm = []
    for k, v in result_p.items():
        f_pharm.append(v)
    graph.add_nodes(len(f_pharm))
    src_list = []
    dst_list = []
    bond_idx=[]
    for r in reac_idx:
        begin = r[1]
        end = r[2]
        bond_idx.extend([2*r[0],2*r[0]+1])
        src_list.extend([result_ap[begin],result_ap[end]])
        dst_list.extend([result_ap[end], result_ap[begin]])
    if add_self_loop:
        nodes = graph.nodes().tolist()
        src_list.extend(nodes)
        dst_list.extend(nodes)
    graph.add_edges(torch.LongTensor(src_list), torch.LongTensor(dst_list))
    graph.ndata['h'] = torch.FloatTensor(f_pharm)

    f_reac = []
    src, dst = graph.edges()
    for idx in range(graph.num_edges()):
        p0_g = src[idx].item()
        p1_g = dst[idx].item()
        for i in bbr:
            p0 = result_ap[i[0][0]]
            p1 = result_ap[i[0][1]]
            if p0_g == p0 and p1_g == p1:
                f_reac.append(i[1])
    graph.edata['e']=torch.FloatTensor(f_reac)


    atom_mask=[result_ap[i] for i in range(mol.GetNumAtoms())]
    return graph,atom_mask,bond_idx

def get_location_atom(smi):
    mol = Chem.MolFromSmiles(smi)
    result_ap, result_p = GetFragmentFeats(mol)
    reac_idx, bbr = GetBricsBonds(mol)
    bond_idx = [r[0] for r in reac_idx]
    atom_mask = [result_ap[i] for i in range(mol.GetNumAtoms())]
    return (atom_mask,bond_idx)


def get_dist(mol, atomid1, atomid2, clb=False):
    position1 = np.array(mol.GetAtomPosition(atomid1))
    position2 = np.array(mol.GetAtomPosition(atomid2))
    if clb:
        distance = np.sqrt(np.sum((position1 - position2) ** 2))
    else:
        distance = np.linalg.norm(position1 - position2)
    return distance

def Molmatrix(smi):
    mol = Chem.MolFromSmiles(smi)
    n_atoms = mol.GetNumAtoms()
    # generate atomic matrices
    adj = np.zeros((n_atoms, n_atoms))  # Adjacency matrix
    clb = np.zeros((n_atoms, n_atoms))  # Coulomb matrix
    dis = np.zeros((n_atoms, n_atoms))  # Distance matrix

    try:
        AllChem.EmbedMolecule(mol)
        molh = Chem.AddHs(mol)
        conformer = molh.GetConformer(-1)

        for a1 in range(n_atoms):
            for a2 in range(n_atoms):
                # Distance Matrix
                dis[a1, a2] = get_dist(conformer, a1, a2)

                # Coulomb Matrix
                zi = mol.GetAtomWithIdx(a1).GetAtomicNum()
                zj = mol.GetAtomWithIdx(a2).GetAtomicNum()
                if a1 == a2:
                    clb[a1, a2] = 0.5 * zi ** 2.4
                else:
                    conf_dist = get_dist(
                        conformer, a1, a2, clb=True)
                    if conf_dist == 0:
                        clb[a1, a2] == 0
                    else:
                        clb[a1, a2] = zi * zj / conf_dist

                # Adjacency Matrix
                bond = mol.GetBondBetweenAtoms(a1, a2)
                if bond is None:
                    adj[a1, a2] = 0
                else:
                    adj[a1, a2] = 1

    except (ValueError, AttributeError, ZeroDivisionError):
        for a1 in range(n_atoms):
            for a2 in range(n_atoms):
                # Distance Matrix

                dis[a1, a2] = 0

                # Coulomb Matrix

                clb[a1, a2] = 0

                # Adjacency Matrix

                bond = mol.GetBondBetweenAtoms(a1, a2)
                if bond is None:
                    adj[a1, a2] = 0
                else:
                    adj[a1, a2] = 1


    return (adj,dis,clb)




def get_qmdesc(sets,smiles,normalize=True,in_train=True):
    if os.path.exists('../data/USPTO_MIT/%s_qmdesc.pickle' % sets):
        with open('../data/USPTO_MIT/%s_qmdesc.pickle' % sets, 'rb') as file:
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

        df.to_pickle('../data/USPTO_MIT/%s_qmdesc.pickle' % sets)

    if not normalize:
        return df

    if in_train:
        df, scalers = min_max_normalize(df)
        pickle.dump(scalers, open('../data/USPTO_MIT/scalers.pkl', 'wb'))
    else:
        scalers = pickle.load(open('../data/USPTO_MIT/scalers.pkl', 'rb'))
        df, _ = min_max_normalize(df, scalers=scalers)

    df.to_pickle('../data/USPTO_MIT/%s_qmdesc_norm.pkl' % sets)
    return df


# 将QM加入到分子图属性进行学习  ：分子图和qm图
class Dataset_Double_QM(object):
    def __init__(self, args, smiles_to_graph, node_featurizer, edge_featurizer, load=True, log_every=1000):
        df = pd.read_csv('%s/labeled_data.csv' % args['data_dir'])
        self.train_ids = df.index[df['Split'] == 'train'].values
        self.val_ids = df.index[df['Split'] == 'val'].values
        self.test_ids = df.index[df['Split'] == 'test'].values
        self.smiles = df['Products'].tolist()
        self.masks = df['Mask'].tolist()
        self.labels = [eval(t) for t in df['Labels']]

        self.cache_file_path1 = '../data/saved_graphs/%s_atom_dglgraph.bin' % args['dataset']
        self.cache_file_path2 = '../data/saved_graphs/%s_qm_dglgraphfmg.bin' % args['dataset']

        self._pre_process(smiles_to_graph, node_featurizer, edge_featurizer, load, log_every)

    def _pre_process(self, smiles_to_graph, node_featurizer, edge_featurizer, load, log_every):
        if os.path.exists(self.cache_file_path2) and load:
            print('Loading previously saved dgl graphs...')
            self.graphs1, label_dict = load_graphs(self.cache_file_path1)
            self.graphs2, label_dict = load_graphs(self.cache_file_path2)



            with open('../data/qm_desc.pkl', 'rb') as file1:
                self.qm_atom, self.qm_bond = pickle.load(file1)

        else:
            print('Processing dgl graphs from scratch...')
            if os.path.exists('../data/train_qmdescmmmm.pickle'):
                with open('../data/train_qmdescmmmmm.pickle', 'rb') as file:
                    self.qmdesc = pickle.load(file)

            else:
                self.qmdesc = get_qmdesc('train', self.smiles)
            self.graphs1 = []
            self.graphs2 = []
            self.pharm_graphs = []
            self.atom_bond = []
            self.qm_atom = []
            self.qm_bond = []
            with open('../data/data_scaler_bde.pkl', 'rb') as file:
                bde_atom, bde_bond = pickle.load(file)

            for i, s in enumerate(self.smiles):
                if (i + 1) % log_every == 0:
                    print('\rProcessing molecule %d/%d' % (i + 1, len(self.smiles)), end='', flush=True)

                g = smiles_to_graph(s, node_featurizer=node_featurizer,
                                    edge_featurizer=edge_featurizer, canonical_atom_order=False)

                mol = Chem.MolFromSmiles(s)
                num_atoms = mol.GetNumAtoms()
                num_bonds = mol.GetNumBonds()
                qm_series = self.qmdesc.iloc[i]
                partial_charge = torch.FloatTensor(qm_series['partial_charge'].reshape(-1, 1))[:num_atoms, :]
                fukui_elec = torch.FloatTensor(qm_series['fukui_elec'].reshape(-1, 1))[:num_atoms, :]
                fukui_neu = torch.FloatTensor(qm_series['fukui_neu'].reshape(-1, 1))[:num_atoms, :]
                nmr = torch.FloatTensor(qm_series['NMR'].reshape(-1, 1))[:num_atoms, :]
                bond_distance = qm_series['distance_matrix']  # 44,44
                bond_order=qm_series['bond_order']
                dist = np.zeros((num_bonds * 2, 1), dtype=np.float)
                bond_od = np.zeros((num_bonds * 2, 1), dtype=np.float)

                for a in range(num_bonds):
                    bond = mol.GetBondWithIdx(a)
                    u = bond.GetBeginAtomIdx()
                    v = bond.GetEndAtomIdx()
                    dist[2 * a, :] = bond_distance[u, v]
                    dist[2 * a + 1, :] = bond_distance[u, v]
                    bond_od[2*a,:]=bond_order[u, v]
                    bond_od[2 * a + 1, :]=bond_order[u,v]
                x_node = torch.cat((partial_charge, fukui_elec, fukui_neu, nmr), dim=1)  # num_atoms,4

                self.qm_atom.append(x_node)
                self.qm_bond.append(torch.cat((torch.FloatTensor(dist),torch.FloatTensor(bond_od)),dim=1))

            with open('../data/qm_desc2.pkl', 'wb') as file1:
                pickle.dump((self.qm_atom, self.qm_bond), file1)
            # save_graphs(self.cache_file_path1, self.graphs1)
            save_graphs(self.cache_file_path2, self.graphs2)

    def __getitem__(self, item):

        return self.smiles[item], self.graphs1[item], self.graphs2[item], self.labels[item], self.masks[item]

    def __len__(self):
        return len(self.smiles)





class Dataset_Double_QM_test(object):
    def __init__(self, args, smiles_to_graph, node_featurizer, edge_featurizer, load=True, log_every=1000):
        df = pd.read_csv('../data/%s/canonicalized_test.csv' % args['dataset'])
        self.rxns = df['reactants>reagents>production'].tolist()
        self.rxns = [canonicalize_rxn(rxn) for rxn in self.rxns]
        self.smiles = [rxn.split('>>')[-1] for rxn in self.rxns]
        self.cache_file_path1 = '../data/saved_graphs/%s_atom_test_dglgraph.bin' % args['dataset']
        self.cache_file_path2 = '../data/saved_graphs/%s_qm_test_dglgraph.bin' % args['dataset']


        self._pre_process(smiles_to_graph, node_featurizer, edge_featurizer, load, log_every)

    def _pre_process(self, smiles_to_graph, node_featurizer, edge_featurizer, load, log_every):
        if os.path.exists(self.cache_file_path2) and load:
            print('Loading previously saved test dgl graphs...')
            self.graphs2, label_dict = load_graphs(self.cache_file_path2)
            self.graphs1, label_dict = load_graphs(self.cache_file_path1)

            with open('../data/data_scaler_test_bde.pkl', 'rb') as file:
                self.bde_atom , self.bde_bond=pickle.load(file)

            with open('../data/test_qm_desc.pkl', 'rb') as file1:
                self.qm_atom,self.qm_bond=pickle.load(file1)
        else:
            print('Processing test dgl graphs from scratch...')
            if os.path.exists('../data/test_qmdesc_norm.pkl'):
                with open('../data/test_qmdesc_norm.pkl', 'rb') as file:
                    qmdesc = pickle.load(file)
            else:
                qmdesc = get_qmdesc('test', self.smiles, in_train=False)
            self.graphs1 = []
            self.graphs2 = []
            self.pharm_graphs = []
            self.atom_bond = []
            self.qm_atom = []
            self.qm_bond = []
            for i, s in enumerate(self.smiles):
                if (i + 1) % log_every == 0:
                    print('Processing molecule %d/%d' % (i+1, len(self.smiles)))
                g = smiles_to_graph(s, node_featurizer=node_featurizer,
                                    edge_featurizer=edge_featurizer, canonical_atom_order=False)

                mol = Chem.MolFromSmiles(s)
                num_atoms = mol.GetNumAtoms()
                num_bonds = mol.GetNumBonds()
                qm_series = qmdesc.iloc[i]
                partial_charge = torch.FloatTensor(qm_series['partial_charge'].reshape(-1, 1))[:num_atoms, :]
                fukui_elec = torch.FloatTensor(qm_series['fukui_elec'].reshape(-1, 1))[:num_atoms, :]
                fukui_neu = torch.FloatTensor(qm_series['fukui_neu'].reshape(-1, 1))[:num_atoms, :]
                nmr = torch.FloatTensor(qm_series['NMR'].reshape(-1, 1))[:num_atoms, :]
                bond_distance = qm_series['distance_matrix']  # 44,44
                dist = np.zeros((num_bonds * 2, 1), dtype=np.float)
                for i in range(num_bonds):
                    bond = mol.GetBondWithIdx(i)
                    u = bond.GetBeginAtomIdx()
                    v = bond.GetEndAtomIdx()
                    dist[2 * i, :] = bond_distance[u, v]
                    dist[2 * i + 1, :] = bond_distance[u, v]
                x_node = torch.cat((partial_charge, fukui_elec, fukui_neu, nmr), dim=1)  # num_atoms,4
                self.qm_atom.append(x_node)
                self.qm_bond.append(torch.FloatTensor(dist))


                self.graphs1.append(g)
                self.graphs2.append(g2)
            save_graphs(self.cache_file_path1, self.graphs1)
            save_graphs(self.cache_file_path2, self.graphs2)

    def __getitem__(self, item):

        return self.smiles[item], self.graphs1[item], self.graphs2[item],self.rxns[item]

    def __len__(self):
        return len(self.smiles)






class USPTODataset(object):
    def __init__(self, args, smiles_to_graph, node_featurizer, edge_featurizer, load=True, log_every=1000):
        df = pd.read_csv('%s/labeled_data.csv' % args['data_dir'])
        self.train_ids = df.index[df['Split'] == 'train'].values
        self.val_ids = df.index[df['Split'] == 'val'].values
        self.test_ids = df.index[df['Split'] == 'test'].values
        self.smiles = df['Products'].tolist()
        self.masks = df['Mask'].tolist()
        self.labels = [eval(t) for t in df['Labels']]
        self.cache_file_path = '../data/saved_graphs/%s_dglgraph.bin' % args['dataset']
        self._pre_process(smiles_to_graph, node_featurizer, edge_featurizer, load, log_every)

    def _pre_process(self, smiles_to_graph, node_featurizer, edge_featurizer, load, log_every):
        if os.path.exists(self.cache_file_path) and load:
            print('Loading previously saved dgl graphs...')
            self.graphs, label_dict = load_graphs(self.cache_file_path)
        else:
            print('Processing dgl graphs from scratch...')
            self.graphs = []
            for i, s in enumerate(self.smiles):
                if (i + 1) % log_every == 0:
                    print('\rProcessing molecule %d/%d' % (i+1, len(self.smiles)), end='', flush=True)

                self.graphs.append(smiles_to_graph(s, node_featurizer=node_featurizer,
                                                   edge_featurizer=edge_featurizer, canonical_atom_order=False))

            print ()
            save_graphs(self.cache_file_path, self.graphs)

    def __getitem__(self, item):
        return self.smiles[item], self.graphs[item], self.labels[item], self.masks[item]

    def __len__(self):
            return len(self.smiles)


class USPTOTestDataset(object):
    def __init__(self, args, smiles_to_graph, node_featurizer, edge_featurizer, load=True, log_every=1000):
        df = pd.read_csv('../data/%s/canonicalized_test.csv' % args['dataset'])
        self.rxns = df['reactants>reagents>production'].tolist()
        self.rxns = [canonicalize_rxn(rxn) for rxn in self.rxns]
        self.smiles = [rxn.split('>>')[-1] for rxn in self.rxns]
        self.cache_file_path = '../data/saved_graphs/%s_test_dglgraph.bin' % args['dataset']
        self._pre_process(smiles_to_graph, node_featurizer, edge_featurizer, load, log_every)

    def _pre_process(self, smiles_to_graph, node_featurizer, edge_featurizer, load, log_every):
        if os.path.exists(self.cache_file_path) and load:
            print('Loading previously saved test dgl graphs...')
            self.graphs, label_dict = load_graphs(self.cache_file_path)
        else:
            print('Processing test dgl graphs from scratch...')
            self.graphs = []
            for i, s in enumerate(self.smiles):
                if (i + 1) % log_every == 0:
                    print('Processing molecule %d/%d' % (i+1, len(self.smiles)))
                self.graphs.append(smiles_to_graph(s, node_featurizer=node_featurizer,
                                                   edge_featurizer=edge_featurizer, canonical_atom_order=False))
            save_graphs(self.cache_file_path, self.graphs)

    def __getitem__(self, item):
        return self.smiles[item], self.graphs[item], self.rxns[item]

    def __len__(self):
        return len(self.smiles)


#2024/5/7 加入量子力学描述符信息
class USPTO_PharmDataset_QM(object):
    def __init__(self, args, smiles_to_graph, node_featurizer, edge_featurizer, load=True, log_every=1000):
        df = pd.read_csv('%s/labeled_data.csv' % args['data_dir'])
        self.train_ids = df.index[df['Split'] == 'train'].values
        self.val_ids = df.index[df['Split'] == 'val'].values
        self.test_ids = df.index[df['Split'] == 'test'].values
        self.smiles = df['Products'].tolist()
        self.masks = df['Mask'].tolist()
        self.labels = [eval(t) for t in df['Labels']]
        if os.path.exists('../data/train_qmdesc_norm.pkl'):
            with open('../data/train_qmdesc_norm.pkl', 'rb') as file:
                self.qmdesc = pickle.load(file)

        else:
            self.qmdesc=get_qmdesc('train',self.smiles)
        self.cache_file_path1 = '../data/saved_graphs/%s_atom_qmdesc_graph.bin' % args['dataset']
        self.cache_file_path2 = '../data/saved_graphs/%s_pharm_dglgraph.bin' % args['dataset']

        self._pre_process(smiles_to_graph, node_featurizer, edge_featurizer, load, log_every)

    def _pre_process(self, smiles_to_graph, node_featurizer, edge_featurizer, load, log_every):
        if os.path.exists(self.cache_file_path1) and load:
            print('Loading previously saved dgl graphs...')
            self.graphs, label_dict = load_graphs(self.cache_file_path1)
            self.pharm_graphs, label_dict = load_graphs(self.cache_file_path2)
            with open('../data/atom_array.pkl', 'rb') as file:
                self.atom_bond = pickle.load(file)
        else:
            print('Processing dgl graphs from scratch...')
            self.graphs = []
            self.pharm_graphs=[]
            self.atom_bond=[]
            for i, s in enumerate(self.smiles):
                if (i + 1) % log_every == 0:
                    print('\rProcessing molecule %d/%d' % (i+1, len(self.smiles)), end='', flush=True)

                g = smiles_to_graph(s, node_featurizer=node_featurizer,
                                    edge_featurizer=edge_featurizer, canonical_atom_order=False)
                mol = Chem.MolFromSmiles(s)
                num_atoms = mol.GetNumAtoms()
                num_bonds = mol.GetNumBonds()
                qm_series=self.qmdesc.iloc[i]
                partial_charge = torch.FloatTensor(qm_series['partial_charge'].reshape(-1, 1))[:num_atoms,:]
                fukui_elec = torch.FloatTensor(qm_series['fukui_elec'].reshape(-1, 1))[:num_atoms,:]
                fukui_neu = torch.FloatTensor(qm_series['fukui_neu'].reshape(-1, 1))[:num_atoms,:]
                nmr = torch.FloatTensor(qm_series['NMR'].reshape(-1, 1)) [:num_atoms,:]
                bond_distance=qm_series['distance_matrix'] #44,44
                x_node=g.ndata.pop('h')#22,80
                x_edge=g.edata.pop('e') #68,13
                dist = np.zeros((num_bonds*2+num_atoms,1), dtype=np.float)
                x_node=torch.cat((x_node,partial_charge,fukui_elec,fukui_neu,nmr),dim=1)  #22，84
                for i in range(num_bonds):
                    bond = mol.GetBondWithIdx(i)
                    u = bond.GetBeginAtomIdx()
                    v = bond.GetEndAtomIdx()
                    dist[2*i,:]=bond_distance[u,v]
                    dist[2*i+1,:]=bond_distance[u,v]


                x_edge2=torch.cat((x_edge,torch.FloatTensor(dist)),dim=1)

                g.edata['e'] = x_edge2  #68,14
                g.ndata['h']=x_node  #22，84
                pharm_g, atom_mask, bond_idx = pharm_graph(s)
                self.graphs.append(g)
                self.pharm_graphs.append(pharm_g)
                self.atom_bond.append((atom_mask,bond_idx))

            print ()
            with open('../data/atom_array.pkl', 'wb') as file:
                pickle.dump(self.atom_bond, file)
            save_graphs(self.cache_file_path1, self.graphs)
            save_graphs(self.cache_file_path2, self.pharm_graphs)

    def __getitem__(self, item):
        return self.smiles[item], self.graphs[item], self.pharm_graphs[item],self.labels[item], self.masks[item],self.atom_bond[item]

    def __len__(self):
        return len(self.smiles)

class USPTO_TestPharmDataset_QM(object):
    def __init__(self, args, smiles_to_graph, node_featurizer, edge_featurizer, load=True, log_every=1000):
        df = pd.read_csv('../data/%s/canonicalized_test.csv' % args['dataset'])
        self.rxns = df['reactants>reagents>production'].tolist()
        self.rxns = [canonicalize_rxn(rxn) for rxn in self.rxns]
        self.smiles = [rxn.split('>>')[-1] for rxn in self.rxns]
        self.cache_file_path1 = '../data/saved_graphs/%s_atom_test_qmdesc_graph.bin' % args['dataset']
        self.cache_file_path2 = '../data/saved_graphs/%s_pharm_test_dglgraph.bin' % args['dataset']
        if os.path.exists('../data/test_qmdesc_norm.pkl'):
            with open('../data/test_qmdesc_norm.pkl', 'rb') as file:
                self.qmdesc = pickle.load(file)
        else:
            self.qmdesc=get_qmdesc('test',self.smiles,in_train=False)
        self._pre_process(smiles_to_graph, node_featurizer, edge_featurizer, load, log_every)

    def _pre_process(self, smiles_to_graph, node_featurizer, edge_featurizer, load, log_every):
        if os.path.exists(self.cache_file_path1) and load:
            print('Loading previously saved test dgl graphs...')
            self.graphs, label_dict = load_graphs(self.cache_file_path1)
            self.pharm_graphs, label_dict = load_graphs(self.cache_file_path2)
            with open('../data/test_atom_array.pkl', 'rb') as file:
                self.atom_bond = pickle.load(file)
        else:
            print('Processing test dgl graphs from scratch...')
            self.graphs = []
            self.pharm_graphs = []
            self.atom_bond = []
            for i, s in enumerate(self.smiles):
                if (i + 1) % log_every == 0:
                    print('Processing molecule %d/%d' % (i+1, len(self.smiles)))
                g = smiles_to_graph(s, node_featurizer=node_featurizer,
                                    edge_featurizer=edge_featurizer, canonical_atom_order=False)

                pharm_g, atom_mask, bond_idx = pharm_graph(s)
                self.graphs.append(g)
                self.pharm_graphs.append(pharm_g)
                self.atom_bond.append((atom_mask, bond_idx))
            with open('../data/test_atom_array.pkl', 'wb') as file:
                pickle.dump(self.atom_bond, file)
            save_graphs(self.cache_file_path1, self.graphs)
            save_graphs(self.cache_file_path2, self.pharm_graphs)

    def __getitem__(self, item):
        return self.smiles[item], self.graphs[item], self.pharm_graphs[item],self.atom_bond[item],self.rxns[item]

    def __len__(self):
        return len(self.smiles)


#将量子力学描述符单独保存，便于拼接在模型学习的隐藏特征中
class USPTO_PharmDataset_QM2(object):
    def __init__(self, args, smiles_to_graph, node_featurizer, edge_featurizer, load=True, log_every=1000):
        df = pd.read_csv('%s/labeled_data.csv' % args['data_dir'])
        self.train_ids = df.index[df['Split'] == 'train'].values
        self.val_ids = df.index[df['Split'] == 'val'].values
        self.test_ids = df.index[df['Split'] == 'test'].values
        self.smiles = df['Products'].tolist()
        self.masks = df['Mask'].tolist()
        self.labels = [eval(t) for t in df['Labels']]

        self.cache_file_path1 = '../data/saved_graphs/%s_atom_dglgraph.bin' % args['dataset']
        self.cache_file_path2 = '../data/saved_graphs/%s_pharm_dglgraph.bin' % args['dataset']

        self._pre_process(smiles_to_graph, node_featurizer, edge_featurizer, load, log_every)

    def _pre_process(self, smiles_to_graph, node_featurizer, edge_featurizer, load, log_every):
        if os.path.exists(self.cache_file_path1) and load:
            print('Loading previously saved dgl graphs...')
            self.graphs, label_dict = load_graphs(self.cache_file_path1)
            self.pharm_graphs, label_dict = load_graphs(self.cache_file_path2)
            with open('../data/atom_array.pkl', 'rb') as file:
                self.atom_bond = pickle.load(file)

            with open('../data/qm_desc.pkl', 'rb') as file1:
                self.qm_atom,self.qm_bond=pickle.load(file1)

        else:
            print('Processing dgl graphs from scratch...')
            if os.path.exists('../data/train_qmdesc_norm.pkl'):
                with open('../data/train_qmdesc_norm.pkl', 'rb') as file:
                    qmdesc = pickle.load(file)

            else:
                qmdesc = get_qmdesc('train', self.smiles)
            self.graphs = []
            self.pharm_graphs=[]
            self.atom_bond=[]
            self.qm_atom=[]
            self.qm_bond=[]

            for i, s in enumerate(self.smiles):
                if (i + 1) % log_every == 0:
                    print('\rProcessing molecule %d/%d' % (i+1, len(self.smiles)), end='', flush=True)

                g = smiles_to_graph(s, node_featurizer=node_featurizer,
                                    edge_featurizer=edge_featurizer, canonical_atom_order=False)

                mol = Chem.MolFromSmiles(s)
                num_atoms = mol.GetNumAtoms()
                num_bonds = mol.GetNumBonds()
                qm_series = self.qmdesc.iloc[i]
                partial_charge = torch.FloatTensor(qm_series['partial_charge'].reshape(-1, 1))[:num_atoms, :]
                fukui_elec = torch.FloatTensor(qm_series['fukui_elec'].reshape(-1, 1))[:num_atoms, :]
                fukui_neu = torch.FloatTensor(qm_series['fukui_neu'].reshape(-1, 1))[:num_atoms, :]
                nmr = torch.FloatTensor(qm_series['NMR'].reshape(-1, 1))[:num_atoms, :]
                bond_distance = qm_series['distance_matrix']  # 44,44
                dist = np.zeros((num_bonds * 2, 1), dtype=np.float)
                for i in range(num_bonds):
                    bond = mol.GetBondWithIdx(i)
                    u = bond.GetBeginAtomIdx()
                    v = bond.GetEndAtomIdx()
                    dist[2 * i, :] = bond_distance[u, v]
                    dist[2 * i + 1, :] = bond_distance[u, v]
                x_node = torch.cat((partial_charge, fukui_elec, fukui_neu, nmr), dim=1)  # num_atoms,4
                self.qm_atom.append(x_node)
                self.qm_bond.append(torch.FloatTensor(dist))

                pharm_g, atom_mask, bond_idx = pharm_graph(s)
                self.graphs.append(g)
                self.pharm_graphs.append(pharm_g)
                self.atom_bond.append((atom_mask,bond_idx))

            print ()
            with open('../data/atom_array.pkl', 'wb') as file:
                pickle.dump(self.atom_bond, file)

            with open('../data/qm_desc.pkl', 'wb') as file1:
                pickle.dump((self.qm_atom,self.qm_bond), file1)
            save_graphs(self.cache_file_path1, self.graphs)
            save_graphs(self.cache_file_path2, self.pharm_graphs)

    def __getitem__(self, item):

        return self.smiles[item], self.graphs[item], self.pharm_graphs[item],self.labels[item], self.masks[item],self.atom_bond[item],self.qm_bond[item],self.qm_atom[item]

    def __len__(self):
        return len(self.smiles)

class USPTO_TestPharmDataset_QM2(object):
    def __init__(self, args, smiles_to_graph, node_featurizer, edge_featurizer, load=True, log_every=1000):
        df = pd.read_csv('../data/%s/canonicalized_test.csv' % args['dataset'])
        self.rxns = df['reactants>reagents>production'].tolist()
        self.rxns = [canonicalize_rxn(rxn) for rxn in self.rxns]
        self.smiles = [rxn.split('>>')[-1] for rxn in self.rxns]
        self.cache_file_path1 = '../data/saved_graphs/%s_atom_test_dglgraph.bin' % args['dataset']
        self.cache_file_path2 = '../data/saved_graphs/%s_pharm_test_dglgraph.bin' % args['dataset']
        # if os.path.exists('../data/test_qmdesc_norm.pkl'):
        #     with open('../data/test_qmdesc_norm.pkl', 'rb') as file:
        #         self.qmdesc = pickle.load(file)
        # else:
        #     self.qmdesc=get_qmdesc('test',self.smiles,in_train=False)
        self._pre_process(smiles_to_graph, node_featurizer, edge_featurizer, load, log_every)

    def _pre_process(self, smiles_to_graph, node_featurizer, edge_featurizer, load, log_every):
        if os.path.exists(self.cache_file_path1) and load:
            print('Loading previously saved test dgl graphs...')
            self.graphs, label_dict = load_graphs(self.cache_file_path1)
            self.pharm_graphs, label_dict = load_graphs(self.cache_file_path2)
            with open('../data/test_atom_array.pkl', 'rb') as file:
                self.atom_bond = pickle.load(file)

            with open('../data/test_qm_desc.pkl', 'rb') as file1:
                self.qm_atom,self.qm_bond=pickle.load(file1)
        else:
            print('Processing test dgl graphs from scratch...')
            if os.path.exists('../data/test_qmdesc_norm.pkl'):
                with open('../data/test_qmdesc_norm.pkl', 'rb') as file:
                    qmdesc = pickle.load(file)
            else:
                qmdesc = get_qmdesc('test', self.smiles, in_train=False)
            self.graphs = []
            self.pharm_graphs = []
            self.atom_bond = []
            self.qm_atom = []
            self.qm_bond = []
            for i, s in enumerate(self.smiles):
                if (i + 1) % log_every == 0:
                    print('Processing molecule %d/%d' % (i+1, len(self.smiles)))
                g = smiles_to_graph(s, node_featurizer=node_featurizer,
                                    edge_featurizer=edge_featurizer, canonical_atom_order=False)

                mol = Chem.MolFromSmiles(s)
                num_atoms = mol.GetNumAtoms()
                num_bonds = mol.GetNumBonds()
                qm_series = qmdesc.iloc[i]
                partial_charge = torch.FloatTensor(qm_series['partial_charge'].reshape(-1, 1))[:num_atoms, :]
                fukui_elec = torch.FloatTensor(qm_series['fukui_elec'].reshape(-1, 1))[:num_atoms, :]
                fukui_neu = torch.FloatTensor(qm_series['fukui_neu'].reshape(-1, 1))[:num_atoms, :]
                nmr = torch.FloatTensor(qm_series['NMR'].reshape(-1, 1))[:num_atoms, :]
                bond_distance = qm_series['distance_matrix']  # 44,44
                dist = np.zeros((num_bonds * 2, 1), dtype=np.float)
                for i in range(num_bonds):
                    bond = mol.GetBondWithIdx(i)
                    u = bond.GetBeginAtomIdx()
                    v = bond.GetEndAtomIdx()
                    dist[2 * i, :] = bond_distance[u, v]
                    dist[2 * i + 1, :] = bond_distance[u, v]
                x_node = torch.cat((partial_charge, fukui_elec, fukui_neu, nmr), dim=1)  # num_atoms,4
                self.qm_atom.append(x_node)
                self.qm_bond.append(torch.FloatTensor(dist))

                pharm_g, atom_mask, bond_idx = pharm_graph(s)
                self.graphs.append(g)
                self.pharm_graphs.append(pharm_g)
                self.atom_bond.append((atom_mask, bond_idx))
            with open('../data/test_atom_array.pkl', 'wb') as file:
                pickle.dump(self.atom_bond, file)
            save_graphs(self.cache_file_path1, self.graphs)
            save_graphs(self.cache_file_path2, self.pharm_graphs)

    def __getitem__(self, item):
        # smi = self.smiles[item]
        # mol = Chem.MolFromSmiles(smi)
        # num_atoms = mol.GetNumAtoms()
        # num_bonds = mol.GetNumBonds()
        # qm_series = self.qmdesc.iloc[item]
        # partial_charge = torch.FloatTensor(qm_series['partial_charge'].reshape(-1, 1))[:num_atoms, :]
        # fukui_elec = torch.FloatTensor(qm_series['fukui_elec'].reshape(-1, 1))[:num_atoms, :]
        # fukui_neu = torch.FloatTensor(qm_series['fukui_neu'].reshape(-1, 1))[:num_atoms, :]
        # nmr = torch.FloatTensor(qm_series['NMR'].reshape(-1, 1))[:num_atoms, :]
        # bond_distance = qm_series['distance_matrix']  # 44,44
        # dist = np.zeros((num_bonds * 2, 1),dtype=float)
        # for i in range(num_bonds):
        #     bond = mol.GetBondWithIdx(i)
        #     u = bond.GetBeginAtomIdx()
        #     v = bond.GetEndAtomIdx()
        #     dist[2 * i, :] = bond_distance[u, v]
        #     dist[2 * i + 1, :] = bond_distance[u, v]
        # x_node = torch.cat((partial_charge, fukui_elec, fukui_neu, nmr), dim=1)  # num_atoms,4
        return self.smiles[item], self.graphs[item], self.pharm_graphs[item],self.atom_bond[item],self.rxns[item],self.qm_bond[item],self.qm_atom[item]

    def __len__(self):
        return len(self.smiles)





#修  2024/5/8 在原有的片段模型基础上，根据片段节点学习的特征计算连接边特征  故需要知道连接片段的键的索引
class USPTO_PharmDataset1(object):
    def __init__(self, args, smiles_to_graph, node_featurizer, edge_featurizer, load=True, log_every=1000):
        df = pd.read_csv('%s/labeled_data.csv' % args['data_dir'])
        self.train_ids = df.index[df['Split'] == 'train'].values
        self.val_ids = df.index[df['Split'] == 'val'].values
        self.test_ids = df.index[df['Split'] == 'test'].values
        self.smiles = df['Products'].tolist()
        self.masks = df['Mask'].tolist()
        self.labels = [eval(t) for t in df['Labels']]

        self.cache_file_path1 = '../data/saved_graphs/%s_atom_dglgraph.bin' % args['dataset']
        self.cache_file_path2 = '../data/saved_graphs/%s_pharm_dglgraph.bin' % args['dataset']

        self._pre_process(smiles_to_graph, node_featurizer, edge_featurizer, load, log_every)

    def _pre_process(self, smiles_to_graph, node_featurizer, edge_featurizer, load, log_every):
        if os.path.exists(self.cache_file_path2) and load:
            print('Loading previously saved dgl graphs...')
            self.graphs, label_dict = load_graphs(self.cache_file_path1)
            self.pharm_graphs, label_dict = load_graphs(self.cache_file_path2)
            with open('../data/atom_bond_array.pkl', 'rb') as file:
                self.atom_bond = pickle.load(file)
        else:
            print('Processing dgl graphs from scratch...')
            self.graphs = []
            self.pharm_graphs=[]
            self.atom_bond=[]
            for i, s in enumerate(self.smiles):
                if (i + 1) % log_every == 0:
                    print('\rProcessing molecule %d/%d' % (i+1, len(self.smiles)), end='', flush=True)

                g = smiles_to_graph(s, node_featurizer=node_featurizer,
                                    edge_featurizer=edge_featurizer, canonical_atom_order=False)

                pharm_g, atom_mask, bond_idx = pharm_graph(s)
                self.graphs.append(g)
                self.pharm_graphs.append(pharm_g)
                self.atom_bond.append((atom_mask,bond_idx))

            print ()
            with open('../data/atom_bond_array.pkl', 'wb') as file:
                pickle.dump(self.atom_bond, file)
            save_graphs(self.cache_file_path1, self.graphs)
            save_graphs(self.cache_file_path2, self.pharm_graphs)

    def __getitem__(self, item):
        return self.smiles[item], self.graphs[item], self.pharm_graphs[item],self.labels[item], self.masks[item],self.atom_bond[item]

    def __len__(self):
        return len(self.smiles)

class USPTO_TestPharmDataset1(object):
    def __init__(self, args, smiles_to_graph, node_featurizer, edge_featurizer, load=True, log_every=1000):
        df = pd.read_csv('../data/%s/canonicalized_test.csv' % args['dataset'])
        self.rxns = df['reactants>reagents>production'].tolist()
        self.rxns = [canonicalize_rxn(rxn) for rxn in self.rxns]
        self.smiles = [rxn.split('>>')[-1] for rxn in self.rxns]
        self.cache_file_path1 = '../data/saved_graphs/%s_atom_test_dglgraph.bin' % args['dataset']
        self.cache_file_path2 = '../data/saved_graphs/%s_pharm_test_dglgraph.bin' % args['dataset']
        self._pre_process(smiles_to_graph, node_featurizer, edge_featurizer, load, log_every)

    def _pre_process(self, smiles_to_graph, node_featurizer, edge_featurizer, load, log_every):
        if os.path.exists(self.cache_file_path1) and load:
            print('Loading previously saved test dgl graphs...')
            self.graphs, label_dict = load_graphs(self.cache_file_path1)
            self.pharm_graphs, label_dict = load_graphs(self.cache_file_path2)
            with open('../data/test_atom_bond.pkl', 'rb') as file:
                self.atom_bond = pickle.load(file)
        else:
            print('Processing test dgl graphs from scratch...')
            self.graphs = []
            self.pharm_graphs = []
            self.atom_bond = []
            for i, s in enumerate(self.smiles):
                if (i + 1) % log_every == 0:
                    print('Processing molecule %d/%d' % (i+1, len(self.smiles)))
                g = smiles_to_graph(s, node_featurizer=node_featurizer,
                                    edge_featurizer=edge_featurizer, canonical_atom_order=False)

                pharm_g, atom_mask, bond_idx = pharm_graph(s)
                self.graphs.append(g)
                self.pharm_graphs.append(pharm_g)
                self.atom_bond.append((atom_mask, bond_idx))
            with open('../data/test_atom_bond.pkl', 'wb') as file:
                pickle.dump(self.atom_bond, file)
            save_graphs(self.cache_file_path1, self.graphs)
            save_graphs(self.cache_file_path2, self.pharm_graphs)

    def __getitem__(self, item):
        return self.smiles[item], self.graphs[item], self.pharm_graphs[item],self.atom_bond[item],self.rxns[item]

    def __len__(self):
        return len(self.smiles)



#修  2024/5/1加入了邻接、距离和库仑矩阵
class USPTO_PharmDataset_matrix(object):
    def __init__(self, args, smiles_to_graph, node_featurizer, edge_featurizer, load=True, log_every=1000):
        df = pd.read_csv('%s/labeled_data.csv' % args['data_dir'])
        self.train_ids = df.index[df['Split'] == 'train'].values
        self.val_ids = df.index[df['Split'] == 'val'].values
        self.test_ids = df.index[df['Split'] == 'test'].values
        self.smiles = df['Products'].tolist()
        self.masks = df['Mask'].tolist()
        self.labels = [eval(t) for t in df['Labels']]
        if os.path.exists('../data/saved_graphs/train_matrix.pkl'):
            with open('../data/saved_graphs/train_matrix.pkl', 'rb') as file:
                self.matrixs = pickle.load(file)
        else:
            nthreads = 8
            with Pool(nthreads) as pool:
                # 使用pool.map()对partitions中的每个DataFrame进行处理，并返回结果列表
                self.matrixs = list(
                    tqdm(pool.imap(Molmatrix, self.smiles), total=len(self.smiles), desc='文件处理进度'))
            with open('../data/saved_graphs/train_matrix.pkl', 'wb') as file:
                pickle.dump(self.matrixs, file)

        self.cache_file_path1 = '../data/saved_graphs/%s_atom_dglgraph.bin' % args['dataset']
        self.cache_file_path2 = '../data/saved_graphs/%s_pharm_dglgraph.bin' % args['dataset']

        self._pre_process(smiles_to_graph, node_featurizer, edge_featurizer, load, log_every)

    def _pre_process(self, smiles_to_graph, node_featurizer, edge_featurizer, load, log_every):
        if os.path.exists(self.cache_file_path2) and load:
            print('Loading previously saved dgl graphs...')
            self.graphs, label_dict = load_graphs(self.cache_file_path1)
            self.pharm_graphs, label_dict = load_graphs(self.cache_file_path2)
            with open('../data/atom_array.pkl', 'rb') as file:
                self.atom_bond = pickle.load(file)
        else:
            print('Processing dgl graphs from scratch...')
            self.graphs = []
            self.pharm_graphs=[]
            self.atom_bond=[]
            for i, s in enumerate(self.smiles):
                if (i + 1) % log_every == 0:
                    print('\rProcessing molecule %d/%d' % (i+1, len(self.smiles)), end='', flush=True)

                g = smiles_to_graph(s, node_featurizer=node_featurizer,
                                    edge_featurizer=edge_featurizer, canonical_atom_order=False)

                pharm_g, atom_mask, bond_idx = pharm_graph(s)
                self.graphs.append(g)
                self.pharm_graphs.append(pharm_g)
                self.atom_bond.append((atom_mask,bond_idx))

            print ()
            with open('../data/atom_array.pkl', 'wb') as file:
                pickle.dump(self.atom_bond, file)
            save_graphs(self.cache_file_path1, self.graphs)
            save_graphs(self.cache_file_path2, self.pharm_graphs)

    def __getitem__(self, item):
        return self.smiles[item], self.graphs[item], self.pharm_graphs[item],self.labels[item], self.masks[item],self.atom_bond[item],self.matrixs[item]

    def __len__(self):
        return len(self.smiles)

class USPTO_PharmDataset(object):
    def __init__(self, args, smiles_to_graph, node_featurizer, edge_featurizer, load=True, log_every=1000):
        df = pd.read_csv('%s/labeled_data.csv' % args['data_dir'])
        self.train_ids = df.index[df['Split'] == 'train'].values
        self.val_ids = df.index[df['Split'] == 'val'].values
        self.test_ids = df.index[df['Split'] == 'test'].values
        self.smiles = df['Products'].tolist()
        self.masks = df['Mask'].tolist()
        self.labels = [eval(t) for t in df['Labels']]

        self.cache_file_path1 = '../data/saved_graphs/%s_atom_dglgraph.bin' % args['dataset']
        self.cache_file_path2 = '../data/saved_graphs/%s_pharm_dglgraph.bin' % args['dataset']

        self._pre_process(smiles_to_graph, node_featurizer, edge_featurizer, load, log_every)

    def _pre_process(self, smiles_to_graph, node_featurizer, edge_featurizer, load, log_every):
        if os.path.exists(self.cache_file_path2) and load:
            print('Loading previously saved dgl graphs...')
            self.graphs, label_dict = load_graphs(self.cache_file_path1)
            self.pharm_graphs, label_dict = load_graphs(self.cache_file_path2)
            with open('../data/atom_array.pkl', 'rb') as file:
                self.atom_bond = pickle.load(file)
        else:
            print('Processing dgl graphs from scratch...')
            self.graphs = []
            self.pharm_graphs=[]
            self.atom_bond=[]
            for i, s in enumerate(self.smiles):
                if (i + 1) % log_every == 0:
                    print('\rProcessing molecule %d/%d' % (i+1, len(self.smiles)), end='', flush=True)

                g = smiles_to_graph(s, node_featurizer=node_featurizer,
                                    edge_featurizer=edge_featurizer, canonical_atom_order=False)

                pharm_g, atom_mask, bond_idx = pharm_graph(s)
                self.graphs.append(g)
                self.pharm_graphs.append(pharm_g)
                self.atom_bond.append((atom_mask,bond_idx))

            print ()
            with open('../data/atom_array.pkl', 'wb') as file:
                pickle.dump(self.atom_bond, file)
            save_graphs(self.cache_file_path1, self.graphs)
            save_graphs(self.cache_file_path2, self.pharm_graphs)

    def __getitem__(self, item):
        return self.smiles[item], self.graphs[item], self.pharm_graphs[item],self.labels[item], self.masks[item],self.atom_bond[item]

    def __len__(self):
        return len(self.smiles)

class USPTO_TestPharmDataset(object):
    def __init__(self, args, smiles_to_graph, node_featurizer, edge_featurizer, load=True, log_every=1000):
        df = pd.read_csv('../data/%s/canonicalized_test.csv' % args['dataset'])
        self.rxns = df['reactants>reagents>production'].tolist()
        self.rxns = [canonicalize_rxn(rxn) for rxn in self.rxns]
        self.smiles = [rxn.split('>>')[-1] for rxn in self.rxns]
        self.cache_file_path1 = '../data/saved_graphs/%s_atom_test_dglgraph.bin' % args['dataset']
        self.cache_file_path2 = '../data/saved_graphs/%s_pharm_test_dglgraph.bin' % args['dataset']
        self._pre_process(smiles_to_graph, node_featurizer, edge_featurizer, load, log_every)

    def _pre_process(self, smiles_to_graph, node_featurizer, edge_featurizer, load, log_every):
        if os.path.exists(self.cache_file_path1) and load:
            print('Loading previously saved test dgl graphs...')
            self.graphs, label_dict = load_graphs(self.cache_file_path1)
            self.pharm_graphs, label_dict = load_graphs(self.cache_file_path2)
            with open('../data/test_atom_array.pkl', 'rb') as file:
                self.atom_bond = pickle.load(file)
        else:
            print('Processing test dgl graphs from scratch...')
            self.graphs = []
            self.pharm_graphs = []
            self.atom_bond = []
            for i, s in enumerate(self.smiles):
                if (i + 1) % log_every == 0:
                    print('Processing molecule %d/%d' % (i+1, len(self.smiles)))
                g = smiles_to_graph(s, node_featurizer=node_featurizer,
                                    edge_featurizer=edge_featurizer, canonical_atom_order=False)

                pharm_g, atom_mask, bond_idx = pharm_graph(s)
                self.graphs.append(g)
                self.pharm_graphs.append(pharm_g)
                self.atom_bond.append((atom_mask, bond_idx))
            with open('../data/test_atom_array.pkl', 'wb') as file:
                pickle.dump(self.atom_bond, file)
            save_graphs(self.cache_file_path1, self.graphs)
            save_graphs(self.cache_file_path2, self.pharm_graphs)

    def __getitem__(self, item):
        return self.smiles[item], self.graphs[item], self.pharm_graphs[item],self.atom_bond[item],self.rxns[item]

    def __len__(self):
        return len(self.smiles)


def clear_mapnum(mol):
    [a.ClearProp('molAtomMapNumber') for a in mol.GetAtoms() if a.HasProp('molAtomMapNumber')]
    return mol



if __name__ == '__main__':
    smi='[NH2:1][S:2](=[O:3])(=[O:4])[c:5]1[cH:6][c:7]2[cH:8][n+:9]([O-:10])[cH:11][cH:12][c:13]2[o:14]1'
    smi1='[CH3:1][N:2]1[C:3](=[O:4])[O:5][CH2:6][c:7]2[cH:8][c:9]([NH:10][C:11](=[O:12])[O:13][CH2:14][c:15]3[cH:16][cH:17][cH:18][cH:19][cH:20]3)[cH:21][c:22]([F:23])[c:24]21'

    mol1=Chem.MolFromSmiles(smi)
    mol2=Chem.MolFromSmiles(smi1)
    GetBricsBonds(mol1)
    GetFragmentFeats(mol1)

    log_every=1000
    df = pd.read_csv('../data/USPTO_MIT/labeled_data.csv')
    km=df[df['Split']=='test']

    smiles_list =km['Products'].to_list()

#'[NH:1]([CH:2]1[CH:3]([OH:23])[CH2:4][N:5]([CH2:8][CH:9]2[CH2:10][n:11]3[c:12]4[c:13]2[c:14]([F:22])[cH:15][n:16][c:17]4[cH:18][cH:19][c:20]3=[O:21])[CH2:6][CH2:7]1)[CH2:33][c:30]1[n:29][cH:28][c:27]2[c:32]([cH:31]1)[S:24][CH2:25][O:26]2'
    print('start calculate qm!! ')
    # with open('../data/test_atom_bond.pkl', 'wb') as file:
    #     pickle.dump(atom_bond, file)
    # if os.path.exists('../data/test_qmdesc_norm2.pkl'):
    #     with open('../data/test_qmdesc_norm2.pkl', 'rb') as file:
    #         qmdesc = pickle.load(file)
    # else:
    # qmdesc = get_qmdesc('train', full_smi)

    # file=open('../data/USPTO_MIT/test.txt','r')
    # smiles_list=[]
    # fr=file.readlines()
    # for line in fr:
    #     smiles_list.append(line.split(" ")[0])
    # smiles_list=[canonicalize_rxn(rxn) for rxn in smiles_list]
    # smiles=[rxn.split('>>')[-1] for rxn in smiles_list]

    #test set extract qm desc
    # if os.path.exists('../data/USPTO_MIT/test_qmdesc_norm.pkl'):
    #     with open('../data/USPTO_MIT/test_qmdesc_norm.pkl','rb') as file1:
    #         qmdesc=pickle.load(file1)
    #
    # else:
    #     qmdesc=get_qmdesc('test',smiles_list,in_train=False)

    # if os.path.exists('../data/USPTO_MIT/train_qmdesc_norm.pkl'):
    #     with open('../data/USPTO_MIT/train_qmdesc_norm.pkl', 'rb') as file:
    #         qmdesc = pickle.load(file)
    # smiles = df['Products'].tolist()


    if os.path.exists('../data/USPTO_MIT/test_qmdesc_norm.pkl'):
        with open('../data/USPTO_MIT/test_qmdesc_norm.pkl','rb') as file1:
            qmdesc=pickle.load(file1)
    qm_atom=[]
    qm_bond=[]
    for i,s in enumerate(tqdm(smiles_list)):

        smi = s
        mol = Chem.MolFromSmiles(smi)
        num_atoms = mol.GetNumAtoms()
        num_bonds = mol.GetNumBonds()
        qm_series = qmdesc.iloc[i]
        partial_charge = torch.FloatTensor(qm_series['partial_charge'].reshape(-1, 1))[:num_atoms, :]
        fukui_elec = torch.FloatTensor(qm_series['fukui_elec'].reshape(-1, 1))[:num_atoms, :]
        fukui_neu = torch.FloatTensor(qm_series['fukui_neu'].reshape(-1, 1))[:num_atoms, :]
        nmr = torch.FloatTensor(qm_series['NMR'].reshape(-1, 1))[:num_atoms, :]
        bond_distance = qm_series['distance_matrix']  # 44,44
        bond_order = qm_series['bond_order']
        dist = np.zeros((num_bonds * 2, 1), dtype=float)
        bond_od = np.zeros((num_bonds * 2, 1), dtype=float)

        for a in range(num_bonds):
            bond = mol.GetBondWithIdx(a)
            u = bond.GetBeginAtomIdx()
            v = bond.GetEndAtomIdx()
            dist[2 * a, :] = bond_distance[u, v]
            dist[2 * a + 1, :] = bond_distance[u, v]
            bond_od[2 * a, :] = bond_order[u, v]
            bond_od[2 * a + 1, :] = bond_order[u, v]
        x_node = torch.cat((partial_charge, fukui_elec, fukui_neu, nmr), dim=1)  # num_atoms,4

        qm_atom.append(x_node)
        qm_bond.append(torch.cat((torch.FloatTensor(dist), torch.FloatTensor(bond_od)), dim=1))




    with open('../data/USPTO_MIT/test_qm_desc.pkl', 'wb') as file1:
        pickle.dump((qm_atom, qm_bond), file1)
    # #


    # with open('../data/test_qm_desc.pkl', 'rb') as file1:
    #     qm_atom1, qm_bond1 = pickle.load(file1)
    #
    # print('lal')