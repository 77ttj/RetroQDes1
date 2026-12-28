from multiprocessing import Pool

import numpy as np

from rdkit.Chem import AllChem
from rdkit import Chem
import pandas as pd
import os
import pickle
# from dgl.data.utils import save_graphs, load_graphs
from tqdm import tqdm
import torch
from typing import List, Tuple, Union
from itertools import zip_longest

tbl = Chem.GetPeriodicTable()
ps = Chem.SmilesParserParams()
ps.removeHs = False
ps.sanitize = True

MAX_ATOMIC_NUM = 100
ATOM_FEATURES = {
    # type of atom (ex. C,N,O), by atomic number, size = 100
    'atomic_num': list(range(MAX_ATOMIC_NUM)),
    # number of bonds the atom is involved in, size = 6
    'degree': [0, 1, 2, 3, 4, 5],
    # integer electronic charge assigned to atom, size = 5
    'formal_charge': [-1, -2, 1, 2, 0],
    # chirality: unspecified, tetrahedral CW/CCW, or other, size = 4
    'chiral_tag': [0, 1, 2, 3],
    'num_Hs': [0, 1, 2, 3, 4],  # number of bonded hydrogen atoms, size = 5
    'hybridization': [
        Chem.rdchem.HybridizationType.SP,
        Chem.rdchem.HybridizationType.SP2,
        Chem.rdchem.HybridizationType.SP3,
        Chem.rdchem.HybridizationType.SP3D,
        Chem.rdchem.HybridizationType.SP3D2
    ],
}

# Distance feature sizes
PATH_DISTANCE_BINS = list(range(10))
THREE_D_DISTANCE_MAX = 20
THREE_D_DISTANCE_STEP = 1
THREE_D_DISTANCE_BINS = list(
    range(0, THREE_D_DISTANCE_MAX + 1, THREE_D_DISTANCE_STEP))

# FDIM: feature dimensionality
ATOM_FDIM = sum(len(choices) + 1 for choices in ATOM_FEATURES.values()) + 2
EXTRA_ATOM_FDIM = 0
BOND_FDIM = 14
EXTRA_BOND_FDIM = 0


def canonicalize_rxn(rxn):
    canonicalized_smiles = []
    r, p = rxn.split('>>')
    for s in [r, p]:
        mol = Chem.MolFromSmiles(s)
        [atom.SetAtomMapNum(0) for atom in mol.GetAtoms()]
        canonicalized_smiles.append(Chem.MolToSmiles(mol))
    return '>>'.join(canonicalized_smiles)

def get_atom_fdim(overwrite_default_atom: bool = False) -> int:
    """
    Gets the dimensionality of the atom feature vector.

    :param overwrite_default_atom: Whether to overwrite the default atom descriptors
    :return: The dimensionality of the atom feature vector.
    """
    return (not overwrite_default_atom) * ATOM_FDIM + EXTRA_ATOM_FDIM

def set_extra_atom_fdim(extra):
    """Change the dimensionality of the atom feature vector."""
    global EXTRA_ATOM_FDIM
    EXTRA_ATOM_FDIM = extra


def get_bond_fdim(atom_messages: bool = False,
                  overwrite_default_bond: bool = False,
                  overwrite_default_atom: bool = False) -> int:
    """
    Gets the dimensionality of the bond feature vector.

    :param atom_messages: Whether atom messages are being used. If atom messages are used,
                          then the bond feature vector only contains bond features.
                          Otherwise it contains both atom and bond features.
    :param overwrite_default_bond: Whether to overwrite the default bond descriptors
    :param overwrite_default_atom: Whether to overwrite the default atom descriptors
    :return: The dimensionality of the bond feature vector.
    """

    return (not overwrite_default_bond) * BOND_FDIM + EXTRA_BOND_FDIM + \
           (not atom_messages) * \
        get_atom_fdim(overwrite_default_atom=overwrite_default_atom)


def onek_encoding_unk(value: int, choices: List[int]) -> List[int]:
    """
    Creates a one-hot encoding with an extra category for uncommon values.

    :param value: The value for which the encoding should be one.
    :param choices: A list of possible values.
    :return: A one-hot encoding of the :code:`value` in a list of length :code:`len(choices) + 1`.
             If :code:`value` is not in :code:`choices`, then the final element in the encoding is 1.
    """
    encoding = [0] * (len(choices) + 1)  # create the list with zeros
    index = choices.index(value) if value in choices else -1
    encoding[index] = 1

    return encoding

def atom_features(atom: Chem.rdchem.Atom, functional_groups: List[int] = None) -> List[Union[bool, int, float]]:
    """
    Builds a feature vector for an atom.

    :param atom: An RDKit atom.
    :param functional_groups: A k-hot vector indicating the functional groups the atom belongs to.
    :return: A list containing the atom features.
    """
    # feature vector for each atom
    features = onek_encoding_unk(atom.GetAtomicNum() - 1, ATOM_FEATURES['atomic_num']) + \
        onek_encoding_unk(atom.GetTotalDegree(), ATOM_FEATURES['degree']) + \
        onek_encoding_unk(atom.GetFormalCharge(), ATOM_FEATURES['formal_charge']) + \
        onek_encoding_unk(int(atom.GetChiralTag()), ATOM_FEATURES['chiral_tag']) + \
        onek_encoding_unk(int(atom.GetTotalNumHs()), ATOM_FEATURES['num_Hs']) + \
        onek_encoding_unk(int(atom.GetHybridization()), ATOM_FEATURES['hybridization']) + \
        [1 if atom.GetIsAromatic() else 0] + \
        [atom.GetMass() * 0.01]  # scaled to about the same range as other features

    if functional_groups is not None:
        features += functional_groups
    return features



def bond_features(bond: Chem.rdchem.Bond) -> List[Union[bool, int, float]]:
    """
    Builds a feature vector for a bond.

    :param bond: An RDKit bond.
    :return: A list containing the bond features.
    """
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
            (bond.GetIsConjugated() if bt is not None else 0), #是否共轭
            (bond.IsInRing() if bt is not None else 0)
        ]
        fbond += onek_encoding_unk(int(bond.GetStereo()), list(range(6)))
    return fbond




def get_dist(mol, atomid1, atomid2, clb=False):
    position1 = np.array(mol.GetAtomPosition(atomid1))
    position2 = np.array(mol.GetAtomPosition(atomid2))
    if clb:
        distance = np.sqrt(np.sum((position1 - position2) ** 2))
    else:
        distance = np.linalg.norm(position1 - position2)
    return distance

bt_to_electron = {Chem.rdchem.BondType.SINGLE: 2,
                 Chem.rdchem.BondType.DOUBLE: 4,
                 Chem.rdchem.BondType.TRIPLE: 6,
                 Chem.rdchem.BondType.AROMATIC: 3}


def count_lone_pairs(a):
    v=tbl.GetNOuterElecs(a.GetAtomicNum())
    c=a.GetFormalCharge()
    b=sum([bond.GetBondTypeAsDouble() for bond in a.GetBonds()])
    h=a.GetTotalNumHs()
    return v-c-b-h


def bond_features1(bond):
    bt = bond.GetBondType()

    return bt_to_electron[bt]
def get_BE_matrix(r):
    rmol = Chem.MolFromSmiles(r, ps)
    Chem.Kekulize(rmol)
    max_natoms = len(rmol.GetAtoms())
    f = np.zeros((max_natoms, max_natoms))

    for atom in rmol.GetAtoms():
        lone_pair = count_lone_pairs(atom)
        f[atom.GetIntProp('molAtomMapNumber') - 1, atom.GetIntProp('molAtomMapNumber') - 1] = lone_pair

    for bond in rmol.GetBonds():
        a1 = bond.GetBeginAtom().GetIntProp('molAtomMapNumber') - 1
        a2 = bond.GetEndAtom().GetIntProp('molAtomMapNumber') - 1
        f[(a1, a2)] = f[(a2, a1)] = bond_features1(bond) / 2  # so that bond electron diff matrix sums up to 0

    return f

def get_BE_matrix2(r):
    ps = Chem.SmilesParserParams()
    rmol = Chem.MolFromSmiles(r, ps)
    Chem.Kekulize(rmol)

    # 2. 获取所有原子的映射编号，找到最大编号（关键修复点）
    atom_map_nums = []
    for atom in rmol.GetAtoms():
        map_num = atom.GetIntProp('molAtomMapNumber')
        atom_map_nums.append(map_num)

    # 用最大映射编号创建矩阵，而不是原子数量
    max_map_num = max(atom_map_nums)
    f = np.zeros((max_map_num, max_map_num))

    # 3. 孤对电子赋值
    for atom in rmol.GetAtoms():
        lone_pair = count_lone_pairs(atom)
        idx = atom.GetIntProp('molAtomMapNumber') - 1
        f[idx, idx] = lone_pair

    # 4. 键特征赋值
    for bond in rmol.GetBonds():
        a1 = bond.GetBeginAtom().GetIntProp('molAtomMapNumber') - 1
        a2 = bond.GetEndAtom().GetIntProp('molAtomMapNumber') - 1
        f[(a1, a2)] = f[(a2, a1)] = bond_features1(bond) / 2

    return f


def load_tensor(file_name, dtype):
    data = np.load(file_name + '.npy', allow_pickle=True)
    # 将数据转换为 numpy.float32 类型
    data = [d.astype(np.float32) for d in data]
    return [dtype(d) for d in data]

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
                    bond_order = bond.GetBondTypeAsDouble()
                    adj[a1, a2] = bond_order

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
                    bond_order = bond.GetBondTypeAsDouble()
                    adj[a1, a2] = bond_order


    return (np.round(adj, 4),np.round(dis, 4),np.round(clb, 4))

def Molmatrix2(smi):
    pass


class MolGraph:
    """
    A :class:`MolGraph` represents the graph structure and featurization of a single molecule.

    A MolGraph computes the following attributes:

    * :code:`n_atoms`: The number of atoms in the molecule.
    * :code:`n_bonds`: The number of bonds in the molecule.
    * :code:`f_atoms`: A mapping from an atom index to a list of atom features.
    * :code:`f_bonds`: A mapping from a bond index to a list of bond features.
    * :code:`a2b`: A mapping from an atom index to a list of incoming bond indices.
    * :code:`b2a`: A mapping from a bond index to the index of the atom the bond originates from.
    * :code:`b2revb`: A mapping from a bond index to the index of the reverse bond.
    * :code:`f_adj`: The adjacency matrix of the molecule.
    * :code:`f_dist`: The distance matrix of the molecule.
    * :code:`f_clb`: The coulomb matrix of the molecule.
    """

    def __init__(self, mol: Union[str, Chem.Mol],
                 adj: np.ndarray = None,
                 dist: np.ndarray = None,
                 clb: np.ndarray = None):
        """
        :param mol: A SMILES or an RDKit molecule.
        :param f_adj: The adjacency matrix of the molecule.
        :param f_dist: The distance matrix of the molecule.
        :param f_clb: The coulomb matrix of the molecule.
        """

        self.smiles = mol
        # Convert SMILES to RDKit molecule if necessary
        if type(mol) == str:
            mol = Chem.MolFromSmiles(mol)

        self.n_atoms = 0  # number of atoms
        self.n_bonds = 0  # number of bonds
        self.f_atoms = []  # mapping from atom index to atom features
        # mapping from bond index to concat(in_atom, bond) features
        self.f_bonds = []
        self.a2b = []  # mapping from atom index to incoming bond indices
        self.b2a = []  # mapping from bond index to the index of the atom the bond is coming from
        self.b2revb = []  # mapping from bond index to the index of the reverse bond

        # Get atom features
        # atom feature (size = 133)
        self.f_atoms = [atom_features(atom) for atom in mol.GetAtoms()]
        self.f_adj = adj
        self.f_dist = dist
        self.f_clb = clb

        self.n_atoms = len(self.f_atoms)  # Initialize number of atoms

        # Initialize atom to bond mapping for each atom
        for _ in range(self.n_atoms):
            self.a2b.append([])

        self.src_list = []
        self.dst_list = []
        for i in range(mol.GetNumBonds()):
            bond = mol.GetBondWithIdx(i)
            u = bond.GetBeginAtomIdx()
            v = bond.GetEndAtomIdx()
            self.src_list.extend([u, v])
            self.dst_list.extend([v, u])

        # Get bond features
        # iterate throgh all the bonds (based on every two adjacent atoms)
        for a1 in range(self.n_atoms):
            for a2 in range(a1 + 1, self.n_atoms):
                bond = mol.GetBondBetweenAtoms(a1, a2)

                # if there's no bond between them, then continue
                if bond is None:
                    continue

                # bond feature (the bond between a1 and a2)
                f_bond = bond_features(bond)

                self.f_bonds.append(self.f_atoms[a1] + f_bond)
                # a2 atom with adjacent bond (size = 147)
                self.f_bonds.append(self.f_atoms[a2] + f_bond)

                # Update index mappings
                b1 = self.n_bonds
                b2 = b1 + 1
                # b1 = a1 --> a2   the atom (a2) has the incoming bond (b1)
                self.a2b[a2].append(b1)
                # the bond (b1) is originated from atom (a1)
                self.b2a.append(a1)
                # b2 = a2 --> a1   the atom (a1) has the incoming bond (b2)
                self.a2b[a1].append(b2)
                # the bond (b2) is originated from atom (a2)
                self.b2a.append(a2)
                self.b2revb.append(b2)  # first append b2
                self.b2revb.append(b1)  # then append b1
                self.n_bonds += 2

class BatchMolGraph:

    def __init__(self, mol_graphs: List[MolGraph]):
        r"""
        :param mol_graphs: A list of :class:`MolGraph`\ s from which to construct the :class:`BatchMolGraph`.
        """
        self.smiles_batch = [mol_graph.smiles for mol_graph in mol_graphs]
        self.n_mols = len(self.smiles_batch)
        self.atom_fdim = get_atom_fdim()
        self.bond_fdim = get_bond_fdim()

        # Start n_atoms and n_bonds at 1 b/c zero padding
        # number of atoms (start at 1 b/c need index 0 as padding)
        self.n_atoms = 1
        # number of bonds (start at 1 b/c need index 0 as padding)
        self.n_bonds = 1
        # list of tuples indicating (start_atom_index, num_atoms) for each molecule
        self.a_scope = []
        # list of tuples indicating (start_bond_index, num_bonds) for each molecule
        self.b_scope = []

        # All start with zero padding so that indexing with zero padding returns zeros
        f_atoms = [[0] * self.atom_fdim]  # atom features
        f_bonds = [[0] * self.bond_fdim]  # combined atom/bond features
        f_adj = [[]]
        f_dist = [[]]
        f_clb = [[]]
        a2b = [[]]  # mapping from atom index to incoming bond indices
        # mapping from bond index to the index of the atom the bond is coming from
        b2a = [0]
        b2revb = [0]  # mapping from bond index to the index of the reverse bond
        src_list = []
        dst_list = []
        self.aa = 0
        for mol_graph in mol_graphs:  # for each molecule graph
            f_atoms.extend(mol_graph.f_atoms)  # n_atoms * 133
            f_bonds.extend(mol_graph.f_bonds)  # n_bonds * 147
            f_adj.append(mol_graph.f_adj)  # n_atoms * n_atoms
            f_dist.append(mol_graph.f_dist)
            f_clb.append(mol_graph.f_clb)
            src_list.extend([i + self.aa for i in mol_graph.src_list])
            dst_list.extend([i + self.aa for i in mol_graph.dst_list])

            for a in range(mol_graph.n_atoms):
                a2b.append([b + self.n_bonds for b in mol_graph.a2b[a]])
                # f_adj.append(mol_graph.f_adj) # n_atoms * n_atoms

            for b in range(mol_graph.n_bonds):
                b2a.append(self.n_atoms + mol_graph.b2a[b])
                b2revb.append(self.n_bonds + mol_graph.b2revb[b])

            self.a_scope.append((self.n_atoms, mol_graph.n_atoms))
            self.b_scope.append((self.n_bonds, mol_graph.n_bonds))
            self.n_atoms += mol_graph.n_atoms
            self.aa += mol_graph.n_atoms
            self.n_bonds += mol_graph.n_bonds

        self.max_num_bonds = max(1, max(
            len(in_bonds) for in_bonds in a2b))  # max with 1 to fix a crash in rare case of all single-heavy-atom mols

        self.edges = (torch.LongTensor(src_list), torch.LongTensor(dst_list))
        self.f_atoms = torch.FloatTensor(f_atoms)
        self.f_bonds = torch.FloatTensor(f_bonds)
        self.f_adj = f_adj  # batch_n_atoms * n_atoms
        self.f_clb = f_clb
        self.f_dist = f_dist
        self.a2b = torch.LongTensor(
            [a2b[a] + [0] * (self.max_num_bonds - len(a2b[a])) for a in range(self.n_atoms)])
        self.b2a = torch.LongTensor(b2a)
        self.b2revb = torch.LongTensor(b2revb)
        self.b2b = None  # try to avoid computing b2b b/c O(n_atoms^3)
        self.a2a = None  # only needed if using atom messages

    def get_components(self, atom_messages: bool = False) -> Tuple[torch.FloatTensor, torch.FloatTensor,
                                                                   torch.LongTensor, torch.LongTensor, torch.LongTensor,
                                                                   List[Tuple[int, int]], List[Tuple[int, int]]]:
        if atom_messages:
            f_bonds = self.f_bonds[:, -
                                   get_bond_fdim(atom_messages=atom_messages):]
        else:
            f_bonds = self.f_bonds

        return self.f_atoms, f_bonds, self.a2b, self.b2a, self.b2revb, self.a_scope, self.b_scope

    # try to avoid computing b2b b/c O(n_atoms^3)
    def get_b2b(self) -> torch.LongTensor:
        if self.b2b is None:
            b2b = self.a2b[self.b2a]  # num_bonds x max_num_bonds
            # b2b includes reverse edge for each bond so need to mask out
            revmask = (b2b != self.b2revb.unsqueeze(1).repeat(
                1, b2b.size(1))).long()  # num_bonds x max_num_bonds
            self.b2b = b2b * revmask

        return self.b2b

    # only needed if using atom messages
    def get_a2a(self) -> torch.LongTensor:
        if self.a2a is None:
            self.a2a = self.b2a[self.a2b]  # num_atoms x max_num_bonds
        return self.a2a

    def get_adjacency(self):
        return self.f_adj

    def get_distance(self):
        return self.f_dist

    def get_coulomb(self):
        return self.f_clb


class MolGraph2:
    """
    A :class:`MolGraph` represents the graph structure and featurization of a single molecule.

    A MolGraph computes the following attributes:

    * :code:`n_atoms`: The number of atoms in the molecule.
    * :code:`n_bonds`: The number of bonds in the molecule.
    * :code:`f_atoms`: A mapping from an atom index to a list of atom features.
    * :code:`f_bonds`: A mapping from a bond index to a list of bond features.
    * :code:`a2b`: A mapping from an atom index to a list of incoming bond indices.
    * :code:`b2a`: A mapping from a bond index to the index of the atom the bond originates from.
    * :code:`b2revb`: A mapping from a bond index to the index of the reverse bond.
    * :code:`f_adj`: The adjacency matrix of the molecule.
    * :code:`f_dist`: The distance matrix of the molecule.
    * :code:`f_clb`: The coulomb matrix of the molecule.
    """

    def __init__(self, mol: Union[str, Chem.Mol],
                 qm_atoms,
                 qm_bonds,
                 adj: np.ndarray = None,
                 dist: np.ndarray = None,
                 clb: np.ndarray = None):
        """
        :param mol: A SMILES or an RDKit molecule.
        :param f_adj: The adjacency matrix of the molecule.
        :param f_dist: The distance matrix of the molecule.
        :param f_clb: The coulomb matrix of the molecule.
        """

        self.smiles = mol
        # Convert SMILES to RDKit molecule if necessary
        if type(mol) == str:
            mol = Chem.MolFromSmiles(mol)

        self.n_atoms = 0  # number of atoms
        self.n_bonds = 0  # number of bonds
        self.f_atoms = []  # mapping from atom index to atom features
        # mapping from bond index to concat(in_atom, bond) features
        self.f_bonds = []
        self.a2b = []  # mapping from atom index to incoming bond indices
        self.b2a = []  # mapping from bond index to the index of the atom the bond is coming from
        self.b2revb = []  # mapping from bond index to the index of the reverse bond

        # Get atom features
        # atom feature (size = 133)
        self.f_atoms = [atom_features(atom) for atom in mol.GetAtoms()]
        self.f_atoms=np.concatenate((np.array(self.f_atoms),qm_atoms.numpy()),axis=1).tolist()
        self.f_adj = adj
        self.f_dist = dist
        self.f_clb = clb

        self.n_atoms = len(self.f_atoms)  # Initialize number of atoms

        # Initialize atom to bond mapping for each atom
        for _ in range(self.n_atoms):
            self.a2b.append([])

        self.src_list = []
        self.dst_list = []
        for i in range(mol.GetNumBonds()):
            bond = mol.GetBondWithIdx(i)
            u = bond.GetBeginAtomIdx()
            v = bond.GetEndAtomIdx()
            self.src_list.extend([u, v])
            self.dst_list.extend([v, u])

        # Get bond features
        # iterate throgh all the bonds (based on every two adjacent atoms)
        for a1 in range(self.n_atoms):
            for a2 in range(a1 + 1, self.n_atoms):
                bond = mol.GetBondBetweenAtoms(a1, a2)

                # if there's no bond between them, then continue
                if bond is None:
                    continue

                # bond feature (the bond between a1 and a2)
                f_bond = bond_features(bond)

                self.f_bonds.append(self.f_atoms[a1] + f_bond)
                # a2 atom with adjacent bond (size = 147)
                self.f_bonds.append(self.f_atoms[a2] + f_bond)

                # Update index mappings
                b1 = self.n_bonds
                b2 = b1 + 1
                # b1 = a1 --> a2   the atom (a2) has the incoming bond (b1)
                self.a2b[a2].append(b1)
                # the bond (b1) is originated from atom (a1)
                self.b2a.append(a1)
                # b2 = a2 --> a1   the atom (a1) has the incoming bond (b2)
                self.a2b[a1].append(b2)
                # the bond (b2) is originated from atom (a2)
                self.b2a.append(a2)
                self.b2revb.append(b2)  # first append b2
                self.b2revb.append(b1)  # then append b1
                self.n_bonds += 2
        try:
            self.f_bonds=np.concatenate((np.array(self.f_bonds),qm_bonds.numpy()),axis=1).tolist()
        except:
            print(self.f_bonds)
            print(qm_bonds)

def mol2graph(mols: Union[List[str], List[Chem.Mol]],
              mol_adj_batch: List[np.array] = None,
              mol_dist_batch: List[np.array] = None,
              mol_clb_batch: List[np.array] = None,
              ) -> BatchMolGraph:
    """
    Converts a list of SMILES or RDKit molecules to a :class:`BatchMolGraph` containing the batch of molecular graphs.

    :param mols: A list of SMILES or a list of RDKit molecules.
    :param mol_adj_batch: A list of 2D numpy array containing additional atom features to featurize the molecule
    :param mol_dist_batch: A list of 2D numpy array containing additional atom features to featurize the molecule
    :param mol_dist_batch: A list of 2D numpy array containing additional atom features to featurize the molecule
    :return: A :class:`BatchMolGraph` containing the combined molecular graph for the molecules.
    """
    return BatchMolGraph([MolGraph(mol, adj, dist, clb)
                          for mol, adj, dist, clb
                          in zip_longest(mols, mol_adj_batch, mol_dist_batch, mol_clb_batch)])



#修  2024/11/15  使用ABT-MPNN模型
class USPTODataset_matrix_mit(object):
    def __init__(self, args,  load=True, log_every=1000):
        df = pd.read_csv('%s/labeled_data.csv' % args.data_dir)
        self.train_ids = df.index[df['Split'] == 'train'].values
        self.val_ids = df.index[df['Split'] == 'val'].values
        self.test_ids = df.index[df['Split'] == 'test'].values
        self.smiles = df['Products'].tolist()
        self.masks = df['Mask'].tolist()
        self.labels = [eval(t) for t in df['Labels']]
        # self.classes = df['class'].tolist()
        self.matrixs = None

        # qm_path='./data/USPTO_50K/uspto50k_std_qmugs.csv'
        # qmdf=pd.read_csv(qm_path,header=0)
        # self.molqm=qmdf.loc[:,['TOTAL_ENERGY','enthalpy','HOMO','LUMO','HOMO_LUMO_gap']].values
        self.use_class=args.use_class

        self.cache_file_path1 = './data/saved_graphs/%s_molgraph.pkl' % args.dataset

        self._pre_process( load, log_every)

    def _pre_process(self,  load, log_every):

        print('Loading previously saved dgl graphs...')


        with open('./data/USPTO_MIT/qm_desc2.pkl', 'rb') as file1:
            self.qm_atom,self.qm_bond=pickle.load(file1)

        print('Processing dgl graphs from scratch...')
        self.mol_graphs = []
        #
        for i, s in enumerate(self.smiles):
            if (i + 1) % log_every == 0:
                print('\rProcessing molecule %d/%d' % (i+1, len(self.smiles)), end='', flush=True)
            mol_graphs_list = []
            mol=Chem.MolFromSmiles(s)
            # mol_graph=MolGraph(mol,None,None,self.matrixs)

            # mol_graphs_list.append(mol_graph)
            self.mol_graphs.append(mol)



    def __getitem__(self, item):
        # if self.use_class:
        #     return self.smiles[item], self.mol_graphs[item], self.labels[item], self.masks[item], self.matrixs, \
        #     self.qm_atom[item], self.qm_bond[item], self.molqm[item, :],self.classes[item]
        # else:
        return self.smiles[item], self.mol_graphs[item],self.labels[item], self.masks[item],self.matrixs,self.qm_atom[item],self.qm_bond[item]

    def __len__(self):
        return len(self.smiles)



class USPTODataset_matrix2(object):
    def __init__(self, args,  load=True, log_every=1000):
        df = pd.read_csv('%s/labeled_data.csv' % args.data_dir)
        self.train_ids = df.index[df['Split'] == 'train'].values
        self.val_ids = df.index[df['Split'] == 'val'].values
        self.test_ids = df.index[df['Split'] == 'test'].values
        self.smiles = df['Products'].tolist()
        self.masks = df['Mask'].tolist()
        self.labels = [eval(t) for t in df['Labels']]
        self.classes = df['class'].tolist()
        self.matrixs = []
        # self.emb_1d, self.emb_2d = [], []
        self.BE_matrix_list = []

        # qm_path='./data/USPTO_50K/uspto50k_std_qmugs.csv'
        # qmdf=pd.read_csv(qm_path,header=0)
        # self.molqm=qmdf.loc[:,['TOTAL_ENERGY','enthalpy','HOMO','LUMO','HOMO_LUMO_gap']].values
        self.use_class=args.use_class

        self.use_BE = args.BE_matrix

        self.cache_file_path1 = './data/saved_graphs/%s_molgraph.pkl' % args.dataset

        self._pre_process( load, log_every)

    def _pre_process(self,  load, log_every):

        print('Loading previously saved dgl graphs...')

        # with open('./data/qm_desc2.pkl', 'rb') as file1:
        #     self.qm_atom,self.qm_bond=pickle.load(file1)

        with open('./data/qm_desc2.pkl', 'rb') as file1:
            self.qm_atom,self.qm_bond=pickle.load(file1)


        # with open('./data/matrixs.pkl', 'rb') as file2:
        #     self.matrixs = pickle.load(file2)

        with open('./data/matrixs.pkl', 'rb') as file2:
            self.matrixs = pickle.load(file2)

        # with open('./data/USPTO_50K/USPTO_50K_MolMVCEmb.pkl', 'rb') as file3:
        #     self.emb_1d, self.emb_2d = pickle.load(file3)
        print('Processing dgl graphs from scratch...')
        self.mol_graphs = []
        #
        for i, s in enumerate(self.smiles):
            if (i + 1) % log_every == 0:
                print('\rProcessing molecule %d/%d' % (i+1, len(self.smiles)), end='', flush=True)
            mol_graphs_list = []
            mol=Chem.MolFromSmiles(s)
            # matrixs = Molmatrix(s)
            # self.matrixs.append(matrixs)
            mol_graph=MolGraph(mol, None, None, None)
            if self.use_BE:
                pro_matrix = get_BE_matrix(s)
                self.BE_matrix_list.append(pro_matrix)
            mol_graphs_list.append(mol_graph)
            self.mol_graphs.append(mol_graphs_list)




    def __getitem__(self, item):
        if self.use_class:
            return self.smiles[item], self.mol_graphs[item], self.labels[item], self.masks[item], self.matrixs[item], \
            self.qm_atom[item], self.qm_bond[item],self.classes[item], self.BE_matrix_list[item]
        else:
            return self.smiles[item], self.mol_graphs[item],self.labels[item], self.masks[item],self.matrixs[item], \
                self.qm_atom[item],self.qm_bond[item], self.BE_matrix_list[item]

    def __len__(self):
        return len(self.smiles)

class USPTODataset_mit(object):
    def __init__(self, args,  load=True, log_every=1000):
        df = pd.read_csv('%s/labeled_data.csv' % args.data_dir)
        self.train_ids = df.index[df['Split'] == 'train'].values
        self.val_ids = df.index[df['Split'] == 'val'].values
        self.test_ids = df.index[df['Split'] == 'test'].values
        self.smiles = df['Products'].tolist()
        self.masks = df['Mask'].tolist()
        self.labels = [eval(t) for t in df['Labels']]
        # self.classes = df['class'].tolist()
        self.matrixs = None
        self.BE_matrix_list = []

        # qm_path='./data/USPTO_50K/uspto50k_std_qmugs.csv'
        # qmdf=pd.read_csv(qm_path,header=0)
        # self.molqm=qmdf.loc[:,['TOTAL_ENERGY','enthalpy','HOMO','LUMO','HOMO_LUMO_gap']].values
        self.use_class=args.use_class
        self.use_BE = args.BE_matrix

        self.cache_file_path1 = './data/saved_graphs/%s_molgraph.pkl' % args.dataset

        self._pre_process( load, log_every)

    def _pre_process(self,  load, log_every):

        print('Loading previously saved dgl graphs...')


        with open('./data/USPTO_MIT/qm_desc2.pkl', 'rb') as file1:
            self.qm_atom,self.qm_bond=pickle.load(file1)

        print('Processing dgl graphs from scratch...')
        self.mol_graphs = []
        #
        for i, s in enumerate(self.smiles):
            if (i + 1) % log_every == 0:
                print('\rProcessing molecule %d/%d' % (i+1, len(self.smiles)), end='', flush=True)
            mol_graphs_list = []
            mol=Chem.MolFromSmiles(s)
            mol_graph=MolGraph(mol,None,None,self.matrixs)
            if self.use_BE:
                pro_matrix = get_BE_matrix2(s)
                self.BE_matrix_list.append(pro_matrix)
            #
            mol_graphs_list.append(mol_graph)
            self.mol_graphs.append(mol_graphs_list)



    def __getitem__(self, item):
        if self.use_class:
            return self.smiles[item], self.mol_graphs[item], self.labels[item], self.masks[item], self.matrixs, \
            self.qm_atom[item], self.qm_bond[item],self.classes[item]
        else:
            return self.smiles[item], self.mol_graphs[item],self.labels[item], self.masks[item],self.matrixs, \
                self.qm_atom[item],self.qm_bond[item], self.BE_matrix_list[item]

    def __len__(self):
        return len(self.smiles)

#将量子力学描述符信息嵌入到分子的原子和键特征中   accuracy is low
class USPTODataset_matrix3(object):
    def __init__(self, args,  load=True, log_every=1000):
        df = pd.read_csv('%s/labeled_data.csv' % args.data_dir)
        self.train_ids = df.index[df['Split'] == 'train'].values
        self.val_ids = df.index[df['Split'] == 'val'].values
        self.test_ids = df.index[df['Split'] == 'test'].values
        self.smiles = df['Products'].tolist()
        self.masks = df['Mask'].tolist()
        self.labels = [eval(t) for t in df['Labels']]

        self.matrixs = None
        qm_path='./data/USPTO_50K/uspto50k_std_qmugs.csv'
        qmdf=pd.read_csv(qm_path,header=0)
        self.molqm=qmdf.loc[:,['TOTAL_ENERGY','enthalpy','HOMO','LUMO','HOMO_LUMO_gap']].values


        self.cache_file_path1 = './data/saved_graphs/%s_molgraph.pkl' % args.dataset

        self._pre_process( load, log_every)

    def _pre_process(self,  load, log_every):

        print('Loading previously saved dgl graphs...')


        with open('./data/qm_desc.pkl', 'rb') as file1:
            self.qm_atom,self.qm_bond=pickle.load(file1)

        print('Processing dgl graphs from scratch...')
        self.mol_graphs = []

        for i, s in enumerate(self.smiles):
            if (i + 1) % log_every == 0:
                print('\rProcessing molecule %d/%d' % (i+1, len(self.smiles)), end='', flush=True)
            mol_graphs_list = []
            mol=Chem.MolFromSmiles(s)
            mol_graph=MolGraph2(mol,self.qm_atom[i],self.qm_bond[i])

            mol_graphs_list.append(mol_graph)
            self.mol_graphs.append(mol_graphs_list)



    def __getitem__(self, item):
        return self.smiles[item], self.mol_graphs[item],self.labels[item], self.masks[item],self.matrixs,self.qm_atom[item],self.qm_bond[item],self.molqm[item,:]

    def __len__(self):
        return len(self.smiles)

class USPTODataset_test2(object):
    def __init__(self, args,load=True, log_every=1000):
        df = pd.read_csv('./data/%s/canonicalized_test.csv' % args.dataset)
        df2=pd.read_csv('./data/%s/preprocessed_test.csv' % args.dataset,header=0)
        self.labels=[eval(t) for t in df2['Labels']]
        self.rxns = df['reactants>reagents>production'].tolist()
        self.simles_map = [rxn.split('>>')[-1] for rxn in self.rxns]
        self.rxns = [canonicalize_rxn(rxn) for rxn in self.rxns]
        self.smiles = [rxn.split('>>')[-1] for rxn in self.rxns]
        self.cache_file_path = './data/saved_graphs/%s_test_molgraph.pkl' % args.dataset
        self.classes = df['class'].tolist()
        self.use_BE = args.BE_matrix
        self.BE_matrix_list = []
        self.matrixs = []
        # self.emb_1d, self.emb_2d = [], []
        self.use_class = args.use_class
        self._pre_process( load, log_every)


    def _pre_process(self, load, log_every):

        print('Loading previously saved dgl graphs...')

        with open('./data/test_qm_desc.pkl', 'rb') as file1:
            self.qm_atom, self.qm_bond = pickle.load(file1)

        print('Processing dgl graphs from scratch...')
        self.mol_graphs = []

        if self.use_BE:
            for i, s in enumerate(self.simles_map):
                if (i + 1) % log_every == 0:
                    print('\rProcessing molecule %d/%d' % (i + 1, len(self.smiles)), end='', flush=True)
                pro_matrix = get_BE_matrix(s)
                self.BE_matrix_list.append(pro_matrix)
                # matrixs = Molmatrix(s)
                # self.matrixs.append(matrixs)
            with open('./data/test_matrixs.pkl', 'rb') as file2:
                self.matrixs = pickle.load(file2)

            # with open('./data/USPTO_50K/USPTO_50K_MolMVCEmb.pkl', 'rb') as file3:
            #     emb_1d, emb_2d = pickle.load(file3)
            #     self.emb_1d, self.emb_2d = emb_1d[45005:], emb_2d[45005:]

        for i, s in enumerate(self.smiles):
            if (i + 1) % log_every == 0:
                print('\rProcessing molecule %d/%d' % (i + 1, len(self.smiles)), end='', flush=True)
            mol_graphs_list = []
            mol = Chem.MolFromSmiles(s)
            mol_graph = MolGraph(mol)

            mol_graphs_list.append(mol_graph)
            self.mol_graphs.append(mol_graphs_list)

    def __getitem__(self, item):
        if self.use_class:
            return self.smiles[item], self.mol_graphs[item], self.rxns[item], self.labels[item], self.matrixs[item], \
            self.qm_atom[item], self.qm_bond[item],self.classes[item], self.BE_matrix_list[item]
        else:
            return self.smiles[item], self.mol_graphs[item],self.rxns[item], self.labels[item], self.matrixs[item],  \
                self.qm_atom[item],self.qm_bond[item], self.BE_matrix_list[item]
        #return self.smiles[item], self.mol_graphs[item], self.rxns[item],self.labels[item],self.classes[item],self.qm_atom[item],self.qm_bond[item]

    def __len__(self):
            return len(self.smiles)


class USPTODataset_test_mit(object):
    def __init__(self, args,load=True, log_every=2000):
        df2=pd.read_csv('./data/%s/preprocessed_test.csv' % args.dataset,header=0)
        df = pd.read_csv('./data/USPTO_MIT/labeled_data.csv')
        df= df[df['Split'] == 'test']


        self.labels=[eval(t) for t in df2['Labels']]
        self.use_BE = args.BE_matrix
        self.BE_matrix_list = []
        self.matrixs = None

        self.masks = df['Mask'].tolist()
        self.smiles = df['Products'].to_list()
        self.cache_file_path = './data/saved_graphs/%s_test_molgraph.pkl' % args.dataset
        # self.classes = df['class'].tolist()
        self._pre_process( load, log_every)


    def _pre_process(self, load, log_every):

        print('Loading previously saved dgl graphs...')

        with open('./data/USPTO_MIT/test_qm_desc.pkl', 'rb') as file1:
            self.qm_atom, self.qm_bond = pickle.load(file1)

        print('Processing dgl graphs from scratch...')
        self.mol_graphs = []

        for i, s in enumerate(self.smiles):
            if (i + 1) % log_every == 0:
                print('\rProcessing molecule %d/%d' % (i + 1, len(self.smiles)), end='', flush=True)

            mol_graphs_list = []
            mol = Chem.MolFromSmiles(s)
            mol_graph = MolGraph(mol)
            if self.use_BE:
                pro_matrix = get_BE_matrix2(s)
                self.BE_matrix_list.append(pro_matrix)
            mol_graphs_list.append(mol_graph)
            self.mol_graphs.append(mol_graphs_list)

            # self.mol_graphs.append(mol)

    def __getitem__(self, item):

        return self.smiles[item], self.mol_graphs[item], self.labels[item], self.masks[item], self.matrixs, \
            self.qm_atom[item], self.qm_bond[item], self.BE_matrix_list[item]

    def __len__(self):
        return len(self.smiles)

# if __name__ == '__main__':
#     dataset = USPTODataset_matrix2(args=None, load=True, log_every=1000)