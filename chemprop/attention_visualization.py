import argparse
import os

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem.Draw import SimilarityMaps
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from chemprop.nn_utils import index_select_ND
from dataset_ab2 import BatchMolGraph, MolGraph


def visualize_atom_attention(viz_dir: str,
                             smiles: str,
                             num_atoms: int,
                             attention_weights: torch.FloatTensor):
    """
    Saves figures of attention maps between atoms. Note: works on a single molecule, not in batch
    :param viz_dir: Directory in which to save attention map figures.
    :param smiles: Smiles string for molecule.
    :param num_atoms: The number of atoms in this molecule.
    :param attention_weights: A num_atoms x num_atoms PyTorch FloatTensor containing attention weights.
    """
    if type(smiles) == str:
        mol_name = smiles
        print('Saving {0} ({1} atoms)'.format(smiles, num_atoms))
        mol = Chem.MolFromSmiles(smiles)
    else:
        mol = smiles.smiles_batch[0]
        mol_name = Chem.MolToSmiles(smiles.smiles_batch[0])
        # mol_name = "O=C(NC1=CC=C(C(F)(F)F)C=C1)C1=NC=CC(OC2=CC=CC=C2)=C1"
        print('Saving Similarity map of molecule: {0} ({1} atoms)'.format(
            mol_name, num_atoms))

    smiles_viz_dir = viz_dir
    os.makedirs(smiles_viz_dir, exist_ok=True)
    atomSum_weights = np.zeros(901)

    # attention_weights = (attention_weights[4] + attention_weights[5]) / 2

    for a in range(num_atoms):
        a_weights = attention_weights[a].cpu().data.numpy()
        atomSum_weights += a_weights

    Amean_weight = atomSum_weights / num_atoms

    nanMean = np.nanmean(Amean_weight)

    save_path = os.path.join(
        smiles_viz_dir, f'{mol_name.replace("/", "")}.png')
    print(list(Amean_weight-nanMean))
    fig = SimilarityMaps.GetSimilarityMapFromWeights(mol, Amean_weight-nanMean,
                                                     alpha=0.3,
                                                     size=(300, 300))

    fig.savefig(save_path, bbox_inches='tight', dpi=300)
    plt.close(fig)


# Todo
def visualize_bond_attention(viz_dir: str,
                             mol_graph: None,
                             depth: int,
                             attention_weights: torch.FloatTensor):
    """
    Saves figures of attention maps between bonds.
    :param viz_dir: Directory in which to save attention map figures.
    :param mol_graph: BatchMolGraph containing a batch of molecular graphs.
    :param attention_weights: A num_bonds x num_bonds PyTorch FloatTensor containing attention weights.
    :param depth: The current depth (i.e. message passing step).
    """
    for i in range(mol_graph.n_mols):
        smiles = mol_graph.smiles_batch[i]

        if type(smiles) == str:
            mol = Chem.MolFromSmiles(smiles)
        else:
            mol = smiles

        for atom in mol.GetAtoms():
            atom_idx = atom.GetIdx()  # 原子编号(0开始)
            atomic_num = atom.GetAtomicNum()  # 原子序数
            symbol = atom.GetSymbol()  # 元素符号
            print(f"原子索引:{atom_idx}, 元素:{symbol}, 原子序数:{atomic_num}")

        smiles_viz_dir = os.path.join(viz_dir, 'Bond')
        os.makedirs(smiles_viz_dir, exist_ok=True)

        a_start, a_size = mol_graph.a_scope[i]
        b_start, b_size = mol_graph.b_scope[i]
        atomSum_weights = np.zeros(a_size)

        for b in range(b_start-1, b_start + b_size-1):

            a1 = mol_graph.b2a[b].item() - a_start
            a2 = mol_graph.b2a[mol_graph.b2revb[b]].item() - a_start

            b_weights = attention_weights[i][b].cpu().data  # 1 x num_bonds

            a2b = mol_graph.a2b[a_start: a_start + a_size].cpu().data

            a_weights = index_select_ND(b_weights, a2b)
            a_weights = a_weights.sum(dim=1)
            a_weights = a_weights.cpu().data.numpy()
            atomSum_weights += a_weights
        Amean_weight = atomSum_weights / a_size
        # Amean_weight = pd.read_csv(
        #     "Amean_weight.csv",
        #     header=None,
        # ).iloc[:, 1:]
        # Amean_weight = Amean_weight.values.tolist()
        nanMean = np.nanmean(Amean_weight)
        # print(list(nanMean))
        save_path = os.path.join(
            smiles_viz_dir, f'{Chem.MolToSmiles(mol)}2.png')

        fig = SimilarityMaps.GetSimilarityMapFromWeights(mol, Amean_weight-nanMean,
                                                         colorMap=cm.bwr,
                                                         contourLines=10,
                                                         alpha=0.5,
                                                         size=(400, 400),
                                                         colors='lightgray',  # 将等高线颜色改为浅灰色 (也可以用 '#E0E0E0')
                                                         linewidths=0.5
                                                         )
        fig.savefig(save_path, bbox_inches='tight', dpi=300)

if __name__ == '__main__':
    smiles = ['O=C(NC1=CC=C(C(F)(F)F)C=C1)C1=NC=CC(OC2=CC=CC=C2)=C1']
    mols = [Chem.MolFromSmiles(smile) for smile in smiles]

    mol_g = [MolGraph(mol) for mol in mols]
    mol_graph = BatchMolGraph(mol_g)
    # attention_weights = [torch.rand(mol_graph.n_bonds, 901) for _ in range(len(mols))]
    attention_weights = pd.read_csv('att2_2.csv', header=None)
    attention_weights = [torch.from_numpy(attention_weights.iloc[:, 1:].to_numpy())]
    # visualize_atom_attention('graph_viz', mol_graph, mol_graph.n_atoms, attention_weights[0])
    visualize_bond_attention('graph_viz', mol_graph, None, attention_weights)