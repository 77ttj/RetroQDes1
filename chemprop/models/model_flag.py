from typing import List, Union

import numpy as np
from rdkit import Chem
import torch
import torch.nn as nn

from .mpn_flag import MPN,MPN2
from chemprop.args import TrainArgs
from chemprop.features import BatchMolGraph
from chemprop.nn_utils import get_activation_function, initialize_weights


class MoleculeModel(nn.Module):
    """A :class:`MoleculeModel` is a model which contains a message passing network following by feed-forward layers."""

    def __init__(self, args: TrainArgs, featurizer: bool = False):
        """
        :param args: A :class:`~chemprop.args.TrainArgs` object containing model arguments.
        :param featurizer: Whether the model should act as a featurizer, i.e., outputting the
                           learned features from the last layer prior to prediction rather than
                           outputting the actual property predictions.
        """
        super(MoleculeModel, self).__init__()


        self.featurizer = featurizer

        self.create_encoder(args)
        self.create_ffn(args)

        initialize_weights(self)

    def create_encoder(self, args: TrainArgs) -> None:
        """
        Creates the message passing encoder for the model.

        :param args: A :class:`~chemprop.args.TrainArgs` object containing model arguments.
        """
        self.encoder = MPN(args)

    def create_ffn(self, args) -> None:
        """
        Creates the feed-forward layers for the model.

        :param args: A :class:`~chemprop.args.TrainArgs` object containing model arguments.
        """

        activation = get_activation_function(args.activation)

        alinear_dim=args.hidden_size
        blinear_dim=args.hidden_size
        # Create FFN layers
        if args.use_input_features:
            alinear_dim+=4
            blinear_dim+=2
        self.atom_linear = nn.Sequential(
            nn.Linear(alinear_dim, args.node_out_feats),
            activation,
            nn.Dropout(0.2),
            nn.Linear(args.node_out_feats, args.AtomTemplate_n + 1))
        self.bond_linear = nn.Sequential(
            nn.Linear(blinear_dim, args.node_out_feats),
            activation,
            nn.Dropout(0.2),
            nn.Linear(args.node_out_feats, args.BondTemplate_n + 1))



    def featurize(self,
                  batch: Union[List[str], List[Chem.Mol], BatchMolGraph],
                  features_batch: List[np.ndarray] = None,
                  mol_adj_batch: List[np.ndarray] = None,
                  mol_dist_batch: List[np.ndarray] = None,
                  mol_clb_batch: List[np.ndarray] = None) -> torch.FloatTensor:
        """
        Computes feature vectors of the input by running the model except for the last layer. (MPNEncoder + FFN[:-1])

        return: The feature vectors computed by the :class:`MoleculeModel`.
        """
        return self.ffn[:-1](self.encoder(batch, features_batch, mol_adj_batch,
                                          mol_dist_batch, mol_clb_batch))

    def fingerprint(self,
                    batch: Union[List[str], List[Chem.Mol], BatchMolGraph],
                    features_batch: List[np.ndarray] = None,
                    mol_adj_batch: List[np.ndarray] = None,
                    mol_dist_batch: List[np.ndarray] = None,
                    mol_clb_batch: List[np.ndarray] = None) -> torch.FloatTensor:
        """
        Encodes the fingerprint vectors of the input molecules by passing the inputs through the MPNN and returning
        the latent representation before the FFNN. (MPNEncoder)

        return: The fingerprint vectors calculated through the MPNN.
        """
        return self.encoder(batch, features_batch, mol_adj_batch, mol_dist_batch, mol_clb_batch)

    def forward(self,
                batch: Union[List[str], List[Chem.Mol], BatchMolGraph],
                features_batch: List[np.ndarray] = None,
                mol_adj_batch: List[np.ndarray] = None,
                mol_dist_batch: List[np.ndarray] = None,
                mol_clb_batch: List[np.ndarray] = None,
                perturb=None) -> torch.FloatTensor:
        """
        Runs the :class:`MoleculeModel` on input.

        :return: The output of the :class:`MoleculeModel`, which is either property predictions
                 or molecule features if :code:`self.featurizer=True`.
        """
        if self.featurizer:
            return self.featurize(batch, features_batch, mol_adj_batch,
                                  mol_dist_batch, mol_clb_batch)

        atom_hiddens,bond_hiddens =self.encoder(batch, features_batch, mol_adj_batch,
                                       mol_dist_batch, mol_clb_batch,perturb)

        # Don't apply sigmoid during training b/c using BCEWithLogitsLoss
        atom_output=self.atom_linear(atom_hiddens)
        bond_output=self.bond_linear(bond_hiddens)

        return atom_output,bond_output
