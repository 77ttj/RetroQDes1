from argparse import ArgumentParser

import torch
import sklearn
import torch.nn as nn
import os
from utils_ab import *
from get_edit import write_edits,write_edits2
from chemprop.models.model import MoleculeModel


def main(args):
    model_name = 'Retro_model_cycle5.pth'
    args.model_path = './models/USPTO50K_molqm_fastbatt_20260611_900_/%s' % model_name

    args.data_dir = './data/%s' % args.dataset
    args.result_path = './outputs/raw_prediction/USPTO50K_molqm_fastbatt_20260611_900_%s' % model_name.replace('.pth', '.txt')
    mkdir_p('./outputs')
    mkdir_p('./outputs/raw_prediction')
    args = get_configure(args)
    args = get_site_templates(args)
    # test_loader = load_dataloader2(args)
    if os.path.exists(args.model_path):
        model = MoleculeModel(args)
        model=model.to(args.device)
        if 'cycle' in model_name:
            checkpoint = torch.load(args.model_path, map_location=args.device)
            model_state_dict = checkpoint['model_state_dict'] #使用cycle模型
            model.load_state_dict(model_state_dict)
        else:
            model.load_state_dict(torch.load(args.model_path, map_location=args.device))
    else:
        print('model path is not exits!')
        return
    test_loader = load_dataloader2(args)
    write_edits(args, model, test_loader)
    return


if __name__ == '__main__':
    parser = ArgumentParser('LocalRetro training arguementws')
    parser.add_argument('-g', '--gpu', default='cuda:2', help='GPU device to use')
    parser.add_argument('-d', '--dataset', default='USPTO_50K', help='Dataset to use')
    parser.add_argument('--BE_matrix', default=True, help='BE matrix to use')
    parser.add_argument('-c', '--config', default='default_config.json', help='Configuration of model')
    parser.add_argument('-b', '--batch-size', type=int, default=32, help='Batch size of dataloader')
    parser.add_argument('-nw', '--num-workers', type=int, default=2, help='Number of processes for data loading')
    parser.add_argument('-k', '--top_num', default=100, help='Num. of predictions to write')
    parser.add_argument('-pe', '--print-every', type=int, default=20,
                        help='Print the training progress every X mini-batches')
    parser.add_argument('--hidden_size', type=int, default=900, help='Print the training progress every X mini-batches')
    parser.add_argument('--use_class', type=bool, default=False,
                        help='Print the training progress every X mini-batches')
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
    parser.add_argument('--bond_attention', type=bool, default=False)
    parser.add_argument('--bond_fast_attention', type=bool, default=True)
    parser.add_argument('--no_features_scaling', type=bool, default=True)
    parser.add_argument('--f_scale', type=float, default=0.2, help='The scale of matrices added the attention weight')
    parser.add_argument('--overwrite_default_atom_features', type=bool, default=False)
    parser.add_argument('--overwrite_default_bond_features', type=bool, default=False)
    parser.add_argument('--use_input_features', type=bool, default=True)
    parser.add_argument('--number_of_molecules', type=int, default=1)
    parser.add_argument('--mpn_shared', type=bool, default=False)
    parser.add_argument('--atom_messages', type=bool, default=False)
    parser.add_argument('--undirected', type=bool, default=False)
    parser.add_argument('--distance', type=bool, default=True)
    parser.add_argument('--adjacency', type=bool, default=True)
    parser.add_argument('--coulomb', type=bool, default=True)
    parser.add_argument('--normalize_matrices', type=bool, default=True)

    args = parser.parse_args()
    args.mode = 'test'
    args.device = torch.device(args.gpu) if torch.cuda.is_available() else torch.device('cpu')
    print('Using device %s' % args.device)
    main(args)