from argparse import ArgumentParser

import torch
import sklearn
import torch.nn as nn
import os
from utils_ab import *
from get_edit import write_edits,write_edits_mit
from chemprop.models.model import MoleculeModel
from collections import OrderedDict
# import os; os.environ["CUDA_LAUNCH_BLOCKING"] = "0"

def main(args):
    model_name = 'Retro_model_MIT_cycle5.pth'
    args.model_path = './models/USPTOMIT_molqm_batt260521/%s' % model_name

    args.data_dir = './data/%s' % args.dataset
    args.result_path = './outputs/raw_prediction/USPTOMIT_molqm_batt260521_%s' % model_name.replace('.pth', '.txt')
    mkdir_p('./outputs')
    mkdir_p('./outputs/raw_prediction')
    args = get_configure(args)
    args = get_site_templates(args)
    state_dict = torch.load(args.model_path)  # 模型可以保存为pth文件，也可以为pt文件。
    # create new OrderedDict that does not contain module.
    new_state_dict = OrderedDict()
    state_dict_item = state_dict['model_state_dict'].items()
    for k, v in state_dict_item:
        name = k[7:]  # remove module.
        new_state_dict[name] = v  # 新字典的key值对应的value为一一对应的值。
    if os.path.exists(args.model_path):
        model = MoleculeModel(args)
        model=model.to(args.device)
        if 'cycle' in model_name:
            # checkpoint = torch.load(args.model_path, map_location=args.device)
            # model_state_dict = checkpoint['model_state_dict'] #使用cycle模型
            model.load_state_dict(new_state_dict)
        else:
            model.load_state_dict(torch.load(args.model_path, map_location=args.device))
        # km=torch.load(args.model_path, map_location=args.device)
        # model_state_dict = km['model_state_dict']
        # model.load_state_dict(new_state_dict) #use cycle to load state_dict
        # model.load_state_dict(state_dict['model_state_dict'])
    else:
        print('model path is not exits!')
        return
    test_loader = load_dataloader_mit(args)
    write_edits_mit(args, model, test_loader)
    return


if __name__ == '__main__':
    parser = ArgumentParser('LocalRetro training arguements')
    parser.add_argument('-g', '--gpu', default='cuda:2', help='GPU device to use')
    parser.add_argument('--BE_matrix', default=True, help='BE matrix to use')
    parser.add_argument('-d', '--dataset', default='USPTO_MIT', help='Dataset to use')
    parser.add_argument('-c', '--config', default='default_config.json', help='Configuration of model')
    parser.add_argument('-b', '--batch-size', type=int, default=32, help='Batch size of dataloader')
    parser.add_argument('-nw', '--num-workers', type=int, default=2, help='Number of processes for data loading')
    parser.add_argument('-k', '--top_num', default=100, help='Num. of predictions to write')
    parser.add_argument('-pe', '--print-every', type=int, default=20,
                        help='Print the training progress every X mini-batches')
    parser.add_argument('--hidden_size', type=int, default=900, help='The hidden size of the layer')
    parser.add_argument('--use_class', type=bool, default=False,
                        help='Print the training progress every X mini-batches')
    parser.add_argument('--node_out_feats', type=int, default=600,
                        help='Print the training progress every X mini-batches')
    parser.add_argument('--num_heads', type=int, default=6, help='The number of attention heads')
    parser.add_argument('--activation', default='ReLU')
    parser.add_argument('--depth', type=int, default=6, help='The depth of MPNN')
    parser.add_argument('--bias', type=bool, default=False)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--featurizer', type=bool, default=False,
                        help='Whether to visualize')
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
    print('Using device %s' % args.device)
    main(args)