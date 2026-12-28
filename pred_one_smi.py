
import os
import ast
import copy

from functools import lru_cache
from chemprop.models.model import MoleculeModel
from argparse import ArgumentParser
from LocalTemplate.template_decoder import *

from utils_ab import *
import pickle
from qmdesc import ReactivityDescriptorHandler
from tqdm import tqdm
from qm_scaler import *

# ============================================================
# Cache QM descriptor prediction model
# ============================================================

@lru_cache(maxsize=1)
def get_qm_handler():

    print("[INFO] Initializing QM descriptor handler...")

    handler = ReactivityDescriptorHandler()

    return handler

# ============================================================
# Cache QM scalers
# ============================================================

@lru_cache(maxsize=1)
def get_qm_scalers():

    print("[INFO] Loading QM scalers...")

    with open("./data/scalers.pkl", "rb") as f:

        scalers = pickle.load(f)

    return scalers

# ============================================================
# Cache QM descriptors for individual molecules
# ============================================================

@lru_cache(maxsize=1024)
def get_cached_qmdesc(smiles):

    # Reuse QM prediction model
    handler = get_qm_handler()

    # Reuse fitted scalers
    scalers = get_qm_scalers()

    # Predict QM descriptors
    result = handler.predict(smiles)

    df = pd.DataFrame([result])

    # Check invalid descriptors
    invalid = check_chemprop_out(df)

    if invalid:

        raise ValueError(
            f"Invalid QM descriptors: {smiles}"
        )

    # Normalize QM descriptors
    df, _ = min_max_normalize(
        df,
        scalers=scalers
    )

    return df.iloc[0]


def get_qmdesc(sets,smiles,normalize=True,in_train=True):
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


# def output2edit(out, top_num):
#     class_n = out.size(-1)
#     readout = out.cpu().detach().numpy()
#     readout = readout.reshape(-1)
#     output_rank = np.flip(np.argsort(readout))
#     output_rank = [r for r in output_rank if get_id_template(r, class_n)[1] != 0][:top_num]
#
#     selected_edit = [get_id_template(a, class_n) for a in output_rank]
#     selected_proba = [readout[a] for a in output_rank]
#
#     return selected_edit, selected_proba

def output2edit(out, top_num):

    class_n = out.size(-1)

    scores = out.detach().cpu().numpy().reshape(-1)

    # Descending ranking
    rank = np.argsort(scores)[::-1]

    # Remove class 0 by vectorized filtering
    rank = rank[rank % class_n != 0]

    # Keep Top-K
    rank = rank[:top_num]

    selected_edit = [

        (
            int(idx // class_n),
            int(idx % class_n)
        )

        for idx in rank
    ]

    selected_proba = list(scores[rank])

    return selected_edit, selected_proba

# def combined_edit(atom_out, bond_out, top_num):
#     edit_id_a, edit_proba_a = output2edit(atom_out, top_num)
#     edit_id_b, edit_proba_b = output2edit(bond_out, top_num)
#     edit_id_c = edit_id_a + edit_id_b
#     edit_type_c = ['a'] * top_num + ['b'] * top_num
#     edit_proba_c = edit_proba_a + edit_proba_b
#     edit_rank_c = np.flip(np.argsort(edit_proba_c))[:top_num]
#     edit_type_c = [edit_type_c[r] for r in edit_rank_c]
#     edit_id_c = [edit_id_c[r] for r in edit_rank_c]
#     edit_proba_c = [edit_proba_c[r] for r in edit_rank_c]
#
#     return edit_type_c, edit_id_c, edit_proba_c

def combined_edit(atom_out, bond_out, top_num):

    edit_id_a, edit_proba_a = output2edit(
        atom_out,
        top_num
    )

    edit_id_b, edit_proba_b = output2edit(
        bond_out,
        top_num
    )

    edit_id_c = edit_id_a + edit_id_b

    edit_type_c = (
        ["a"] * len(edit_id_a)
        + ["b"] * len(edit_id_b)
    )

    edit_proba_c = edit_proba_a + edit_proba_b

    edit_rank_c = np.argsort(
        edit_proba_c
    )[::-1][:top_num]

    return (

        [edit_type_c[i] for i in edit_rank_c],

        [edit_id_c[i] for i in edit_rank_c],

        [edit_proba_c[i] for i in edit_rank_c]
    )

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

#2026/12/19 new

# ============================================================
# Load and cache reaction templates
# ============================================================

@lru_cache(maxsize=1)
def load_reaction_templates(data_dir):

    print("[INFO] Loading reaction templates...")

    atom_templates = pd.read_csv(
        os.path.join(data_dir, "atom_templates.csv")
    )

    bond_templates = pd.read_csv(
        os.path.join(data_dir, "bond_templates.csv")
    )

    template_infos = pd.read_csv(
        os.path.join(data_dir, "template_infos.csv")
    )

    # Atom templates
    atom_template_dict = dict(
        zip(
            atom_templates["Class"],
            atom_templates["Template"]
        )
    )

    # Bond templates
    bond_template_dict = dict(
        zip(
            bond_templates["Class"],
            bond_templates["Template"]
        )
    )

    # Template information
    template_info_dict = {}

    for row in template_infos.itertuples(index=False):

        template_info_dict[row.Template] = {

            "edit_site": ast.literal_eval(row.edit_site),

            "change_H": ast.literal_eval(row.change_H),

            "change_C": ast.literal_eval(row.change_C),

            "change_S": ast.literal_eval(row.change_S)
        }

    return {

        "atom_templates": atom_template_dict,

        "bond_templates": bond_template_dict,

        "template_infos": template_info_dict
    }

# def get_k_predictions(input_pred):
#     atom_templates = pd.read_csv('./data/USPTO_50K_new/atom_templates.csv')
#     bond_templates = pd.read_csv('./data/USPTO_50K_new/bond_templates.csv' )
#     template_infos = pd.read_csv('./data/USPTO_50K_new/template_infos.csv')
#     raw_prediction = input_pred
#     all_prediction = defaultdict(list)
#     class_prediction = []
#     args={}
#     args['atom_templates'] = {atom_templates['Class'][i]: atom_templates['Template'][i] for i in
#                               atom_templates.index}
#     args['bond_templates'] = {bond_templates['Class'][i]: bond_templates['Template'][i] for i in
#                               bond_templates.index}
#     args['template_infos'] = {template_infos['Template'][i]: {'edit_site': eval(template_infos['edit_site'][i]),
#                                                               'change_H': eval(template_infos['change_H'][i]),
#                                                               'change_C': eval(template_infos['change_C'][i]),
#                                                               'change_S': eval(template_infos['change_S'][i])} for i in
#                               template_infos.index}
#     product = raw_prediction[0]
#     predictions = raw_prediction[1:]
#     for prediction in predictions:
#         mol, pred_site, template, template_info, score = read_prediction(product, prediction,
#                                                                          args['atom_templates'],
#                                                                          args['bond_templates'],
#                                                                          args['template_infos'], raw=True)
#         local_template = '>>'.join(['(%s)' % smarts for smarts in template.split('_')[0].split('>>')])
#         # decoded_smiles = decode_localtemplate(mol, pred_site, local_template, template_info)
#         try:
#             decoded_smiles = decode_localtemplate(mol, pred_site, local_template, template_info)
#             if decoded_smiles == None or str((decoded_smiles, score)) in all_prediction:
#                 continue
#         except Exception as e:
#             print (e)
#             continue
#         if '.' in decoded_smiles:
#             str_list = sorted(decoded_smiles.strip().split('.'))
#             mols=[]
#             for smi in str_list:
#                 mol =Chem.MolFromSmiles(smi)
#                 mols.append(mol)
#             if None in mols:
#                 print('valid smiles:', str_list)
#                 continue
#             all_prediction['.'.join(str_list)].append((score,local_template))
#         else:
#             mol=Chem.MolFromSmiles(decoded_smiles)
#             if mol:
#                 all_prediction[decoded_smiles].append((score, local_template))
#             else:
#                 print('valid smiles:',decoded_smiles)
#
#
#         if len(all_prediction) >= 50:
#             break
#     return all_prediction

def get_k_predictions(
    input_pred,
    data_dir="./data/USPTO_50K_new"
):

    # Reuse reaction templates
    templates = load_reaction_templates(data_dir)

    atom_templates = templates["atom_templates"]

    bond_templates = templates["bond_templates"]

    template_infos = templates["template_infos"]

    all_prediction = defaultdict(list)

    product = input_pred[0]

    predictions = input_pred[1:]

    for prediction in predictions:

        mol, pred_site, template, template_info, score = (
            read_prediction(
                product,
                prediction,
                atom_templates,
                bond_templates,
                template_infos,
                raw=True
            )
        )

        local_template = ">>".join(
            [
                "(%s)" % smarts
                for smarts in template.split("_")[0].split(">>")
            ]
        )

        try:

            decoded_smiles = decode_localtemplate(
                mol,
                pred_site,
                local_template,
                template_info
            )

            if decoded_smiles is None:
                continue

        except Exception as e:

            print(e)
            continue

        # Validate decoded reactants
        reactants = sorted(
            decoded_smiles.strip().split(".")
        )

        if any(
            Chem.MolFromSmiles(smi) is None
            for smi in reactants
        ):
            continue

        reactant_smiles = ".".join(reactants)

        all_prediction[reactant_smiles].append(
            (score, local_template)
        )

        if len(all_prediction) >= 50:
            break

    return all_prediction

def merge(reactant_d):
    if not reactant_d:
        return [], [], []

    ret = []
    for reactant, l in reactant_d.items():
        ss, ts = zip(*l)
        ret.append((reactant, sum(ss), list(ts)[0]))
    reactants, scores, templates = zip(*sorted(ret,key=lambda item : item[1], reverse=True))
    return list(reactants), list(scores), list(templates)



# def write_one_edits(args, model, smi_data):
#     model.eval()
#
#     with torch.no_grad():
#
#         bg, qms = smi_data
#         smiles=bg[0][0]
#         batch_atom_logits, batch_bond_logits = model(bg,qms)
#
#         batch_atom_logits = nn.Softmax(dim = 1)(batch_atom_logits)
#         batch_bond_logits = nn.Softmax(dim = 1)(batch_bond_logits)
#
#         atom_logits = batch_atom_logits
#         bond_logits = batch_bond_logits
#         atom_logits, bond_logits = mask_prediction(smiles, atom_logits, bond_logits, args.site_templates)
#         pred_types, pred_sites, pred_scores = combined_edit(atom_logits, bond_logits, args.top_num)
#         raw_predictions=[smiles]+[(pred_types[i], pred_sites[i][0], pred_sites[i][1], round(pred_scores[i],3)) for i in range(args.top_num)]
#     results=get_k_predictions(raw_predictions)
#     reactants, scores, templates = merge(results)
#     # print (reactants)
#     # print(templates)
#     return reactants, scores, templates

def write_one_edits(args, model, smi_data):

    with torch.no_grad():

        bg, qms = smi_data

        smiles = bg[0][0]

        # Model inference
        atom_logits, bond_logits = model(bg, qms)

        # Softmax
        atom_logits = torch.softmax(
            atom_logits,
            dim=1
        )

        bond_logits = torch.softmax(
            bond_logits,
            dim=1
        )

        # Site masking
        atom_logits, bond_logits = mask_prediction(
            smiles,
            atom_logits,
            bond_logits,
            args.site_templates
        )

        # Top-K prediction
        pred_types, pred_sites, pred_scores = combined_edit(
            atom_logits,
            bond_logits,
            args.top_num
        )

        raw_predictions = [smiles]

        for pred_type, pred_site, score in zip(
            pred_types,
            pred_sites,
            pred_scores
        ):

            raw_predictions.append(
                (
                    pred_type,
                    pred_site[0],
                    pred_site[1],
                    round(score, 3)
                )
            )

    # Decode templates
    results = get_k_predictions(
        raw_predictions,
        data_dir=args.data_dir
    )

    # Merge duplicated reactants
    return merge(results)

# ============================================================
# Initialize and cache the one-step retrosynthesis model
# ============================================================

@lru_cache(maxsize=1)
def initialize_model():
# def inputs(smi, expansion_topk):
    parser = ArgumentParser('model training arguements')
    parser.add_argument('-g', '--gpu', default='cuda:1', help='GPU device to use')
    parser.add_argument('--BE_matrix', default=True, help='BE matrix to use')
    parser.add_argument('-d', '--dataset', default='USPTO_50K_new', help='Dataset to use')
    parser.add_argument('-c', '--config', default='default_config.json', help='Configuration of model')
    parser.add_argument('-b', '--batch-size', type=int, default=16, help='Batch size of dataloader')
    parser.add_argument('-nw', '--num-workers', type=int, default=8, help='Number of processes for data loading')
    parser.add_argument('-k', '--top_num', default=100, help='Num. of predictions to write')
    parser.add_argument('-pe', '--print-every', type=int, default=20,
                        help='Print the training progress every X mini-batches')
    parser.add_argument('--use_class', type=bool, default=False, help='Print the training progress every X mini-batches')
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

    # args = parser.parse_args()
    # args.top_num = expansion_topk
    # args.mode = 'test'
    # args.device = torch.device(args.gpu) if torch.cuda.is_available() else torch.device('cpu')
    #
    # model_name = 'RetroModel_49.pth'
    # args.model_path = './models/USPTO50K_new_molqm_batt_20260506_900/%s' % model_name
    #
    # args.data_dir = './data/%s' % args.dataset
    # args = get_configure(args)
    # args = get_site_templates(args)
    # model = MoleculeModel(args)
    # model = model.to(args.device)
    # # model.load_state_dict(torch.load(args.model_path, map_location=args.device)['model_state_dict'])
    #
    # smiles = [[smi]]
    # qmdesc = get_qmdesc('pred', smiles[0], in_train=False)
    # mol = Chem.MolFromSmiles(smiles[0][0])
    # num_atoms = mol.GetNumAtoms()
    #
    # num_bonds = mol.GetNumBonds()
    # qm_series = qmdesc.iloc[0]
    # partial_charge = torch.FloatTensor(qm_series['partial_charge'].reshape(-1, 1))[:num_atoms, :]
    # fukui_elec = torch.FloatTensor(qm_series['fukui_elec'].reshape(-1, 1))[:num_atoms, :]
    # fukui_neu = torch.FloatTensor(qm_series['fukui_neu'].reshape(-1, 1))[:num_atoms, :]
    # nmr = torch.FloatTensor(qm_series['NMR'].reshape(-1, 1))[:num_atoms, :]
    # bond_distance = qm_series['distance_matrix']  # 44,44
    # bond_order = qm_series['bond_order']
    # dist = np.zeros((num_bonds * 2, 1), dtype=float)
    # bond_od = np.zeros((num_bonds * 2, 1), dtype=float)
    #
    # for i in range(num_bonds):
    #     bond = mol.GetBondWithIdx(i)
    #     u = bond.GetBeginAtomIdx()
    #     v = bond.GetEndAtomIdx()
    #     dist[2 * i, :] = bond_distance[u, v]
    #     dist[2 * i + 1, :] = bond_distance[u, v]
    #     bond_od[2 * i, :] = bond_order[u, v]
    #     bond_od[2 * i + 1, :] = bond_order[u, v]
    # x_node = torch.cat((partial_charge, fukui_elec, fukui_neu, nmr), dim=1)  # num_atoms,4
    # qm_atom = x_node
    # qm_bond = torch.cat((torch.FloatTensor(dist), torch.FloatTensor(bond_od)), dim=1)
    # # qm = (qm_atom, qm_bond)
    # # import pickle as pkl
    # # with open("./data/USPTO_50K_new/new.pkl", "wb") as f:
    # #     pkl.dump(qm, f)
    #
    # smiles_data = (smiles, (qm_atom, qm_bond))
    # model.load_state_dict(torch.load(args.model_path, map_location=args.device))
    # reactants, scores, templates=write_one_edits(args, model, smiles_data)
    # return {'reactants':reactants,
    #             'scores' : scores,
    #             'template' : templates}


    args = parser.parse_args()

    args.mode = "test"

    args.device = (
        torch.device(args.gpu)
        if torch.cuda.is_available()
        else torch.device("cpu")
    )

    model_name = "RetroModel_49.pth"

    args.model_path = (
            "./models/"
            "USPTO50K_new_molqm_batt_20260506_900/"
            + model_name
    )

    args.data_dir = "./data/%s" % args.dataset

    # Model configuration
    args = get_configure(args)

    args = get_site_templates(args)

    print("=" * 60)
    print("[INFO] Initializing retrosynthesis model...")
    print("[INFO] Device:", args.device)
    print("[INFO] Model:", args.model_path)

    # Initialize model
    model = MoleculeModel(args)

    # Load model weights once
    state_dict = torch.load(
        args.model_path,
        map_location="cpu"
    )

    model.load_state_dict(state_dict)

    model = model.to(args.device)

    model.eval()

    # Load template dictionaries once
    load_reaction_templates(args.data_dir)

    print("[INFO] Model initialized successfully.")
    print("=" * 60)

    return args, model

# ============================================================
# Single-step retrosynthesis inference
# ============================================================

def inputs(smi, expansion_topk):

    # Reuse initialized model
    base_args, model = initialize_model()

    # Avoid modifying the cached configuration
    args = copy.copy(base_args)

    args.top_num = int(expansion_topk)

    if args.top_num <= 0:

        return {
            "reactants": [],
            "scores": [],
            "template": []
        }

    # Parse molecule
    mol = Chem.MolFromSmiles(smi)

    if mol is None:

        return {
            "reactants": [],
            "scores": [],
            "template": []
        }

    smiles = [[smi]]

    num_atoms = mol.GetNumAtoms()

    num_bonds = mol.GetNumBonds()

    # ========================================================
    # 1. QM descriptors
    # ========================================================

    qm_series = get_cached_qmdesc(smi)

    # ========================================================
    # 2. Atom-level QM features
    # ========================================================

    atom_features = np.column_stack([

        qm_series["partial_charge"].reshape(-1)[:num_atoms],

        qm_series["fukui_elec"].reshape(-1)[:num_atoms],

        qm_series["fukui_neu"].reshape(-1)[:num_atoms],

        qm_series["NMR"].reshape(-1)[:num_atoms]

    ])

    qm_atom = torch.as_tensor(
        atom_features,
        dtype=torch.float32
    )

    # ========================================================
    # 3. Bond-level QM features
    # ========================================================

    bond_distance = qm_series["distance_matrix"]

    bond_order = qm_series["bond_order"]

    bond_features = np.empty(
        (num_bonds, 2),
        dtype=np.float32
    )

    for bond in mol.GetBonds():

        i = bond.GetIdx()

        u = bond.GetBeginAtomIdx()

        v = bond.GetEndAtomIdx()

        bond_features[i, 0] = bond_distance[u, v]

        bond_features[i, 1] = bond_order[u, v]

    # Each bond corresponds to two directed edges
    bond_features = np.repeat(
        bond_features,
        repeats=2,
        axis=0
    )

    qm_bond = torch.from_numpy(bond_features)

    # ========================================================
    # 4. Prepare model input
    # ========================================================

    smiles_data = (
        smiles,
        (qm_atom, qm_bond)
    )

    # ========================================================
    # 5. Single-step prediction
    # ========================================================

    with torch.no_grad():

        reactants, scores, templates = write_one_edits(
            args,
            model,
            smiles_data
        )

    return {

        "reactants": reactants,

        "scores": scores,

        "template": templates
    }

if __name__ == '__main__':
    # parser = ArgumentParser('LocalRetro training arguements')
    # parser.add_argument('-g', '--gpu', default='cuda:2', help='GPU device to use')
    # parser.add_argument('--BE_matrix', default=False, help='BE matrix to use')
    # parser.add_argument('-d', '--dataset', default='USPTO_50K', help='Dataset to use')
    # parser.add_argument('-c', '--config', default='default_config.json', help='Configuration of model')
    # parser.add_argument('-b', '--batch-size', type=int, default=16, help='Batch size of dataloader')
    # parser.add_argument('-nw', '--num-workers', type=int, default=8, help='Number of processes for data loading')
    # parser.add_argument('-k', '--top_num', default=100, help='Num. of predictions to write')
    # parser.add_argument('-pe', '--print-every', type=int, default=20,
    #                     help='Print the training progress every X mini-batches')
    # parser.add_argument('--use_class', type=bool, default=False, help='Print the training progress every X mini-batches')
    # parser.add_argument('--hidden_size', type=int, default=900, help='Print the training progress every X mini-batches')
    # parser.add_argument('--node_out_feats', type=int, default=600,
    #                     help='Print the training progress every X mini-batches')
    # parser.add_argument('--num_heads', type=int, default=6, help='Print the training progress every X mini-batches')
    # parser.add_argument('--activation', default='ReLU')
    # parser.add_argument('--depth', type=int, default=6, help='Print the training progress every X mini-batches')
    # parser.add_argument('--bias', type=bool, default=False)
    # parser.add_argument('--dropout', type=float, default=0.1)
    # parser.add_argument('--featurizer', type=bool, default=False,
    #                     help='Print the training progress every X mini-batches')
    # parser.add_argument('--atom_attention', type=bool, default=False)
    # parser.add_argument('--bond_attention', type=bool, default=True)
    # parser.add_argument('--bond_fast_attention', type=bool, default=False)
    # parser.add_argument('--no_features_scaling', type=bool, default=True)
    # parser.add_argument('--f_scale', type=float, default=0.45, help='The scale of matrices added the attention weight')
    # parser.add_argument('--overwrite_default_atom_features', type=bool, default=False)
    # parser.add_argument('--overwrite_default_bond_features', type=bool, default=False)
    # parser.add_argument('--use_input_features', type=bool, default=True)
    # parser.add_argument('--number_of_molecules', type=int, default=1)
    # parser.add_argument('--mpn_shared', type=bool, default=False)
    # parser.add_argument('--atom_messages', type=bool, default=False)
    # parser.add_argument('--undirected', type=bool, default=False)
    # parser.add_argument('--distance', type=bool, default=False)
    # parser.add_argument('--adjacency', type=bool, default=False)
    # parser.add_argument('--coulomb', type=bool, default=False)
    # parser.add_argument('--normalize_matrices', type=bool, default=True)
    #
    # args = parser.parse_args()
    # args.mode = 'test'
    # args.device = torch.device(args.gpu) if torch.cuda.is_available() else torch.device('cpu')
    #
    # model_name = 'RetroModel_29.pth'
    # args.model_path = './models/USPTO50k_molqm_batt/%s' % model_name
    #
    # args.data_dir = './data/%s' % args.dataset
    # args = get_configure(args)
    # args = get_site_templates(args)
    # model = MoleculeModel(args)
    # model = model.to(args.device)
    # # model.load_state_dict(torch.load(args.model_path, map_location=args.device)['model_state_dict'])
    # model.load_state_dict(torch.load(args.model_path, map_location=args.device))
    # smiles=[['O=C(O)CCC(Cl)Cl']]
    # # smiles=[['CC(C)(OC(NC(C(O)=O)CC(F)(F)F)=O)C']]
    # # smiles=[['CC(C)(OC(Nc(n1)sc2c1c(c3cc([N+]([O-])=O)ccc3)cc(C#N)c2)=O)C']]
    # # # result=CC(C)(C)OC(=O)Nc1nc2c(Br)cc(C#N)cc2s1.O=[N+]([O-])c1cccc(B(O)O)c1', 'CC(C)(C)OC(=O)Nc1nc2c(I)cc(C#N)cc2s1.O=[N+]([O-])c1cccc(B(O)O)c1', 'CC(C)(C)OC(=O)Nc1nc2c(-c3cccc([N+](=O)[O-])c3)cc(Br)cc2s1.[C-]#N', 'CC(C)(C)OC(=O)Nc1nc2c(-c3cccc([N+](=O)[O-])c3)cc(Br)cc2s1.N#C[Cu]', 'CC(C)(C)OC(=O)Nc1nc2c(OS(=O)(=O)C(F)(F)F)cc(C#N)cc2s1.O=[N+]([O-])c1cccc(B(O)O)c1
    # # smiles2=[['O=C1C(C(=O)C)=C(C=2C=NC(=NC2N1C3CCCC3)NC4=NC=C(C=C4)N5CCNCC5)C']]
    # # smiles3=[['O=S(=O)(C=1C=CC=CC1NC2=NC(=NC=C2Cl)NC=3C=C(C(=CC3OC(C)C)C4CCNCC4)C)C(C)C']]  #Ceritinib
    # # smiles4=[['O=C(C1=CC=C(C2CCN(CC2)C(C=C)=O)N=C1C3=CC=C(OC4=CC=CC=C4)C=C3)N']]
    # # smiles5=[['O=C(NC1=CC(NC2=NC(C3=CN(CC(F)(F)F)C4=C3C=CC=C4)=CC=N2)=C(C=C1N(CCN(C)C)C)OC)C=C']]
    # # smiles=[['O=C(C1=CC=C(C=C1)N2N=C(N=C2C3=CC=CC=C3O)C4=CC=CC=C4O)O']] #Deferasirox
    # # # smiles=[['O=C(OC)C1=CC=C(C=C1)N2N=C(N=C2C=3C=CC=CC3O)C=4C=CC=CC4O']] #Defera step2
    # # smiles10=[['O=C(OCC1=CC=CC=C1)CCC(Cl)Cl']]  #yaohua test
    # # smiles=[['CC(C1=CC2=C(OC3=C(C2=O)C=C(C(N)=N3)C(O)=O)C=C1)C']]  #amlex
    # # smiles=[['CCOC(=O)c1cc2c(=O)c3cc(C(C)C)ccc3oc2nc1N']]  #amlex2
    # # smiles=[['O=C(C1=CC2=C(C3=C(C(NC4=CC(Cl)=CC=C4)=N2)C=CN=C3)C=C1)O']]#Silmitasertib
    # # smiles=[['O=C(OC)C1=CC=C2C(N=C(Cl)C3=CC=NC=C32)=C1']] #silmit2
    # # smiles=[['COC(=O)c1ccc2c(c1)nc(O)c1ccncc12']]  #silmit3
    # # smiles=[['O=C(COC1=C(C(Cl)=C(C=C1)C(C2=CC=CS2)=O)Cl)O']]#Tienilic acid
    # # # smiles=[['O=C(CNC(C1=C(C2=CC=CC=C2C(Cl)=N1)O)=O)O']] #fg2216
    # # smiles=[['O=C(O)COC1=C(Cl)C(Cl)=C(C(C2=CC=CS2)=O)C=C1']]
    # # smiles=[['NC1=NC2=C(C(N1)=O)N=C(C=N2)CCl']]
    # # smiles=[['OC(C1=C(/C=C/C)CSC(C2NC(C(N)C3=CC=C(O)C=C3)=O)N1C2=O)=O']]
    # # smiles1=[['O=C(C=C)NC1=CC(NC=2N=CC=C(N2)C3=CN(C=4C=CC=CC34)C)=C(OC)C=C1OCCN(C)C']]
    # # smiles2=[['N1=CC=C(N=C1NC=2C=C(N)C(OCCN(C)C)=CC2OC)C3=CN(C=4C=CC=CC34)C']]
    # # smiles3=[['O=N(=O)C1=CC(NC=2N=CC=C(N2)C3=CN(C=4C=CC=CC34)C)=C(OC)C=C1OCCN(C)C']]
    # # smiles4=[['O=N(C1=C(F)C=C(OC)C(NC2=NC(C3=CN(C)C4=C3C=CC=C4)=CC=N2)=C1)=O']]
    # # smiles1=[['C(N)(=O)C=1C(=NN([C@H](C(F)(F)F)C)C1N)C2=CC=C(CNC(=O)C3=C(OC)C=CC(F)=C3)C=C2']] #rank3
    # # smiles=[['CC(O[C@H]1[C@H](C2=CC(CC3=CC=C(C=C3)OCC)=C(C=C2)Cl)O[C@@H]([C@H]([C@@H]1OC(C)=O)OC(C)=O)COC(C)=O)=O']]
    # qmdesc = get_qmdesc('pred', smiles[0], in_train=False)
    # mol = Chem.MolFromSmiles(smiles[0][0])
    # num_atoms = mol.GetNumAtoms()
    #
    # num_bonds = mol.GetNumBonds()
    # qm_series = qmdesc.iloc[0]
    # partial_charge = torch.FloatTensor(qm_series['partial_charge'].reshape(-1, 1))[:num_atoms, :]
    # fukui_elec = torch.FloatTensor(qm_series['fukui_elec'].reshape(-1, 1))[:num_atoms, :]
    # fukui_neu = torch.FloatTensor(qm_series['fukui_neu'].reshape(-1, 1))[:num_atoms, :]
    # nmr = torch.FloatTensor(qm_series['NMR'].reshape(-1, 1))[:num_atoms, :]
    # bond_distance = qm_series['distance_matrix']  # 44,44
    # bond_order = qm_series['bond_order']
    # dist = np.zeros((num_bonds * 2, 1), dtype=float)
    # bond_od = np.zeros((num_bonds * 2, 1), dtype=float)
    #
    # for i in range(num_bonds):
    #     bond = mol.GetBondWithIdx(i)
    #     u = bond.GetBeginAtomIdx()
    #     v = bond.GetEndAtomIdx()
    #     dist[2 * i, :] = bond_distance[u, v]
    #     dist[2 * i + 1, :] = bond_distance[u, v]
    #     bond_od[2 * i, :] = bond_order[u, v]
    #     bond_od[2 * i + 1, :] = bond_order[u, v]
    # x_node = torch.cat((partial_charge, fukui_elec, fukui_neu, nmr), dim=1)  # num_atoms,4
    # qm_atom=x_node
    # qm_bond=torch.cat((torch.FloatTensor(dist), torch.FloatTensor(bond_od)), dim=1)
    # smiles_data=(smiles,(qm_atom,qm_bond))
    # write_one_edits(args,model,smiles_data)



    # result=['CC(=O)c1c(C)c2cnc(Nc3ccc(N4CCN(C(=O)OC(C)(C)C)CC4)cn3)nc2n(C2CCCC2)c1=O', 'CC(=O)c1c(C)c2cnc(Nc3ccc(N4CCN(C(=O)OCc5ccccc5)CC4)cn3)nc2n(C2CCCC2)c1=O', 'CC(=O)c1c(C)c2cnc(Cl)nc2n(C2CCCC2)c1=O.Nc1ccc(N2CCNCC2)cn1', 'CC(=O)c1c(C)c2cnc(Nc3ccc(N4CCN(Cc5ccccc5)CC4)cn3)nc2n(C2CCCC2)c1=O', 'C1CNCCN1.CC(=O)c1c(C)c2cnc
    # result5=['C=CC(=O)Cl.COc1cc(N(C)CCN(C)C)c(N)cc1Nc1nccc(-c2cn(CC(F)(F)F)c3ccccc23)n1', 'C=CC(=O)Nc1cc(N)c(OC)cc1N(C)CCN(C)C.FC(F)(F)Cn1cc(-c2ccnc(Cl)n2)c2ccccc21', 'C=CC(=O)O.COc1cc(N(C)CCN(C)C)c(N)cc1Nc1nccc(-c2cn(CC(F)(F)F)c3ccccc23)n1', 'C=CC(=O)Nc1cc(Nc2nccc(-c3c[nH]c4ccccc34)n2)c(OC)cc1N(C)CCN(C)C.CS(=O)(=O)OCC(F)(F)F', 'C=CC(=O)OC(=O)c1ccccc1.COc1cc(N(C)CCN(C)C)c(N)cc1Nc1nccc(-c2cn(CC(F)(F)F)c3ccccc23)n1', 'C=CC(=O)Cl.COc1cc(N(C)CCN(C)C)c([NH3+])cc1Nc1nccc(-c2cn(CC(F)(F)F)c3ccccc23)n1', ]
    # result4=['C=CC(=O)Cl.NC(=O)c1ccc(C2CCNCC2)nc1-c1ccc(Oc2ccccc2)cc1', 'C=CC(=O)O.NC(=O)c1ccc(C2CCNCC2)nc1-c1ccc(Oc2ccccc2)cc1', 'C=CC(=O)OC(=O)CC.NC(=O)c1ccc(C2CCNCC2)nc1-c1ccc(Oc2ccccc2)cc1', 'C=CC(=O)OC(=O)CCl.NC(=O)c1ccc(C2CCNCC2)nc1-c1ccc(Oc2ccccc2)cc1', 'C=CC(=O)OC(=O)c1ccccc1.NC(=O)c1ccc(C2CCNCC2)nc1-c1ccc(Oc2ccccc2)cc1',]
    # temp4=['([N:1]-[C:2])>>([N:1].Cl-[C:2])', '([N:1]-[C:2])>>([N:1].O-[C:2])', '([N:1]-[C:2])>>([N:1].C-C-C(=O)-O-[C:2])', '([N:1]-[C:2])>>([N:1].Cl-C-C(=O)-O-[C:2])', '([N:1]-[C:2])>>([N:1].O=C(-O-[C:2])-c1:c:c:c:c:c:1)', ]
    # temp2=['([N:1])>>(C-C(-C)(-C)-O-C(=O)-[N:1])', '([N:1])>>(O=C(-[N:1])-O-C-c1:c:c:c:c:c:1)', '([N:1]-[c:2])>>([N:1].Cl-[c:2])', '([N:1])>>([N:1]-C-c1:c:c:c:c:c:1)', '([N:1]-[c:2])>>([N:1].Br-[c:2])', '([N:1])>>(C-C(=O)-[N:1])',]
    rea1 = inputs("O=C1C2=CSC=C2C(=O)N1C1=CN=C(N[C@H]2CC[C@H](NC3=NC=C(OC(F)F)C=N3)C2)C=C1", 10)
    ##rea3 = inputs("Nc1ccc(N[C@H]2CC[C@H](Nc3ncc(OC(F)F)cn3)C2)nc1", 10)
    print(rea1)
    #print(rea2)
    #print(rea3)
    # res=[-0.0024000009134672873, -0.02595920233932592, 0.018480265687244493, 0.006266645301807192, 0.04121086227656413, 0.015255374895235894, -0.02290781613688027, -0.01789008282260814, -0.023381948660244234, -0.0010772198107919066, 0.050906819437372956, 0.006348930981458223, -0.024695449905597012, 0.01176742469022319, -0.015803269190435072, -0.021140786701421763, -0.021179498154334862, -0.021179498154334862, -0.021140786701421763, 0.06231006444211357, -0.02224484048157606, -0.0030956775409515212, -0.024907715377401364, -0.019821518646274468, -0.02525742347643245, -0.02177827817495475, 0.09802133268738433, -0.017054719902014105, -0.019959226274019755, 0.10365601669014504, -0.019959226274019755, -0.017054719902014105, -0.004334831549027567]
    # res_ceritinib=[-0.001738050119527143, -0.016776421386397854, -0.001738050119527143, -0.01977109779188828, -0.023351178881606646, -0.024018672820577465, -0.0237065448311915, -0.023323336192117287, -0.021146925356452077, -4.460552341380153e-05, -0.005991200631819928, 0.026207995012532657, 0.11747960393339861, 0.005342251326822856, -0.01983322755239244, -0.02088581975100809, -0.009830688200172692, 0.17635019020592374, -0.021724078464461262, -0.02183588144493659, -0.0209080266805633, -0.016811739163441163, -0.020885745431313454, -0.021329869216226892, 0.04495374137803593, -0.01349486620344787, -0.017649291708445147, -0.017649291708445147, -0.00271402152379413, -0.008761361082297473, -0.011011228106540745, 0.11405430915494179, -0.011011228106540745, -0.008761361082297473, -0.01437299156979831, -0.006576529351986816, -0.018367380504513323, -0.018367380504513323]
    # res_smi4=[-0.013980503651055187, -0.007271210916314885, -0.02203732294447036, -0.020157967656359688, -0.0235280482215785, 0.005395116933414101, -0.0020903898898723128, -0.013305922874224052, -0.01891089657738121, 0.1869086391611745, -0.01891089657738121, -0.013305922874224052, 0.08726907906520864, -8.799359875411028e-06, 0.010181713334077358, -0.0030858426675877126, -0.002895782576615602, 0.026686561011501908, -0.011147762567361497, -0.02173143637492103, -0.012863239875969157, -0.014343692825150356, 0.07511408639538786, -0.025551203920713306, -0.026967904096181883, -0.028410958839685918, -0.029043548444406042, -0.028410958839685918, -0.026967904096181883, -0.012863239875969157, -0.02173143637492103, 0.027967597017322987]
    # res_smi5=[0.003339157385603333, 0.09480412094548238, 0.1751837042050271, -0.018612660215134653, -0.01777530687871429, -0.02124386508516439, 0.0920483257715902, 0.04605794098581375, 0.006413481666535513, -0.0029304363829453436, -0.0029821973608517675, -0.02108638894356986, 0.016507073728401135, -0.015067856176972741, -0.012588625616772249, -0.01835928177312306, -0.01835928177312306, -0.01835928177312306, -0.022549619718824524, -0.02030522023951243, -0.02241507599367709, -0.022411759402081087, -0.022670262378413946, -0.021910690482661026, -0.019899190376763198, -0.015074621605130947, 0.004069832008592615, -0.021802632009156855, -0.0217535011515073, -0.020993589885215467, 0.017521048410261197, -0.01593743634670354, -0.009838713716545835, -0.005083624259558019, -0.007033666445544932, -0.007033666445544932, -0.011448651129346421, 0.002219851733332376, -0.015442887894889373, 0.003848208809940929, 0.008957245809990834]

