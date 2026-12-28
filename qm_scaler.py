import pandas as pd
import numpy as np
from rdkit import Chem
from sklearn.preprocessing import MinMaxScaler

from tqdm import tqdm



GLOBAL_SCALE = ['partial_charge', 'fukui_neu', 'fukui_elec']
ATOM_SCALE = ['NMR']

def check_chemprop_out(df):
    invalid = []
    for _ ,r in df.iterrows():
        for c in ['partial_charge', 'fukui_neu', 'fukui_elec', 'NMR', 'bond_length']:
            if np.any(pd.isna(r[c])):
                invalid.append(r['smiles'])
                break
    return invalid

def get_atoms(smiles):
    m = Chem.MolFromSmiles(smiles)

    m = Chem.AddHs(m)

    atoms = [x.GetSymbol() for x in m.GetAtoms()]

    return atoms

def bond_to_matrix(smiles, bond_vector):
    m = Chem.MolFromSmiles(smiles)

    m = Chem.AddHs(m)

    bond_matrix = np.zeros([len(m.GetAtoms()), len(m.GetAtoms())])
    for i, bp in enumerate(bond_vector):
        b = m.GetBondWithIdx(i)
        bond_matrix[b.GetBeginAtomIdx(), b.GetEndAtomIdx()] = bond_matrix[b.GetEndAtomIdx(), b.GetBeginAtomIdx()] = bp

    return bond_matrix

def min_max_normalize(df, scalers=None, train_smiles=None):
    if train_smiles is not None:
        ref_df = df[df.smiles.isin(train_smiles)]
    else:
        ref_df = df.copy()

    if scalers is None:
        scalers = get_scaler(ref_df)

    for column in GLOBAL_SCALE:
        scaler = scalers[column]
        if isinstance(scaler, MinMaxScaler):
            scaler.clip = False  # add this line
        df[column] = df[column].apply(lambda x: scaler.transform(x.reshape(-1, 1)).reshape(-1))

    def min_max_by_atom(atoms, data, scaler):
        # print(zip(atoms, data))
        # data = [scaler[a].transform(np.array([[d]]))[0][0] for a, d in zip(atoms, data.flatten())]
        datas=[]
        for a, d in zip(atoms, data.flatten()):
            # print(a)
            scal=scaler[a]
            # print(scal)
            if isinstance(scal, MinMaxScaler):
                scal.clip = False  # add this line
            datas.append(scal.transform(np.array([[d]]))[0][0])



        return np.array(datas)

    if ATOM_SCALE:
        print('postprocessing atom-wise scaling')
        df['atoms'] = df.smiles.apply(lambda x: get_atoms(x))
        for column in ATOM_SCALE:
            tqdm.pandas()


            df[column] = df.progress_apply(lambda x: min_max_by_atom(x['atoms'], x[column],scalers[column]), axis=1)


    df['distance_matrix'] = df.apply(lambda x: bond_to_matrix(x['smiles'], x['bond_length']), axis=1)
    df['bond_order'] = df.apply(lambda x: bond_to_matrix(x['smiles'], x['bond_order']), axis=1)

    df = df[['smiles', 'partial_charge', 'fukui_neu', 'fukui_elec', 'NMR',  'distance_matrix','bond_order']]


    return df, scalers

def get_scaler(df):
    scalers = {}
    for column in GLOBAL_SCALE:
        scaler = MinMaxScaler()
        data = np.concatenate(df[column].tolist()).reshape(-1, 1)

        scaler.fit(data)
        scalers[column] = scaler

    if ATOM_SCALE:
        atoms = df.smiles.apply(lambda x: get_atoms(x))
        atoms = np.concatenate(atoms.tolist())
        for column in ATOM_SCALE:
            data = np.concatenate(df[column].tolist())
            data = data.flatten()

            data = pd.DataFrame({'atoms': atoms, 'data': data})
            data = data.groupby('atoms').agg({'data': lambda x: list(x)})['data'].apply(lambda x: np.array(x)).to_dict()

            scalers[column] = {}
            for k, d in data.items():
                scaler = MinMaxScaler()
                scalers[column][k] = scaler.fit(d.reshape(-1, 1))

    return scalers