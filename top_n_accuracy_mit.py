import pandas as pd
from LocalTemplate.template_decoder import *

dataset = 'USPTO_MIT'
df = pd.read_csv('data/%s/labeled_data.csv' % dataset)

test_df=df[df['Split']=='test']
rxn_ps = test_df['Products'].tolist()

ground_truth = [demap(Chem.MolFromSmiles(smi)) for smi in test_df['Reactants']]
ground_truth_MaxFrag = [get_MaxFrag(g) for g in ground_truth]



class_given = False

result_dir = 'outputs/decoded_prediction'
if class_given:
    result_dir += '_class'

result_file = '%s/tb_USPTOMIT_molqm_batt260521_Retro_model_MIT_cycle5.txt' % (result_dir)

results = {}
results_MaxFrag = {}
with open(result_file, 'r') as f:
    for i, line in enumerate(f.readlines()):
        line = line.split('\n')[0]
        i = int(line.split('\t')[0])
        predictions = line.split('\t')[1:]
        MaxFrags = []
        results[i] = [eval(p)[0] for p in predictions]
        for p in results[i]:
            if p not in MaxFrags:
                MaxFrags.append(get_MaxFrag(p))
        results_MaxFrag[i] = MaxFrags
##%%
stereo_aware = False

Exact_matches = []
MaxFrag_matches = [] # Only compares the largest reactant fragment

Exact_matches_multi = []
MaxFrag_matches_multi = []
for i in range(len(results)):
    if stereo_aware:
        metric = isomer_match
    else:
        metric = exact_match
    match_exact = metric(results[i], ground_truth[i])
    match_maxfrag = metric(results_MaxFrag[i], ground_truth_MaxFrag[i])
    if len(rxn_ps[i].split('.')) > 1:
        Exact_matches_multi.append(match_exact)
        MaxFrag_matches_multi.append(match_maxfrag)
    Exact_matches.append(match_exact)
    MaxFrag_matches.append(match_maxfrag)
    if i % 100 == 0:
        print ('\rCalculating accuracy... %s/%s' % (i, len(results)), end='', flush=True)
#%%
# Stereo-unaware
ks = [1, 3, 5, 10, 50]
exact_k = {k:0 for k in ks}
MaxFrag_k = {k:0 for k in ks}

print(len(Exact_matches))
for i in range(len(Exact_matches)):
    for k in ks:
        if Exact_matches[i] <= k and Exact_matches[i] != -1:
            exact_k[k] += 1
        if MaxFrag_matches[i] <= k and MaxFrag_matches[i] != -1:
            MaxFrag_k[k] += 1

for k in ks:
    print ('Top-%d Exact accuracy: %.3f, MaxFrag accuracy: %.3f' % (k, exact_k[k]/len(Exact_matches), MaxFrag_k[k]/len(MaxFrag_matches)))
#%%
stereo_aware = True

Exact_matches = []
MaxFrag_matches = [] # Only compares the largest reactant fragment

Exact_matches_multi = []
MaxFrag_matches_multi = []
for i in range(len(results)):
    if stereo_aware:
        metric = isomer_match
    else:
        metric = exact_match
    match_exact = metric(results[i], ground_truth[i])
    match_maxfrag = metric(results_MaxFrag[i], ground_truth_MaxFrag[i])
    if len(rxn_ps[i].split('.')) > 1:
        Exact_matches_multi.append(match_exact)
        MaxFrag_matches_multi.append(match_maxfrag)
    Exact_matches.append(match_exact)
    MaxFrag_matches.append(match_maxfrag)
    if i % 100 == 0:
        print ('\rCalculating accuracy... %s/%s' % (i, len(results)), end='', flush=True)
#%%
# Stereo-aware
ks = [1, 3, 5, 10,20, 50]
exact_k = {k:0 for k in ks}
MaxFrag_k = {k:0 for k in ks}

print(len(Exact_matches))
for i in range(len(Exact_matches)):
    for k in ks:
        if Exact_matches[i] <= k and Exact_matches[i] != -1:
            exact_k[k] += 1
        if MaxFrag_matches[i] <= k and MaxFrag_matches[i] != -1:
            MaxFrag_k[k] += 1

for k in ks:
    print ('Top-%d Exact accuracy: %.3f, MaxFrag accuracy: %.3f' % (k, exact_k[k]/len(Exact_matches), MaxFrag_k[k]/len(MaxFrag_matches)))