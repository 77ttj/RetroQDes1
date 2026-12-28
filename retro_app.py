# import os
# import torch
# import torch.nn as nn
# import numpy as np
# import pandas as pd
# import streamlit as st
# from argparse import ArgumentParser
# from collections import defaultdict
# from tqdm import tqdm
# import pickle
#
# from rdkit import Chem
# from rdkit.Chem import Draw
#
# # --- 原生算法模块导入 ---[cite: 3]
# from chemprop.models.model import MoleculeModel
# from LocalTemplate.template_decoder import *
# from train_ab_focalloss import device
# from utils_ab import *
# from qmdesc import ReactivityDescriptorHandler
# from qm_scaler import *
#
# # ==========================================
# # 1. 页面基本配置与科幻暗黑 CSS 样式
# # ==========================================
# st.set_page_config(
#     page_title="Retrosynthesis Route Predictor",
#     page_icon="🧪",
#     layout="wide",
#     initial_sidebar_state="expanded"
# )
#
# st.markdown("""
# <style>
#     /* 1. 全局隐藏顶部白边与边距优化 */
#     header[data-testid="stHeader"] {
#         background-color: transparent !important;
#         background: transparent !important;
#     }
#     .block-container {
#         padding-top: 1.2rem !important;
#         padding-bottom: 2rem !important;
#     }
#
#     /* 2. 深色科幻背景主题 */
#     .stApp {
#         background: linear-gradient(135deg, #0a0e17 0%, #101726 50%, #0d1322 100%) !important;
#         color: #e2e8f0 !important;
#         font-family: 'Inter', system-ui, -apple-system, sans-serif;
#     }
#
#     /* 3. 侧边栏高对比度样式 */
#     section[data-testid="stSidebar"] {
#         background-color: #080c14 !important;
#         border-right: 1px solid rgba(255, 255, 255, 0.1) !important;
#     }
#     section[data-testid="stSidebar"] h1,
#     section[data-testid="stSidebar"] h2,
#     section[data-testid="stSidebar"] h3 {
#         color: #38bdf8 !important;
#         font-weight: 700 !important;
#     }
#     section[data-testid="stSidebar"] label,
#     section[data-testid="stSidebar"] .stMarkdown,
#     section[data-testid="stSidebar"] p {
#         color: #cbd5e1 !important;
#         font-size: 0.92rem !important;
#         font-weight: 500 !important;
#     }
#     section[data-testid="stSidebar"] textarea,
#     section[data-testid="stSidebar"] input {
#         background-color: #131b2e !important;
#         color: #ffffff !important;
#         border: 1px solid #334155 !important;
#         border-radius: 8px !important;
#     }
#
#     /* 4. 标题渐变 */
#     .main-title {
#         font-size: 2.3rem;
#         font-weight: 800;
#         background: linear-gradient(90deg, #06b6d4 0%, #3b82f6 50%, #8b5cf6 100%);
#         -webkit-background-clip: text;
#         -webkit-text-fill-color: transparent;
#         margin-bottom: 0.2rem;
#     }
#     .sub-title {
#         color: #94a3b8;
#         font-size: 1.0rem;
#         margin-bottom: 1.5rem;
#     }
#
#     /* 5. 毛玻璃指标卡片 */
#     .metric-container {
#         background: rgba(19, 27, 46, 0.75);
#         border: 1px solid rgba(255, 255, 255, 0.1);
#         border-radius: 12px;
#         padding: 1.2rem;
#         box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.4);
#         backdrop-filter: blur(10px);
#         text-align: center;
#         transition: transform 0.2s ease, border-color 0.2s ease;
#     }
#     .metric-container:hover {
#         transform: translateY(-3px);
#         border-color: rgba(56, 189, 248, 0.5);
#     }
#     .metric-value {
#         font-size: 1.8rem;
#         font-weight: 700;
#         color: #38bdf8;
#     }
#     .metric-label {
#         font-size: 0.8rem;
#         color: #94a3b8;
#         text-transform: uppercase;
#         letter-spacing: 0.05em;
#         margin-top: 0.3rem;
#     }
#
#     /* 6. 发光主按钮 */
#     div.stButton > button[kind="primary"] {
#         background: linear-gradient(90deg, #0284c7 0%, #6366f1 100%) !important;
#         color: #ffffff !important;
#         border: none !important;
#         border-radius: 8px !important;
#         font-weight: 600 !important;
#         padding: 0.65rem 1.4rem !important;
#         box-shadow: 0 0 15px rgba(99, 102, 241, 0.4) !important;
#         transition: all 0.3s ease !important;
#         width: 100% !important;
#     }
#     div.stButton > button[kind="primary"]:hover {
#         box-shadow: 0 0 25px rgba(56, 189, 248, 0.8) !important;
#         transform: translateY(-2px) !important;
#     }
#
#     /* 7. Tab 选项卡样式 */
#     .stTabs [data-baseweb="tab-list"] {
#         gap: 8px;
#         background-color: transparent;
#     }
#     .stTabs [data-baseweb="tab"] {
#         background-color: rgba(19, 27, 46, 0.6);
#         border-radius: 8px 8px 0 0;
#         color: #94a3b8;
#         padding: 10px 20px;
#         border: 1px solid rgba(255, 255, 255, 0.05);
#     }
#     .stTabs [aria-selected="true"] {
#         background-color: rgba(56, 189, 248, 0.2) !important;
#         color: #38bdf8 !important;
#         border-bottom: 2px solid #38bdf8 !important;
#     }
#
#     /* 8. 表格样式 */
#     [data-testid="stDataFrame"] {
#         background-color: #111726 !important;
#         border-radius: 10px;
#         padding: 6px;
#         border: 1px solid rgba(255, 255, 255, 0.1);
#     }
# </style>
# """, unsafe_allow_html=True)
#
#
# # ==========================================
# # 2. 原生逆合成算法核心逻辑[cite: 3]
# # ==========================================
#
# def get_qmdesc(sets, smiles, normalize=True, in_train=True):
#     if os.path.exists('./data/%s_qmdesc.pickle' % sets):
#         with open('./data/%s_qmdesc.pickle' % sets, 'rb') as file:
#             df = pickle.load(file)
#     else:
#         handler = ReactivityDescriptorHandler()
#         results = []
#         for smi in tqdm(smiles):
#             results.append(handler.predict(smi))
#         df = pd.DataFrame(results)
#         invalid = check_chemprop_out(df)
#         print(invalid)
#
#     if not normalize:
#         return df
#
#     if in_train:
#         df, scalers = min_max_normalize(df)
#         pickle.dump(scalers, open('./data/scalers.pkl', 'wb'))
#     else:
#         scalers = pickle.load(open('./data/scalers.pkl', 'rb'))
#         df, _ = min_max_normalize(df, scalers=scalers)
#
#     return df
#
#
# def get_id_template(a, class_n):
#     edit_idx = a // class_n
#     template = a % class_n
#     return (edit_idx, template)
#
#
# def output2edit(out, top_num):
#     class_n = out.size(-1)
#     readout = out.cpu().detach().numpy().reshape(-1)
#     output_rank = np.flip(np.argsort(readout))
#     output_rank = [r for r in output_rank if get_id_template(r, class_n)[1] != 0][:top_num]
#     selected_edit = [get_id_template(a, class_n) for a in output_rank]
#     selected_proba = [readout[a] for a in output_rank]
#     return selected_edit, selected_proba
#
#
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
#     return edit_type_c, edit_id_c, edit_proba_c
#
#
# def get_edit_smarts_retro(smiles):
#     mol = Chem.MolFromSmiles(smiles)
#     A = [a.GetSymbol() for a in mol.GetAtoms()]
#     B = []
#     for bond in mol.GetBonds():
#         bond_smart = bond.GetSmarts()
#         if bond_smart == '':
#             bond_smart = '@' if bond.GetIsAromatic() else '-'
#         u, v = bond.GetBeginAtom().GetIdx(), bond.GetEndAtom().GetIdx()
#         B += ['%s%s%s' % (A[u], bond_smart, A[v]), '%s%s%s' % (A[v], bond_smart, A[u])]
#     return A, B
#
#
# def mask_prediction(smiles, atom_logits, bond_logits, site_templates):
#     atom_smarts, bond_smarts = get_edit_smarts_retro(smiles)
#     atom_mask, bond_mask = torch.zeros_like(atom_logits), torch.zeros_like(bond_logits)
#     for i, smarts in enumerate(atom_smarts):
#         if smarts in site_templates:
#             atom_mask[i][site_templates[smarts]] = 1
#     for i, smarts in enumerate(bond_smarts):
#         if smarts in site_templates:
#             bond_mask[i][site_templates[smarts]] = 1
#     return atom_logits * atom_mask, bond_logits * bond_mask
#
#
# def get_k_predictions(input_pred):
#     atom_templates = pd.read_csv('./data/USPTO_50K_new/atom_templates.csv')
#     bond_templates = pd.read_csv('./data/USPTO_50K_new/bond_templates.csv')
#     template_infos = pd.read_csv('./data/USPTO_50K_new/template_infos.csv')
#
#     raw_prediction = input_pred
#     all_prediction = defaultdict(list)
#
#     args = {}
#     args['atom_templates'] = {atom_templates['Class'][i]: atom_templates['Template'][i] for i in atom_templates.index}
#     args['bond_templates'] = {bond_templates['Class'][i]: bond_templates['Template'][i] for i in bond_templates.index}
#     args['template_infos'] = {template_infos['Template'][i]: {'edit_site': eval(template_infos['edit_site'][i]),
#                                                               'change_H': eval(template_infos['change_H'][i]),
#                                                               'change_C': eval(template_infos['change_C'][i]),
#                                                               'change_S': eval(template_infos['change_S'][i])} for i in
#                               template_infos.index}
#     product = raw_prediction[0]
#     predictions = raw_prediction[1:]
#
#     for prediction in predictions:
#         mol, pred_site, template, template_info, score = read_prediction(product, prediction,
#                                                                          args['atom_templates'],
#                                                                          args['bond_templates'],
#                                                                          args['template_infos'], raw=True)
#         local_template = '>>'.join(['(%s)' % smarts for smarts in template.split('_')[0].split('>>')])
#         try:
#             decoded_smiles = decode_localtemplate(mol, pred_site, local_template, template_info)
#             if decoded_smiles is None or str((decoded_smiles, score)) in all_prediction:
#                 continue
#         except Exception as e:
#             print(e)
#             continue
#
#         if '.' in decoded_smiles:
#             str_list = sorted(decoded_smiles.strip().split('.'))
#             mols = [Chem.MolFromSmiles(smi) for smi in str_list]
#             if None in mols:
#                 continue
#             all_prediction['.'.join(str_list)].append((score, local_template))
#         else:
#             mol = Chem.MolFromSmiles(decoded_smiles)
#             if mol:
#                 all_prediction[decoded_smiles].append((score, local_template))
#
#         if len(all_prediction) >= 50:
#             break
#
#     return all_prediction
#
#
# def merge(reactant_d):
#     ret = []
#     for reactant, l in reactant_d.items():
#         ss, ts = zip(*l)
#         ret.append((reactant, sum(ss), list(ts)[0]))
#     if not ret:
#         return [], [], []
#     reactants, scores, templates = zip(*sorted(ret, key=lambda item: item[1], reverse=True))
#     return list(reactants), list(scores), list(templates)
#
#
# def write_one_edits(args, model, smi_data):
#     model.eval()
#     with torch.no_grad():
#         bg, qms = smi_data
#         smiles = bg[0][0]
#         batch_atom_logits, batch_bond_logits = model(bg, qms)
#
#         atom_logits = nn.Softmax(dim=1)(batch_atom_logits)
#         bond_logits = nn.Softmax(dim=1)(batch_bond_logits)
#
#         atom_logits, bond_logits = mask_prediction(smiles, atom_logits, bond_logits, args.site_templates)
#         pred_types, pred_sites, pred_scores = combined_edit(atom_logits, bond_logits, args.top_num)
#         raw_predictions = [smiles] + [(pred_types[i], pred_sites[i][0], pred_sites[i][1], round(pred_scores[i], 3)) for
#                                       i in range(args.top_num)]
#
#     results = get_k_predictions(raw_predictions)
#     reactants, scores, templates = merge(results)
#     return reactants, scores, templates
#
#
# def run_retrosynthesis(smi, expansion_topk):
#     """包裹原生 inputs 逻辑，防止 Streamlit 解析 argparse 冲突[cite: 3]"""
#     parser = ArgumentParser('model training arguements')
#     parser.add_argument('-g', '--gpu', default='cuda:1')
#     parser.add_argument('--BE_matrix', default=True)
#     parser.add_argument('-d', '--dataset', default='USPTO_50K_new')
#     parser.add_argument('-c', '--config', default='default_config.json')
#     parser.add_argument('-b', '--batch-size', type=int, default=16)
#     parser.add_argument('-nw', '--num-workers', type=int, default=8)
#     parser.add_argument('-k', '--top_num', default=100)
#     parser.add_argument('-pe', '--print-every', type=int, default=20)
#     parser.add_argument('--use_class', type=bool, default=False)
#     parser.add_argument('--hidden_size', type=int, default=900)
#     parser.add_argument('--node_out_feats', type=int, default=600)
#     parser.add_argument('--num_heads', type=int, default=6)
#     parser.add_argument('--activation', default='ReLU')
#     parser.add_argument('--depth', type=int, default=6)
#     parser.add_argument('--bias', type=bool, default=False)
#     parser.add_argument('--dropout', type=float, default=0.1)
#     parser.add_argument('--featurizer', type=bool, default=False)
#     parser.add_argument('--atom_attention', type=bool, default=False)
#     parser.add_argument('--bond_attention', type=bool, default=True)
#     parser.add_argument('--bond_fast_attention', type=bool, default=False)
#     parser.add_argument('--no_features_scaling', type=bool, default=True)
#     parser.add_argument('--f_scale', type=float, default=0.45)
#     parser.add_argument('--overwrite_default_atom_features', type=bool, default=False)
#     parser.add_argument('--overwrite_default_bond_features', type=bool, default=False)
#     parser.add_argument('--use_input_features', type=bool, default=True)
#     parser.add_argument('--number_of_molecules', type=int, default=1)
#     parser.add_argument('--mpn_shared', type=bool, default=False)
#     parser.add_argument('--atom_messages', type=bool, default=False)
#     parser.add_argument('--undirected', type=bool, default=False)
#     parser.add_argument('--distance', type=bool, default=False)
#     parser.add_argument('--adjacency', type=bool, default=False)
#     parser.add_argument('--coulomb', type=bool, default=False)
#     parser.add_argument('--normalize_matrices', type=bool, default=True)
#
#     try:
#         args = parser.parse_args()
#     except:
#         args = parser.parse_args([])  # 防止 Streamlit 环境下的命令行参数冲突
#
#     args.top_num = expansion_topk
#     args.mode = 'test'
#     args.device = torch.device(args.gpu) if torch.cuda.is_available() else torch.device('cpu')
#
#     model_name = 'RetroModel_49.pth'
#     args.model_path = f'./models/USPTO50K_new_molqm_batt_20260506_900/{model_name}'
#     args.data_dir = f'./data/{args.dataset}'
#
#     args = get_configure(args)
#     args = get_site_templates(args)
#
#     model = MoleculeModel(args)
#     model = model.to(args.device)
#
#     smiles = [[smi]]
#     qmdesc = get_qmdesc('pred', smiles[0], in_train=False)
#     mol = Chem.MolFromSmiles(smiles[0][0])
#     num_atoms = mol.GetNumAtoms()
#     num_bonds = mol.GetNumBonds()
#
#     qm_series = qmdesc.iloc[0]
#     partial_charge = torch.FloatTensor(qm_series['partial_charge'].reshape(-1, 1))[:num_atoms, :]
#     fukui_elec = torch.FloatTensor(qm_series['fukui_elec'].reshape(-1, 1))[:num_atoms, :]
#     fukui_neu = torch.FloatTensor(qm_series['fukui_neu'].reshape(-1, 1))[:num_atoms, :]
#     nmr = torch.FloatTensor(qm_series['NMR'].reshape(-1, 1))[:num_atoms, :]
#     bond_distance = qm_series['distance_matrix']
#     bond_order = qm_series['bond_order']
#
#     dist = np.zeros((num_bonds * 2, 1), dtype=float)
#     bond_od = np.zeros((num_bonds * 2, 1), dtype=float)
#
#     for i in range(num_bonds):
#         bond = mol.GetBondWithIdx(i)
#         u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
#         dist[2 * i, :] = bond_distance[u, v]
#         dist[2 * i + 1, :] = bond_distance[u, v]
#         bond_od[2 * i, :] = bond_order[u, v]
#         bond_od[2 * i + 1, :] = bond_order[u, v]
#
#     x_node = torch.cat((partial_charge, fukui_elec, fukui_neu, nmr), dim=1)
#     qm_atom = x_node
#     qm_bond = torch.cat((torch.FloatTensor(dist), torch.FloatTensor(bond_od)), dim=1)
#
#     smiles_data = (smiles, (qm_atom, qm_bond))
#     model.load_state_dict(torch.load(args.model_path, map_location=args.device))
#
#     reactants, scores, templates = write_one_edits(args, model, smiles_data)
#     return {'reactants': reactants, 'scores': scores, 'template': templates}
#
#
# # ==========================================
# # 3. UI 主界面渲染
# # ==========================================
#
# st.markdown('<div class="main-title">🧪 RetroMG: Retrosynthesis Prediction Platform</div>', unsafe_allow_html=True)
# st.markdown('<div class="sub-title">Quantum Mechanics-Informed Neural Reaction Template Disconnection System</div>',
#             unsafe_allow_html=True)
#
# # 侧边栏参数控制面板
# st.sidebar.markdown("### ⚙️ Target & Sampling Config")
#
# # 预置推荐分子库（直接从原生脚本的测试用例中提取）[cite: 3]
# preset_molecules = {
#     "Custom SMILES": "",
#     "Test: Default Amlexanox": "O=C(NC1=CC=C(C(F)(F)F)C=C1)C1=NC=CC(OC2=CC=CC=C2)=C1",
#     "Test: Ceritinib": "O=S(=O)(C=1C=CC=CC1NC2=NC(=NC=C2Cl)NC=3C=C(C(=CC3OC(C)C)C4CCNCC4)C)C(C)C",
#     "Test: Deferasirox": "O=C(C1=CC=C(C=C1)N2N=C(N=C2C3=CC=CC=C3O)C4=CC=CC=C4O)O",
#     "Test: Tienilic Acid": "O=C(COC1=C(C(Cl)=C(C=C1)C(C2=CC=CS2)=O)Cl)O"
# }
#
# selected_preset = st.sidebar.selectbox("Quick Select Target Molecule", list(preset_molecules.keys()))
#
# default_smi = preset_molecules[
#     selected_preset] if selected_preset != "Custom SMILES" else "O=C(NC1=CC=C(C(F)(F)F)C=C1)C1=NC=CC(OC2=CC=CC=C2)=C1"
#
# target_smiles = st.sidebar.text_area(
#     "Target Product SMILES",
#     value=default_smi,
#     height=100,
#     help="Enter the target molecule SMILES string to disconnect into precursor reactants."
# )
#
# expansion_topk = st.sidebar.slider(
#     "Top-K Expansion Limit",
#     min_value=10, max_value=200, value=50, step=10,
#     help="Maximum candidate templates to evaluate."
# )
#
# st.sidebar.markdown("---")
# st.sidebar.markdown("### 🎨 Gallery Settings")
# gallery_cols = st.sidebar.selectbox("Gallery Grid Columns", options=[2, 3, 4], index=1)
#
# # 运行逆合成预测
# if st.sidebar.button("🚀 Predict Retrosynthetic Routes", type="primary"):
#     if not target_smiles.strip() or Chem.MolFromSmiles(target_smiles.strip()) is None:
#         st.error("Invalid Target SMILES! Please check input molecule structure.")
#     else:
#         # 显示目标分子 2D 预览
#         st.markdown("### 🎯 Target Molecule Preview")
#         target_mol = Chem.MolFromSmiles(target_smiles.strip())
#         col_img, col_info = st.columns([1, 2])
#         with col_img:
#             img = Draw.MolToImage(target_mol, size=(300, 200))
#             st.image(img, caption="Target Structure")
#         with col_info:
#             st.code(target_smiles.strip(), language="text")
#             st.info(
#                 "Computing Quantum Mechanical Reactivity Descriptors (Partial Charge, Fukui Functions, NMR, Bond Orders)...")
#
#         # 运行逆合成模型计算
#         with st.spinner("Executing neural template search & disconnection..."):
#             try:
#                 res = run_retrosynthesis(target_smiles.strip(), expansion_topk)
#                 reactants = res.get('reactants', [])
#                 scores = res.get('scores', [])
#                 templates = res.get('template', [])
#
#                 if len(reactants) == 0:
#                     st.warning("No valid retrosynthetic precursor routes could be decoded.")
#                 else:
#                     st.success(
#                         f"Disconnection Complete! Generated **{len(reactants)}** plausible precursor candidate routes.")
#
#                     # 构建 DataFrame 数据表
#                     df_res = pd.DataFrame({
#                         "Rank": [i + 1 for i in range(len(reactants))],
#                         "Reactants_SMILES": reactants,
#                         "Confidence_Score": [round(s, 4) for s in scores],
#                         "Reaction_Template": templates
#                     })
#
#                     # KPI 统计面板
#                     m1, m2, m3 = st.columns(3)
#                     with m1:
#                         st.markdown(f'''
#                             <div class="metric-container">
#                                 <div class="metric-value">{len(df_res)}</div>
#                                 <div class="metric-label">Predicted Precursor Routes</div>
#                             </div>
#                         ''', unsafe_allow_html=True)
#                     with m2:
#                         top_score = df_res['Confidence_Score'].iloc[0] if not df_res.empty else 0
#                         st.markdown(f'''
#                             <div class="metric-container">
#                                 <div class="metric-value">{top_score}</div>
#                                 <div class="metric-label">Top Candidate Score</div>
#                             </div>
#                         ''', unsafe_allow_html=True)
#                     with m3:
#                         avg_score = round(df_res['Confidence_Score'].mean(), 4) if not df_res.empty else 0
#                         st.markdown(f'''
#                             <div class="metric-container">
#                                 <div class="metric-value">{avg_score}</div>
#                                 <div class="metric-label">Average Score</div>
#                             </div>
#                         ''', unsafe_allow_html=True)
#
#                     st.write("")
#
#                     # 结果选项卡
#                     tab1, tab2, tab3 = st.tabs([
#                         "🛤️ Precursor Pathways Table",
#                         "🖼️ 2D Reactant Gallery",
#                         "📈 Confidence Score Distribution"
#                     ])
#
#                     # TAB 1: 数据表格与导出
#                     with tab1:
#                         st.subheader("Predicted Synthetic Disconnections")
#                         st.dataframe(df_res, use_container_width=True, height=400)
#
#                         csv = df_res.to_csv(index=False).encode('utf-8')
#                         st.download_button(
#                             label="📥 Download Retrosynthesis Route CSV",
#                             data=csv,
#                             file_name='retrosynthesis_predictions.csv',
#                             mime='text/csv'
#                         )
#
#                     # TAB 2: Reactant 2D 图像画廊
#                     with tab2:
#                         st.subheader("Precursor Candidates (2D Render)")
#                         preview_n = min(12, len(df_res))
#
#                         mols_list = []
#                         legends_list = []
#                         for idx, row in df_res.head(preview_n).iterrows():
#                             # 逆合成结果可能包含多个底物，用 '.' 分隔
#                             r_smi = row['Reactants_SMILES']
#                             m = Chem.MolFromSmiles(r_smi)
#                             if m:
#                                 mols_list.append(m)
#                                 legends_list.append(f"Rank #{row['Rank']} | Score: {row['Confidence_Score']}")
#
#                         if mols_list:
#                             grid_img = Draw.MolsToGridImage(
#                                 mols_list,
#                                 molsPerRow=gallery_cols,
#                                 subImgSize=(350, 250),
#                                 legends=legends_list
#                             )
#                             st.image(grid_img, use_container_width=True)
#
#                     # TAB 3: 分数分布柱状图
#                     with tab3:
#                         st.subheader("Model Prediction Confidence Chart")
#                         st.bar_chart(df_res.set_index("Rank")["Confidence_Score"], color="#38bdf8")
#
#             except Exception as e:
#                 st.error(f"Error during retrosynthesis execution: {e}")
import os
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import streamlit as st
from argparse import ArgumentParser
from collections import defaultdict
from tqdm import tqdm
import pickle

from rdkit import Chem
from rdkit.Chem import Draw

# --- 原生算法模块导入 ---[cite: 3]
from chemprop.models.model import MoleculeModel
from LocalTemplate.template_decoder import *
from train_ab_focalloss import device
from utils_ab import *
from qmdesc import ReactivityDescriptorHandler
from qm_scaler import *

# ==========================================
# 1. 页面基本配置与科幻暗黑 CSS 样式
# ==========================================
st.set_page_config(
    page_title="Retrosynthesis Route Predictor",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
/* PharmerGen — Minimal Light UI */
:root {
    --canvas: #F8FAFC;
    --paper: #FFFFFF;
    --ink: #172B3A;
    --muted: #64748B;
    --line: #E5EAF0;
    --accent: #247A73;
    --accent-hover: #1B625C;
}
.stApp {
    background: var(--canvas);
    color: var(--ink);
    font-family: 'Inter', 'Segoe UI', system-ui, sans-serif;
}
header[data-testid="stHeader"] {
    background: rgba(248,250,252,.94);
    border-bottom: 1px solid var(--line);
}
[data-testid="stAppViewContainer"] > .main .block-container {
    max-width: 1400px;
    padding-top: 2.3rem;
    padding-bottom: 3rem;
}
h1,h2,h3,h4,p, [data-testid="stMarkdownContainer"] { color: var(--ink); }
h1,h2,h3 { letter-spacing: -.025em; }
[data-testid="stSidebar"] {
    background: #FFFFFF;
    border-right: 1px solid var(--line);
}
[data-testid="stSidebar"] > div:first-child { padding-top: 1.5rem; }
[data-testid="stSidebar"] h3 { color: var(--ink); font-size: 1rem; font-weight: 650; }
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span { color: #475569; }
[data-testid="stSidebar"] input,
[data-testid="stSidebar"] textarea,
[data-baseweb="select"] > div {
    background: var(--paper) !important;
    color: var(--ink) !important;
    border-color: #DCE4EA !important;
    border-radius: 9px !important;
}
[data-testid="stSidebar"] input:focus,
[data-testid="stSidebar"] textarea:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 2px rgba(36,122,115,.11) !important;
}
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p { font-weight: 550; }
[data-testid="stSidebar"] hr { border-color: var(--line); }
.main-title {
    color: #18313C;
    font-size: clamp(1.85rem, 3vw, 2.55rem);
    font-weight: 720;
    letter-spacing: -.045em;
    line-height: 1.25;
    margin: 0 0 .5rem;
}
.sub-title {
    color: var(--muted);
    font-size: .98rem;
    line-height: 1.6;
    margin-bottom: 1.7rem;
}
.metric-container {
    background: var(--paper);
    border: 1px solid var(--line);
    border-radius: 13px;
    padding: 1.1rem .85rem;
    text-align: left;
    min-height: 112px;
}
.metric-value {
    font-size: clamp(1.25rem, 2vw, 1.75rem);
    font-weight: 700;
    letter-spacing: -.035em;
    color: var(--ink);
    line-height: 1.4;
}
.metric-label {
    margin-top: .3rem;
    font-size: .78rem;
    line-height: 1.4;
    color: var(--muted);
    font-weight: 500;
}
div.stButton > button[kind="primary"] {
    background: var(--accent) !important;
    border: 1px solid var(--accent) !important;
    color: white !important;
    border-radius: 9px !important;
    padding: .55rem 1.1rem !important;
    font-weight: 600 !important;
    box-shadow: none !important;
    width: 100%;
}
div.stButton > button[kind="primary"]:hover {
    background: var(--accent-hover) !important;
    border-color: var(--accent-hover) !important;
}
.stTabs [data-baseweb="tab-list"] {
    gap: 1.4rem;
    border-bottom: 1px solid var(--line);
    background: transparent;
}
.stTabs [data-baseweb="tab"] {
    background: transparent;
    border: 0;
    border-radius: 0;
    padding: .85rem .1rem;
    color: var(--muted);
    font-weight: 550;
}
.stTabs [aria-selected="true"] {
    color: var(--accent) !important;
    border-bottom: 2px solid var(--accent) !important;
}
[data-testid="stDataFrame"] {
    background: var(--paper);
    border: 1px solid var(--line);
    border-radius: 12px;
    overflow: hidden;
}
[data-testid="stDownloadButton"] button {
    border-radius: 9px;
    border-color: #D5E0E5;
    color: #276A65;
}
[data-testid="stAlert"] { border-radius: 10px; }
[data-testid="stImage"] img { border-radius: 8px; }

/* --- Refined minimalist top toolbar --- */
header[data-testid="stHeader"],
[data-testid="stHeader"] {
    background: #F0F2F4 !important;
    border-bottom: 1px solid #E2E6EA !important;
    box-shadow: none !important;
}
[data-testid="stToolbar"] { background: transparent !important; }

/* --- Sidebar spacing & typography --- */
[data-testid="stSidebar"] {
    background: #FBFCFD !important;
    border-right: 1px solid #E5E9ED !important;
}
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
    padding: 2rem 1.05rem 1.75rem !important;
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3 {
    color: #243746 !important;
    font-size: .91rem !important;
    font-weight: 700 !important;
    letter-spacing: -.01em;
    margin: .2rem 0 .75rem;
}
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
    color: #4C6070 !important;
    font-size: .81rem !important;
    font-weight: 600 !important;
    letter-spacing: .005em;
}
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] {
    margin-bottom: .35rem !important;
}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] > div {
    min-width: 0;
}

/* Style the outer BaseWeb input surfaces, not just the inner input tag. */
[data-testid="stSidebar"] [data-testid="stTextArea"] [data-baseweb="textarea"],
[data-testid="stSidebar"] [data-testid="stTextInput"] [data-baseweb="input"],
[data-testid="stSidebar"] [data-testid="stNumberInput"] [data-baseweb="input"],
[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"] > div {
    background: #FFFFFF !important;
    border: 1px solid #DAE2E7 !important;
    border-radius: 10px !important;
    box-shadow: 0 1px 2px rgba(22, 43, 58, .035) !important;
    transition: border-color .18s ease, box-shadow .18s ease !important;
}
[data-testid="stSidebar"] [data-testid="stTextArea"] [data-baseweb="textarea"]:focus-within,
[data-testid="stSidebar"] [data-testid="stTextInput"] [data-baseweb="input"]:focus-within,
[data-testid="stSidebar"] [data-testid="stNumberInput"] [data-baseweb="input"]:focus-within,
[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"] > div:focus-within {
    border-color: #4D9A90 !important;
    box-shadow: 0 0 0 3px rgba(36, 122, 115, .10) !important;
}
[data-testid="stSidebar"] [data-testid="stTextArea"] textarea,
[data-testid="stSidebar"] [data-testid="stTextInput"] input,
[data-testid="stSidebar"] [data-testid="stNumberInput"] input {
    color: #243746 !important;
    background: transparent !important;
    font-size: .85rem !important;
    line-height: 1.55 !important;
    border: none !important;
    box-shadow: none !important;
}
[data-testid="stSidebar"] [data-testid="stTextArea"] textarea {
    min-height: 108px !important;
    padding: .7rem .75rem !important;
    font-family: 'SFMono-Regular', Consolas, 'Liberation Mono', monospace !important;
    font-size: .77rem !important;
    overflow-wrap: anywhere;
}
[data-testid="stSidebar"] [data-testid="stTextInput"] input { padding: .55rem .7rem !important; }
[data-testid="stSidebar"] [data-testid="stNumberInput"] button {
    color: #526876 !important;
    background: #F3F6F7 !important;
    border-left: 1px solid #E3E9ED !important;
}
[data-testid="stSidebar"] [data-testid="stNumberInput"] button:hover {
    background: #E9F2F0 !important;
    color: #247A73 !important;
}
[data-testid="stSidebar"] [data-testid="stSelectbox"] [data-baseweb="select"] > div {
    min-height: 40px !important;
}
[data-testid="stSidebar"] [data-testid="stSelectbox"] span {
    color: #243746 !important;
}

/* Keep slider controls consistent with the soft green accent. */
[data-testid="stSidebar"] [data-testid="stSlider"] [role="slider"] {
    background-color: #247A73 !important;
    border-color: #247A73 !important;
    box-shadow: 0 0 0 3px #FBFCFD !important;
}
[data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stThumbValue"],
[data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stTickBar"] {
    color: #247A73 !important;
}
[data-testid="stSidebar"] [data-testid="stSlider"] [data-baseweb="slider"] [data-testid="stSliderTrackFill"] {
    background: #247A73 !important;
}
[data-testid="stSidebar"] hr { margin: 1.1rem 0 !important; border-color: #E8EDF0 !important; }
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] {
    width: 100% !important;
    min-height: 43px;
    background: #247A73 !important;
    color: #FFFFFF !important;
    border: 1px solid #247A73 !important;
    border-radius: 10px !important;
    font-weight: 650 !important;
}
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] p {
    color: #FFFFFF !important;
}
[data-testid="stSidebar"] [data-testid="stBaseButton-primary"]:hover {
    background: #1B625C !important;
    border-color: #1B625C !important;
}

@media (max-width: 900px) {
    .metric-container { min-height: 100px; padding: .85rem .7rem; }
    .metric-value { font-size: 1.2rem; }
    .metric-label { font-size: .72rem; }
    [data-testid="stAppViewContainer"] > .main .block-container { padding-top: 1.2rem; }
}

/* Homepage: quiet, editorial welcome surface */
.pg-hero {background:#FFFFFF; border:1px solid #E5EAF0; border-radius:18px;
    padding:32px 36px; display:flex; align-items:center; gap:20px; overflow:hidden; margin:2px 0 24px;}
.pg-hero-copy {flex:1.15; min-width:0; position:relative; z-index:1;}
.pg-eyebrow {color:#247A73; font-size:11px; font-weight:750; letter-spacing:.12em; margin-bottom:12px;}
.pg-hero h2 {font-size:clamp(23px,2.35vw,33px); line-height:1.2; color:#1A3540;
    font-weight:720; letter-spacing:-.04em; margin:0 0 13px;}
.pg-hero p {color:#607482; font-size:14px; line-height:1.75; margin:0; max-width:480px;}
.pg-hero-meta {display:flex; flex-wrap:wrap; gap:9px; margin-top:22px;}
.pg-hero-meta span {background:#EEF5F3; color:#34756F; padding:7px 11px; border-radius:7px;
    font-size:11px; font-weight:650;}
.pg-hero-visual {flex:.85; min-width:210px; max-width:370px;}
.pg-section-title {font-size:18px; letter-spacing:-.025em; font-weight:720; color:#233E4A;
    margin:8px 0 5px;}
.pg-section-sub {font-size:12px; color:#7B8B96; margin:0 0 15px;}
.pg-step-grid {display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:14px; margin-bottom:26px;}
.pg-step {background:white; border:1px solid #E5EAF0; border-radius:13px; padding:19px 20px 18px;}
.pg-step-top {display:flex; justify-content:space-between; align-items:center; margin-bottom:13px;}
.pg-step-num {font-size:12px; color:#247A73; font-weight:750;}
.pg-step-icon {width:33px; height:33px; background:#EDF5F3; border-radius:9px;
    color:#247A73; display:flex; align-items:center; justify-content:center; font-size:17px;}
.pg-step h3 {font-size:14px; letter-spacing:-.01em; color:#233E4A; margin:0 0 7px;}
.pg-step p {font-size:12px; color:#718391; line-height:1.65; margin:0;}
.pg-bottom {display:grid; grid-template-columns:1.25fr .75fr; gap:14px;}
.pg-panel {background:white; border:1px solid #E5EAF0; border-radius:13px; padding:21px 23px;}
.pg-panel h3 {font-size:14px; color:#233E4A; margin:0 0 13px;}
.pg-feature-row {display:flex; flex-wrap:wrap; gap:9px;}
.pg-feature {font-size:11px; color:#526C78; border:1px solid #E4EBEE; border-radius:7px; padding:8px 10px;}
.pg-small {color:#738693; font-size:12px; line-height:1.75; margin:0;}
@media (max-width:900px) {
    .pg-hero {padding:24px;}
    .pg-hero-visual {min-width:135px;}
    .pg-step-grid {grid-template-columns:1fr;}
    .pg-bottom {grid-template-columns:1fr;}
}
@media (max-width:640px) {
    .pg-hero {padding:21px; display:block;}
    .pg-hero-visual {max-width:250px; margin:12px auto -10px;}
}

/* --- Layout refinement: compact sidebar + quiet brand banner --- */
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
    padding-top: .35rem !important;
}
[data-testid="stSidebar"] > div:first-child { padding-top: 0 !important; }
/* Streamlit sidebar's topmost content block can have its own gap */
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] > div:first-child {
    padding-top: 0 !important;
}
.main-title {
    display: block;
    background: linear-gradient(110deg, #E8F1EF 0%, #F0F4F5 65%, #F7F9FA 100%);
    border: 1px solid #E1EAE8;
    border-radius: 14px;
    padding: 17px 25px;
    margin: 0 0 11px;
    color: #183D43;
}
.sub-title { margin-bottom: 1.35rem; }
.pg-hero {
    display: block;
    position: relative;
    padding: 29px 34px;
    isolation: isolate;
}
.pg-hero-copy { position: relative; z-index: 2; width: 100%; }
.pg-hero h2 {
    font-size: clamp(23px, 2vw, 30px);
    letter-spacing: -.035em;
    white-space: nowrap;
}
.pg-hero p {
    font-size: 12.5px;
    line-height: 1.65;
    max-width: none;
    white-space: nowrap;
}
.pg-hero-visual {
    position: absolute;
    z-index: 0;
    right: 12px;
    top: 50%;
    transform: translateY(-50%);
    width: 260px;
    opacity: 1;
    filter: none;
    pointer-events: none;
}
.pg-hero-meta { margin-top: 18px; }
@media (max-width: 1150px) {
    .pg-hero h2, .pg-hero p { white-space: normal; }
    .pg-hero p { max-width: 95%; }
    .pg-hero-visual { opacity: 1; width: 190px; right: 8px; }
}
@media (max-width: 640px) {
    .main-title { padding: 13px 17px; }
    .pg-hero { padding: 23px 19px; }
    .pg-hero-visual { display:block; position:relative; width:min(100%,240px); max-width:240px; top:auto; right:auto; transform:none; margin:10px auto 0; }
}

/* Sidebar typography: readable and consistent input styling */
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3 {
    font-size: 1.20rem !important;
    font-weight: 750 !important;
    letter-spacing: -.02em;
    color: #183D43 !important;
    margin-bottom: 0.65rem !important;
}
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] label {
    font-size: 0.94rem !important;
    font-weight: 650 !important;
    color: #283F4A !important;
    line-height: 1.5 !important;
}
[data-testid="stSidebar"] input,
[data-testid="stSidebar"] textarea,
[data-testid="stSidebar"] [data-baseweb="select"] input {
    font-size: 0.98rem !important;
    font-weight: 600 !important;
    line-height: 1.55 !important;
}
[data-testid="stSidebar"] textarea { font-family: ui-monospace, SFMono-Regular, Consolas, monospace !important; }
[data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stThumbValue"],
[data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stTickBar"] {
    font-size: 0.91rem !important;
    font-weight: 650 !important;
}
/* Bring the SVG away from the outer border while preserving the single-line headline */
.pg-hero-visual { right: 68px; width: 240px; }
@media (max-width: 1150px) and (min-width: 641px) {
    .pg-hero-visual { right: 24px; width: 185px; }
}
@media (max-width: 640px) {
    .pg-hero-visual { right: auto; width: min(100%, 240px); }
}
</style>
""", unsafe_allow_html=True)


# ==========================================
# 2. 原生逆合成算法核心逻辑[cite: 3]
# ==========================================

def get_qmdesc(sets, smiles, normalize=True, in_train=True):
    if os.path.exists('./data/%s_qmdesc.pickle' % sets):
        with open('./data/%s_qmdesc.pickle' % sets, 'rb') as file:
            df = pickle.load(file)
    else:
        handler = ReactivityDescriptorHandler()
        results = []
        for smi in tqdm(smiles):
            results.append(handler.predict(smi))
        df = pd.DataFrame(results)
        invalid = check_chemprop_out(df)
        print(invalid)

    if not normalize:
        return df

    if in_train:
        df, scalers = min_max_normalize(df)
        pickle.dump(scalers, open('./data/scalers.pkl', 'wb'))
    else:
        scalers = pickle.load(open('./data/scalers.pkl', 'rb'))
        df, _ = min_max_normalize(df, scalers=scalers)

    return df


def get_id_template(a, class_n):
    edit_idx = a // class_n
    template = a % class_n
    return (edit_idx, template)


def output2edit(out, top_num):
    class_n = out.size(-1)
    readout = out.cpu().detach().numpy().reshape(-1)
    output_rank = np.flip(np.argsort(readout))
    output_rank = [r for r in output_rank if get_id_template(r, class_n)[1] != 0][:top_num]
    selected_edit = [get_id_template(a, class_n) for a in output_rank]
    selected_proba = [readout[a] for a in output_rank]
    return selected_edit, selected_proba


def combined_edit(atom_out, bond_out, top_num):
    edit_id_a, edit_proba_a = output2edit(atom_out, top_num)
    edit_id_b, edit_proba_b = output2edit(bond_out, top_num)
    edit_id_c = edit_id_a + edit_id_b
    edit_type_c = ['a'] * top_num + ['b'] * top_num
    edit_proba_c = edit_proba_a + edit_proba_b
    edit_rank_c = np.flip(np.argsort(edit_proba_c))[:top_num]
    edit_type_c = [edit_type_c[r] for r in edit_rank_c]
    edit_id_c = [edit_id_c[r] for r in edit_rank_c]
    edit_proba_c = [edit_proba_c[r] for r in edit_rank_c]
    return edit_type_c, edit_id_c, edit_proba_c


def get_edit_smarts_retro(smiles):
    mol = Chem.MolFromSmiles(smiles)
    A = [a.GetSymbol() for a in mol.GetAtoms()]
    B = []
    for bond in mol.GetBonds():
        bond_smart = bond.GetSmarts()
        if bond_smart == '':
            bond_smart = '@' if bond.GetIsAromatic() else '-'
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
    return atom_logits * atom_mask, bond_logits * bond_mask


def get_k_predictions(input_pred):
    atom_templates = pd.read_csv('./data/USPTO_50K_new/atom_templates.csv')
    bond_templates = pd.read_csv('./data/USPTO_50K_new/bond_templates.csv')
    template_infos = pd.read_csv('./data/USPTO_50K_new/template_infos.csv')

    raw_prediction = input_pred
    all_prediction = defaultdict(list)

    args = {}
    args['atom_templates'] = {atom_templates['Class'][i]: atom_templates['Template'][i] for i in atom_templates.index}
    args['bond_templates'] = {bond_templates['Class'][i]: bond_templates['Template'][i] for i in bond_templates.index}
    args['template_infos'] = {template_infos['Template'][i]: {'edit_site': eval(template_infos['edit_site'][i]),
                                                              'change_H': eval(template_infos['change_H'][i]),
                                                              'change_C': eval(template_infos['change_C'][i]),
                                                              'change_S': eval(template_infos['change_S'][i])} for i in
                              template_infos.index}
    product = raw_prediction[0]
    predictions = raw_prediction[1:]

    for prediction in predictions:
        mol, pred_site, template, template_info, score = read_prediction(product, prediction,
                                                                         args['atom_templates'],
                                                                         args['bond_templates'],
                                                                         args['template_infos'], raw=True)
        local_template = '>>'.join(['(%s)' % smarts for smarts in template.split('_')[0].split('>>')])
        try:
            decoded_smiles = decode_localtemplate(mol, pred_site, local_template, template_info)
            if decoded_smiles is None or str((decoded_smiles, score)) in all_prediction:
                continue
        except Exception as e:
            print(e)
            continue

        if '.' in decoded_smiles:
            str_list = sorted(decoded_smiles.strip().split('.'))
            mols = [Chem.MolFromSmiles(smi) for smi in str_list]
            if None in mols:
                continue
            all_prediction['.'.join(str_list)].append((score, local_template))
        else:
            mol = Chem.MolFromSmiles(decoded_smiles)
            if mol:
                all_prediction[decoded_smiles].append((score, local_template))

        if len(all_prediction) >= 50:
            break

    return all_prediction


def merge(reactant_d):
    ret = []
    for reactant, l in reactant_d.items():
        ss, ts = zip(*l)
        ret.append((reactant, sum(ss), list(ts)[0]))
    if not ret:
        return [], [], []
    reactants, scores, templates = zip(*sorted(ret, key=lambda item: item[1], reverse=True))
    return list(reactants), list(scores), list(templates)


def write_one_edits(args, model, smi_data):
    model.eval()
    with torch.no_grad():
        bg, qms = smi_data
        smiles = bg[0][0]
        batch_atom_logits, batch_bond_logits = model(bg, qms)

        atom_logits = nn.Softmax(dim=1)(batch_atom_logits)
        bond_logits = nn.Softmax(dim=1)(batch_bond_logits)

        atom_logits, bond_logits = mask_prediction(smiles, atom_logits, bond_logits, args.site_templates)
        pred_types, pred_sites, pred_scores = combined_edit(atom_logits, bond_logits, args.top_num)
        raw_predictions = [smiles] + [(pred_types[i], pred_sites[i][0], pred_sites[i][1], round(pred_scores[i], 3)) for
                                      i in range(args.top_num)]

    results = get_k_predictions(raw_predictions)
    reactants, scores, templates = merge(results)
    return reactants, scores, templates


def run_retrosynthesis(smi, expansion_topk):
    """包裹原生 inputs 逻辑，防止 Streamlit 解析 argparse 冲突[cite: 3]"""
    parser = ArgumentParser('model training arguements')
    parser.add_argument('-g', '--gpu', default='cuda:1')
    parser.add_argument('--BE_matrix', default=True)
    parser.add_argument('-d', '--dataset', default='USPTO_50K_new')
    parser.add_argument('-c', '--config', default='default_config.json')
    parser.add_argument('-b', '--batch-size', type=int, default=16)
    parser.add_argument('-nw', '--num-workers', type=int, default=8)
    parser.add_argument('-k', '--top_num', default=100)
    parser.add_argument('-pe', '--print-every', type=int, default=20)
    parser.add_argument('--use_class', type=bool, default=False)
    parser.add_argument('--hidden_size', type=int, default=900)
    parser.add_argument('--node_out_feats', type=int, default=600)
    parser.add_argument('--num_heads', type=int, default=6)
    parser.add_argument('--activation', default='ReLU')
    parser.add_argument('--depth', type=int, default=6)
    parser.add_argument('--bias', type=bool, default=False)
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--featurizer', type=bool, default=False)
    parser.add_argument('--atom_attention', type=bool, default=False)
    parser.add_argument('--bond_attention', type=bool, default=True)
    parser.add_argument('--bond_fast_attention', type=bool, default=False)
    parser.add_argument('--no_features_scaling', type=bool, default=True)
    parser.add_argument('--f_scale', type=float, default=0.45)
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

    try:
        args = parser.parse_args()
    except:
        args = parser.parse_args([])  # 防止 Streamlit 环境下的命令行参数冲突

    args.top_num = expansion_topk
    args.mode = 'test'
    args.device = torch.device(args.gpu) if torch.cuda.is_available() else torch.device('cpu')

    model_name = 'RetroModel_49.pth'
    args.model_path = f'./models/USPTO50K_new_molqm_batt_20260506_900/{model_name}'
    args.data_dir = f'./data/{args.dataset}'

    args = get_configure(args)
    args = get_site_templates(args)

    model = MoleculeModel(args)
    model = model.to(args.device)

    smiles = [[smi]]
    qmdesc = get_qmdesc('pred', smiles[0], in_train=False)
    mol = Chem.MolFromSmiles(smiles[0][0])
    num_atoms = mol.GetNumAtoms()
    num_bonds = mol.GetNumBonds()

    qm_series = qmdesc.iloc[0]
    partial_charge = torch.FloatTensor(qm_series['partial_charge'].reshape(-1, 1))[:num_atoms, :]
    fukui_elec = torch.FloatTensor(qm_series['fukui_elec'].reshape(-1, 1))[:num_atoms, :]
    fukui_neu = torch.FloatTensor(qm_series['fukui_neu'].reshape(-1, 1))[:num_atoms, :]
    nmr = torch.FloatTensor(qm_series['NMR'].reshape(-1, 1))[:num_atoms, :]
    bond_distance = qm_series['distance_matrix']
    bond_order = qm_series['bond_order']

    dist = np.zeros((num_bonds * 2, 1), dtype=float)
    bond_od = np.zeros((num_bonds * 2, 1), dtype=float)

    for i in range(num_bonds):
        bond = mol.GetBondWithIdx(i)
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        dist[2 * i, :] = bond_distance[u, v]
        dist[2 * i + 1, :] = bond_distance[u, v]
        bond_od[2 * i, :] = bond_order[u, v]
        bond_od[2 * i + 1, :] = bond_order[u, v]

    x_node = torch.cat((partial_charge, fukui_elec, fukui_neu, nmr), dim=1)
    qm_atom = x_node
    qm_bond = torch.cat((torch.FloatTensor(dist), torch.FloatTensor(bond_od)), dim=1)

    smiles_data = (smiles, (qm_atom, qm_bond))
    model.load_state_dict(torch.load(args.model_path, map_location=args.device))

    reactants, scores, templates = write_one_edits(args, model, smiles_data)
    return {'reactants': reactants, 'scores': scores, 'template': templates}


# ==========================================
# 3. UI 主界面渲染
# ==========================================

st.markdown('<div class="main-title">🧪 RetroMG: Retrosynthesis Prediction Platform</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Quantum Mechanics-Informed Neural Reaction Template Disconnection System</div>',
            unsafe_allow_html=True)

# 侧边栏参数控制面板
st.sidebar.markdown("### Generation Setting")

# 预置推荐分子库（直接从原生脚本的测试用例中提取）[cite: 3]
preset_molecules = {
    "Custom SMILES": "",
    "Test: Default Amlexanox": "O=C(NC1=CC=C(C(F)(F)F)C=C1)C1=NC=CC(OC2=CC=CC=C2)=C1",
    "Test: Ceritinib": "O=S(=O)(C=1C=CC=CC1NC2=NC(=NC=C2Cl)NC=3C=C(C(=CC3OC(C)C)C4CCNCC4)C)C(C)C",
    "Test: Deferasirox": "O=C(C1=CC=C(C=C1)N2N=C(N=C2C3=CC=CC=C3O)C4=CC=CC=C4O)O",
    "Test: Tienilic Acid": "O=C(COC1=C(C(Cl)=C(C=C1)C(C2=CC=CS2)=O)Cl)O"
}

selected_preset = st.sidebar.selectbox("Quick Select Target Molecule", list(preset_molecules.keys()))

default_smi = preset_molecules[
    selected_preset] if selected_preset != "Custom SMILES" else "O=C(NC1=CC=C(C(F)(F)F)C=C1)C1=NC=CC(OC2=CC=CC=C2)=C1"

target_smiles = st.sidebar.text_area(
    "Target Product SMILES",
    value=default_smi,
    height=100,
    help="Enter the target molecule SMILES string to disconnect into precursor reactants."
)

expansion_topk = st.sidebar.slider(
    "Top-K Expansion Limit",
    min_value=10, max_value=200, value=50, step=10,
    help="Maximum candidate templates to evaluate."
)

st.sidebar.markdown("---")
st.sidebar.markdown("### 🎨 Gallery Settings")
gallery_cols = st.sidebar.selectbox("Gallery Grid Columns", options=[2, 3, 4], index=1)

# 运行逆合成预测
# --- Homepage presentation only; inference pipeline below remains unchanged ---
# Shown until the prediction button is pressed. No example routes are fabricated.
if not st.session_state.get("retromg_prediction_started", False):
    st.markdown("""
    <div class="pg-hero">
      <div class="pg-hero-copy">
        <div class="pg-eyebrow">RETROSYNTHESIS WORKSPACE</div>
        <h2>From target molecules to synthetic possibilities.</h2>
        <p>Explore retrosynthetic disconnections with a quantum-informed model. Select a target and review precursor candidates.</p>
        <div class="pg-hero-meta"><span>Target SMILES</span><span>QM descriptors</span><span>Template decoding</span></div>
      </div>
      <div class="pg-hero-visual" aria-hidden="true">
        <svg viewBox="0 0 360 230" width="100%" xmlns="http://www.w3.org/2000/svg">
          <rect x="13" y="17" width="334" height="196" rx="20" fill="#EAF4F1"/>
          <g stroke="#70AFA0" stroke-width="2.1" fill="none" stroke-linejoin="round">
            <path d="M95 90l38 -22 38 22v44l-38 22-38 -22z M133 68V38l27 -16 M171 90l38 -22 37 22v44l-37 22-38 -22 M246 90l29 -17 M246 134l29 19"/>
            <path d="M103 95v34 M141 77l22 13 M209 77l29 17 M209 145l29 -17" stroke-width="1.4"/>
            <path d="M133 156v26 M120 193l13 -11 13 11"/>
          </g>
          <g fill="#197A70" stroke="#FFFFFF" stroke-width="3">
            <circle cx="95" cy="90" r="6"/><circle cx="171" cy="134" r="6"/><circle cx="246" cy="90" r="6"/>
            <circle cx="275" cy="153" r="6"/>
          </g>
          <g fill="#D88752" stroke="#FFFFFF" stroke-width="3">
            <circle cx="160" cy="22" r="6"/><circle cx="275" cy="73" r="6"/>
          </g>
          <circle cx="285" cy="40" r="14" fill="#FFFFFF" stroke="#D6E8E2"/>
          <path d="M279 40h12 M285 34v12" stroke="#247A73" stroke-width="2" stroke-linecap="round"/>
          <circle cx="66" cy="158" r="5" fill="#79BCAA"/><circle cx="287" cy="181" r="4" fill="#79BCAA"/>
          <path d="M36 47h48 M36 55h27 M291 192h30" stroke="#9AC8BB" stroke-width="3" stroke-linecap="round"/>
        </svg>
      </div>
    </div>
    <div class="pg-section-title">Your workflow</div>
    <p class="pg-section-sub">A simple three-step process for retrosynthesis prediction.</p>
    <div class="pg-step-grid">
      <div class="pg-step"><div class="pg-step-top"><span class="pg-step-num">01 / INPUT</span><span class="pg-step-icon">⌬</span></div>
        <h3>Select a target molecule</h3><p>Select a preset or enter a target product SMILES in the sidebar.</p></div>
      <div class="pg-step"><div class="pg-step-top"><span class="pg-step-num">02 / PREDICT</span><span class="pg-step-icon">✳</span></div>
        <h3>Predict disconnections</h3><p>Choose the Top-K expansion limit and run retrosynthesis prediction.</p></div>
      <div class="pg-step"><div class="pg-step-top"><span class="pg-step-num">03 / EXPLORE</span><span class="pg-step-icon">▦</span></div>
        <h3>Inspect precursor routes</h3><p>Review precursor structures, template scores, and ranked predictions.</p></div>
    </div>
    <div class="pg-bottom">
      <div class="pg-panel"><h3>Available results</h3><div class="pg-feature-row">
        <span class="pg-feature">2D precursor structures</span><span class="pg-feature">Template scores</span>
        <span class="pg-feature">Top-K ranking</span><span class="pg-feature">Reaction templates</span>
        <span class="pg-feature">Route candidates</span><span class="pg-feature">Score distribution</span>
        <span class="pg-feature">CSV export</span></div></div>
      <div class="pg-panel"><h3>Ready to begin?</h3>
        <p class="pg-small">Use the sidebar to choose a target. Click <b>Predict Retrosynthetic Routes</b>
        to predict precursor candidates. Results will appear here.</p></div>
    </div>
    """, unsafe_allow_html=True)

if st.sidebar.button("🚀 Predict Retrosynthetic Routes", type="primary"):
    st.session_state["retromg_prediction_started"] = True
    if not target_smiles.strip() or Chem.MolFromSmiles(target_smiles.strip()) is None:
        st.error("Invalid Target SMILES! Please check input molecule structure.")
    else:
        # 显示目标分子 2D 预览
        st.markdown("### 🎯 Target Molecule Preview")
        target_mol = Chem.MolFromSmiles(target_smiles.strip())
        col_img, col_info = st.columns([1, 2])
        with col_img:
            img = Draw.MolToImage(target_mol, size=(300, 200))
            st.image(img, caption="Target Structure")
        with col_info:
            st.code(target_smiles.strip(), language="text")
            st.info(
                "Computing Quantum Mechanical Reactivity Descriptors (Partial Charge, Fukui Functions, NMR, Bond Orders)...")

        # 运行逆合成模型计算
        with st.spinner("Executing neural template search & disconnection..."):
            try:
                res = run_retrosynthesis(target_smiles.strip(), expansion_topk)
                reactants = res.get('reactants', [])
                scores = res.get('scores', [])
                templates = res.get('template', [])

                if len(reactants) == 0:
                    st.warning("No valid retrosynthetic precursor routes could be decoded.")
                else:
                    st.success(
                        f"Disconnection Complete! Generated **{len(reactants)}** plausible precursor candidate routes.")

                    # 构建 DataFrame 数据表
                    df_res = pd.DataFrame({
                        "Rank": [i + 1 for i in range(len(reactants))],
                        "Reactants_SMILES": reactants,
                        "Confidence_Score": [round(s, 4) for s in scores],
                        "Reaction_Template": templates
                    })

                    # KPI 统计面板
                    m1, m2, m3 = st.columns(3)
                    with m1:
                        st.markdown(f'''
                            <div class="metric-container">
                                <div class="metric-value">{len(df_res)}</div>
                                <div class="metric-label">Predicted Precursor Routes</div>
                            </div>
                        ''', unsafe_allow_html=True)
                    with m2:
                        top_score = df_res['Confidence_Score'].iloc[0] if not df_res.empty else 0
                        st.markdown(f'''
                            <div class="metric-container">
                                <div class="metric-value">{top_score}</div>
                                <div class="metric-label">Top Candidate Score</div>
                            </div>
                        ''', unsafe_allow_html=True)
                    with m3:
                        avg_score = round(df_res['Confidence_Score'].mean(), 4) if not df_res.empty else 0
                        st.markdown(f'''
                            <div class="metric-container">
                                <div class="metric-value">{avg_score}</div>
                                <div class="metric-label">Average Score</div>
                            </div>
                        ''', unsafe_allow_html=True)

                    st.write("")

                    # 结果选项卡
                    tab1, tab2, tab3 = st.tabs([
                        "🛤️ Precursor Pathways Table",
                        "🖼️ 2D Reactant Gallery",
                        "📈 Confidence Score Distribution"
                    ])

                    # TAB 1: 数据表格与导出
                    with tab1:
                        st.subheader("Predicted Synthetic Disconnections")
                        st.dataframe(df_res, use_container_width=True, height=400)

                        csv = df_res.to_csv(index=False).encode('utf-8')
                        st.download_button(
                            label="📥 Download Retrosynthesis Route CSV",
                            data=csv,
                            file_name='retrosynthesis_predictions.csv',
                            mime='text/csv'
                        )

                    # TAB 2: Reactant 2D 图像画廊
                    with tab2:
                        st.subheader("Precursor Candidates (2D Render)")
                        preview_n = min(12, len(df_res))

                        mols_list = []
                        legends_list = []
                        for idx, row in df_res.head(preview_n).iterrows():
                            # 逆合成结果可能包含多个底物，用 '.' 分隔
                            r_smi = row['Reactants_SMILES']
                            m = Chem.MolFromSmiles(r_smi)
                            if m:
                                mols_list.append(m)
                                legends_list.append(f"Rank #{row['Rank']} | Score: {row['Confidence_Score']}")

                        if mols_list:
                            grid_img = Draw.MolsToGridImage(
                                mols_list,
                                molsPerRow=gallery_cols,
                                subImgSize=(350, 250),
                                legends=legends_list
                            )
                            st.image(grid_img, use_container_width=True)

                    # TAB 3: 分数分布柱状图
                    with tab3:
                        st.subheader("Model Prediction Confidence Chart")
                        st.bar_chart(df_res.set_index("Rank")["Confidence_Score"], color="#38bdf8")

            except Exception as e:
                st.error(f"Error during retrosynthesis execution: {e}")
