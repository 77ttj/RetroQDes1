import torch
import logging
import time

from MCTS.utils.prepare_methods import prepare_starting_molecules, \
    prepare_graph_planner
from MCTS.utils.smiles_process import smiles_to_fp, reaction_smarts_to_fp
from MCTS.model.eg_network import EG_MLP
from MCTS.utils.logger import setup_logger
import numpy as np
import os
from stock_standardization import check_route_coverage
dirpath = os.path.dirname(os.path.abspath(__file__))
from route_visualizer import visualize_route
# 开启CUDA同步调试
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"

class RSPlanner:
    def __init__(self,
                 gpu=1,
                 expansion_topk=50,
                 iterations=500,
                 use_value_fn=False,
                 starting_molecules=dirpath+'/MCTS/dataset/origin_dict_canonical.pkl',
                 save_folder=dirpath+'/MCTS/one_step_model',
                 value_model='best_egn_for_emol_2.pt',
                 viz=False,
                 viz_dir='viz',
                 top_k_routes=5,
                 extra_iterations=200,
                 ):


        device = torch.device('cuda:%d' % gpu if gpu >= 0 else 'cpu')
        starting_mols = prepare_starting_molecules(starting_molecules)
        self.use_value_fn = use_value_fn
        # one_step = prepare_mlp(mlp_templates, mlp_model_dump)

        if use_value_fn: #
            print('use_fn')
            model = EG_MLP(
                n_layers=1,
                fp_dim=4096,
                latent_dim=256,
                dropout_rate=0.1,
                device=device
            ).to(device)
            model_f = '%s/%s' % (save_folder, value_model)
            logging.info('Loading Experience Guidance Network from %s' % model_f)
            model.load_state_dict(torch.load(model_f, map_location=device))
            model.eval()

            def value_fn(mol, template):
                mol_fp = smiles_to_fp(mol, fp_dim=2048).reshape(1, -1)
                template_fp = reaction_smarts_to_fp(template, fp_dim=2048).reshape(1, -1)
                fp = np.hstack((mol_fp, template_fp))
                fp = torch.FloatTensor(fp).to(device)
                v = model(fp).item()
                return v
        else:
            value_fn = lambda x,y: 0.5

        # self.plan_handle = prepare_graph_planner(
        #     # one_step=one_step,
        #     value_fn=value_fn,
        #     starting_mols=starting_mols,
        #     expansion_topk=expansion_topk,
        #     iterations=iterations,
        #     viz=viz,
        #     viz_dir=viz_dir
        # )
        self.plan_handle = prepare_graph_planner(
            value_fn=value_fn,
            starting_mols=starting_mols,
            expansion_topk=expansion_topk,
            iterations=iterations,
            viz=viz,
            viz_dir=viz_dir,
            top_k_routes=top_k_routes,
            extra_iterations=extra_iterations
        )

    # def plan(self, target_mol, target_molid = 0):
    #     t0 = time.time()
    #     succ, route, msg, expressions = self.plan_handle(target_mol,target_molid)
    #
    #     if succ:
    #         result = {
    #             'succ': succ,
    #             'time': time.time() - t0,
    #             'iter': msg[0],
    #             'routes': route.serialize(),
    #             'route_len': route.length,
    #             'expand_model_call': msg[1],
    #             'value_model_call': 0,
    #             'reaction_nodes_lens': msg[3],
    #             'mol_nodes_lens': msg[4]
    #         }
    #         if self.use_value_fn:
    #             result['value_model_call'] = msg[2]
    #         visualize_route(
    #             result,
    #             output_path="synthesis_route_Comp3-1.png"
    #         )
    #         return result
    #
    #     else:
    #         logging.info('Synthesis path for %s not found. Please try increasing '
    #                      'the number of iterations.' % target_mol)
    #         return None
    def plan(self, target_mol, target_molid=0):

        t0 = time.time()

        succ, routes, msg, expressions = self.plan_handle(
            target_mol,
            target_molid
        )

        if not succ or not routes:

            logging.info(
                "Synthesis path for %s not found.",
                target_mol
            )

            return None

        # Best synthesis route
        best_route = routes[0]

        # Store all candidate routes
        all_routes = []

        for rank, route in enumerate(routes, start=1):

            route_info = {

                "rank": rank,

                "routes": route.serialize(),

                "route_len": route.length

            }

            all_routes.append(route_info)

        result = {

            "succ": True,

            "time": time.time() - t0,

            "iter": msg[0],

            "first_solution_iter": msg[5],

            "routes": best_route.serialize(),

            "route_len": best_route.length,

            "num_routes": len(all_routes),

            "all_routes": all_routes,

            "expand_model_call": msg[1],

            "value_model_call": (
                msg[2] if self.use_value_fn else 0
            ),

            "reaction_nodes_lens": msg[3],

            "mol_nodes_lens": msg[4]
        }

        # Visualize all candidate routes
        for route_info in all_routes:

            rank = route_info["rank"]

            route_result = {

                "succ": True,

                "routes": route_info["routes"],

                "route_len": route_info["route_len"]
            }

            visualize_route(
                route_result,
                output_path=(
                    f"results/mol_{target_molid}/"
                    f"route_{rank}.png"
                )
            )

        return result


if __name__ == '__main__':

    # planner = RSPlanner(
    #     gpu=1,
    #     use_value_fn=True,
    #     iterations=500,
    #     expansion_topk=50,
    #     viz = False
    # )
    planner = RSPlanner(
        gpu=1,
        use_value_fn=True,
        iterations=500,
        expansion_topk=70,
        top_k_routes=10,
        extra_iterations=70,
        viz=False
    )

    #result = planner.plan('CC1CNC(=O)C2=C3N=C(C=CN3N=C2)NC(C)C2=CC(F)=CC=C2O1', target_molid='Repotrectinib_test')
    #result = planner.plan('COC1=CC(N2CCNC[C@@H]2C)=NC=C1C1=CN=C(N)C(O[C@H](C)C2=C(Cl)C(F)=CC=C2Cl)=C1', target_molid='Envonalkib_test')
    result = planner.plan('[H][C@]12C[C@H](OC3=CC=C(CC4=CC(C5O[C@H](CO)[C@@H](O)[C@H](O)[C@H]5O)=CC=C4Cl)C=C3)C[C@@]1([H])C2',target_molid='Janagliflozin_test')
    # O=C(NC1=CN=C(N[C@H]2CC[C@H](NC3=NC=C(OC(F)F)C=N3)C2)C=C1)C1=CC=CC=C1
    #result = planner.plan('C=CC(=O)NC1=CC(NC2=NC(C3=CN(C)C4=C3C=CC=C4)=CC=N2)=C(OC)C=C1OCCN(C)C', target_molid='Rezivertinib_test')
    print(result)
    if result:

        print("=" * 70)

        print("Total routes:", result["num_routes"])

        print(
            "First solution iteration:",
            result["first_solution_iter"]
        )

        print("Total iterations:", result["iter"])

        print("Best route length:", result["route_len"])

        print("Search time:", result["time"])

        for route in result["all_routes"]:
            print("=" * 70)

            print("Rank:", route["rank"])

            print("Route length:", route["route_len"])

            print("Route:", route["routes"])

        check_route_coverage(
            result,
            output_path="results/route_stock_coverage.csv"
        )
    # result = planner.plan('CCOC(=O)c1nc(N2CC[C@H](NC(=O)c3nc(C(F)(F)F)c(CC)[nH]3)[C@H](OC)C2)sc1C')
    # print(result)
    #
    # result = planner.plan('CC(C)c1ccc(-n2nc(O)c3c(=O)c4ccc(Cl)cc4[nH]c3c2=O)cc1')
    # print(result)

