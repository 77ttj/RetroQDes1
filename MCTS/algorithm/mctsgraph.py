import os
import numpy as np
import logging
from MCTS.algorithm.search_tree import SearchTree
import pickle
from qm_scaler import get_atoms

# def mctsgraph(target_mol, target_mol_id, starting_mols, expand_fn, value_fn,
#             iterations, viz=False, viz_dir=None):
def mctsgraph(target_mol,
              target_mol_id,
              starting_mols,
              expand_fn,
              value_fn,
              iterations,
              viz=False,
              viz_dir=None,
              top_k_routes=5,
              extra_iterations=200):
    search_tree = SearchTree(
        target_mol=target_mol,
        building_blocks=starting_mols,
        value_fn=value_fn
    )

    i = -1
    m_last = None
    # MCTS parameter
    C = 0.5
    # Load supported elements for NMR normalization
    with open('./data/scalers.pkl', 'rb') as f:
        scalers = pickle.load(f)

    supported_atoms = set(scalers['NMR'].keys())
    # if not search_tree.succ:
    #     for i in range(iterations):
    #         # apply tree policy until reach the leaf node
    #         m_next = search_tree.root
    #         last_R_visit_time = i+1
    #         while m_next.children_list() != None:
    #             # at mol node select according to PUCT
    #             reaction_nodes = m_next.children_list()
    #
    #             reaction_Qvalue = [reaction_node.v_self() for reaction_node in reaction_nodes]
    #
    #             reaction_pro = [reaction_node.v_pro() for reaction_node in reaction_nodes]
    #
    #             reaction_visit_time = [reaction_node.v_visit_time() for reaction_node in reaction_nodes]
    #
    #             reaction_a = [reaction_Qvalue[i]/reaction_visit_time[i]+C*reaction_pro[i]*(last_R_visit_time)**0.5/(1+reaction_visit_time[i]) for i in range(len(reaction_pro))]
    #
    #             m_next = reaction_nodes[np.argmax(reaction_a)]
    #
    #
    #
    #             last_R_visit_time = m_next.v_visit_time()
    #
    #             # at reaction node see reaction_node.select_child()
    #             m_next = m_next.select_child()
    #
    #
    #         if m_next == search_tree.root and m_next.open == False:
    #             break
            # assert m_next.open
    # first_solution_iter = None
    #
    # completed_iterations = 0
    # ==================================================
    # Adaptive early stopping parameters
    # ==================================================

    # First successful iteration
    first_solution_iter = None

    # Number of completed iterations
    completed_iterations = 0

    # Check route quality every 10 iterations
    check_interval = 10

    # Stop after 20 iterations without improvement
    patience = 20

    # Best route length
    best_length = float("inf")

    # Last improvement iteration in Phase 2
    last_improvement = 0

    # Store routes when early stopping is triggered
    early_routes = None
    # Save the first successful route
    first_solution_route = None

    # Save the best candidates obtained during searching
    best_candidates = []

    if not search_tree.succ:

        for i in range(iterations):

            # ==================================================
            # Phase 1: original MCTS
            # ==================================================

            if not search_tree.succ:

                m_next = search_tree.root

                last_R_visit_time = i + 1

                while m_next.children_list() is not None:

                    reaction_nodes = m_next.children_list()

                    reaction_a = []

                    for reaction in reaction_nodes:

                        q = reaction.v_self()

                        p = reaction.v_pro()

                        n = reaction.v_visit_time()

                        score = (
                            q / n
                            + C * p
                            * (last_R_visit_time ** 0.5)
                            / (1 + n)
                        )

                        reaction_a.append(score)

                    best_reaction = reaction_nodes[
                        np.argmax(reaction_a)
                    ]

                    last_R_visit_time = (
                        best_reaction.v_visit_time()
                    )

                    m_next = best_reaction.select_child()

                if (
                    m_next == search_tree.root
                    and not m_next.open
                ):
                    break

            # ==================================================
            # Phase 2: search for alternative routes
            # ==================================================

            # ==================================================

            # Phase 2: adaptive multi-route search

            # ==================================================

            else:

                # Number of extra search iterations

                extra_done = (

                        completed_iterations

                        - first_solution_iter

                )

                # ----------------------------------------------

                # 1. Maximum extra iteration limit

                # ----------------------------------------------

                if extra_done >= extra_iterations:
                    print(

                        f"[MCTS] Maximum extra iterations "

                        f"reached: {extra_done}"

                    )

                    break

                # ----------------------------------------------

                # 2. Periodically evaluate candidate routes

                # ----------------------------------------------

                if extra_done % check_interval == 0:

                    candidates = (

                        search_tree.get_solution_routes(

                            top_k=top_k_routes,

                            max_states=2000

                        )

                    )

                    if candidates:

                        # Preserve previously extracted routes
                        unique_routes = {
                            route.serialize(): route
                            for route in best_candidates
                        }

                        for route in candidates:
                            unique_routes[route.serialize()] = route

                        best_candidates = sorted(
                            unique_routes.values(),
                            key=lambda route: route.length
                        )[:top_k_routes]

                        candidates = best_candidates

                        current_best = candidates[0].length

                        # Number of unique routes

                        num_routes = len(candidates)

                        # --------------------------------------

                        # 3. Update the best route length

                        # --------------------------------------

                        if current_best < best_length:
                            best_length = current_best

                            last_improvement = extra_done

                            print(

                                f"[MCTS] Best route updated: "

                                f"{best_length} steps"

                            )

                        # Number of iterations without improvement

                        no_improvement = (

                                extra_done - last_improvement

                        )

                        print("=" * 60)

                        print(

                            f"[MCTS] Extra iterations: "

                            f"{extra_done}/{extra_iterations}"

                        )

                        print(

                            f"[MCTS] Candidate routes: "

                            f"{num_routes}/{top_k_routes}"

                        )

                        print(

                            f"[MCTS] Best route length: "

                            f"{best_length}"

                        )

                        print(

                            f"[MCTS] No improvement: "

                            f"{no_improvement}/{patience}"

                        )

                        print("=" * 60)

                        # --------------------------------------

                        # 4. Adaptive early stopping

                        # --------------------------------------

                        if (

                                num_routes >= top_k_routes

                                and no_improvement >= patience

                        ):
                            early_routes = candidates

                            print(

                                "[MCTS] Adaptive early "

                                "stopping triggered."

                            )

                            print(

                                f"[MCTS] Final best route: "

                                f"{best_length} steps"

                            )

                            print(

                                f"[MCTS] Total extra "

                                f"iterations: {extra_done}"

                            )

                            break

                # ----------------------------------------------

                # 5. Select the next expandable molecule

                # ----------------------------------------------

                m_next = search_tree.select_unexpanded_node()

                if m_next is None:
                    logging.info(

                        "No expandable molecules remaining."

                    )

                    break

            completed_iterations += 1
            

            
            # one step model
            # logging.info("expand %s" % m_next.mol)
            # result = expand_fn(m_next.mol)
            #
            # search_tree.expand_model_call += 1
            atoms = set(get_atoms(m_next.mol))
            unsupported_atoms = atoms - supported_atoms

            if unsupported_atoms:
                logging.warning(
                    "Skip molecule: %s, unsupported atoms: %s",
                    m_next.mol, unsupported_atoms
                )
                result = None
            else:
                result = expand_fn(m_next.mol)
                search_tree.expand_model_call += 1

            if result is not None and (len(result['scores']) > 0):
                reactants = result['reactants']
                pros = result['scores']
                if 'templates' in result.keys():
                    templates = result['templates']
                else:
                    templates = result['template']
                reactant_lists = []

                for j in range(len(pros)):
                    reactant_list = list(set(reactants[j].split('.')))
                    reactant_lists.append(reactant_list)

                # assert m_next.open
                # expansion phase
                print('****************** iter ', i)
                search_tree.expand(m_next, reactant_lists, pros, templates)
            else:
                search_tree.expand(m_next, None, None, None)
            
            # update phase
            # succ = search_tree.update(m_next)
            # if succ:
            #     break
            succ = search_tree.update(m_next)

            if succ and first_solution_iter is None:

                first_solution_iter = completed_iterations
                # Save the first successful synthesis route
                first_solution_route = (
                    search_tree.get_solution_route(
                        completed_iterations
                    )
                )

                if first_solution_route is not None:

                    print(
                        "[MCTS] First successful route saved."
                    )

                    print(
                        f"[MCTS] First route length: "
                        f"{first_solution_route.length}"
                    )

                    best_length = first_solution_route.length

                logging.info(
                    "First solution found at iteration %d",
                    first_solution_iter
                )

                print(
                    f"[MCTS] First solution found at "
                    f"iteration {first_solution_iter}"
                )

                print(
                    "[MCTS] Searching alternative routes..."
                )


        logging.info('information: reation_node number:  %d  |  mol_node number:  %d  | iter:  %d' % (
        len(search_tree.reaction_nodes), len(search_tree.mol_nodes), i+1))
        logging.info('Final search status | expand model call | value model call | iter: %s | %d | %d | %d'
                     % (search_tree.succ, search_tree.expand_model_call, search_tree.value_model_call, i+1))

    # solution_route = None
    # if search_tree.succ:
    #     solution_route = search_tree.get_solution_route(iterations+1)
    #     assert solution_route is not None
    #     logging.info('product_id:%d,length:%d' % (target_mol_id, solution_route.length))
    solution_routes = []

    solution_route = None

    if search_tree.succ:

        # ==============================================
        # 1. Extract candidate routes
        # ==============================================

        if early_routes is not None:

            solution_routes = early_routes

        else:

            solution_routes = search_tree.get_solution_routes(
                top_k=top_k_routes,
                max_states=50000
            )

        # ==============================================
        # 2. Merge saved candidate routes
        # ==============================================

        unique_routes = {}

        for route in solution_routes + best_candidates:
            unique_routes[route.serialize()] = route

        # ==============================================
        # 3. Preserve the first successful route
        # ==============================================

        if first_solution_route is not None:

            if not unique_routes:
                logging.warning(
                    "Multi-route extraction failed. "
                    "Using the first successful route."
                )

            unique_routes[
                first_solution_route.serialize()
            ] = first_solution_route

        # ==============================================
        # 4. Rank candidate routes
        # ==============================================

        solution_routes = sorted(
            unique_routes.values(),
            key=lambda route: route.length
        )[:top_k_routes]

        if solution_routes:

            solution_route = solution_routes[0]

            print("=" * 60)

            print(
                f"Found {len(solution_routes)} "
                f"unique synthesis routes"
            )

            for rank, route in enumerate(
                solution_routes,
                start=1
            ):

                print(
                    f"Route {rank}: "
                    f"{route.length} reaction steps"
                )

            print(
                f"Best route length: "
                f"{solution_route.length}"
            )

            print("=" * 60)

        else:

            logging.warning(
                "No complete route extracted from search graph."
            )
    # save_file_name = 'results/syn_tree_%d.txt' % (target_mol_id)
    # search_tree.save_to_file(save_file_name)

    if viz:
        if not os.path.exists(viz_dir):
            os.makedirs(viz_dir)

        if solution_route is not None:

            f = '%s/mol_%d_route' % (viz_dir, target_mol_id)
            solution_route.viz_route(f)

        f = '%s/mol_%d_search_tree' % (viz_dir, target_mol_id)
        search_tree.viz_search_tree(f)
    expressions = search_tree.get_tree_Qvalue()

    #return search_tree.succ, solution_route, (i+1, search_tree.expand_model_call, search_tree.value_model_call, len(search_tree.reaction_nodes), len(search_tree.mol_nodes)), expressions
    return bool(solution_routes), solution_routes, (
        completed_iterations,
        search_tree.expand_model_call,
        search_tree.value_model_call,
        len(search_tree.reaction_nodes),
        len(search_tree.mol_nodes),
        first_solution_iter
    ), expressions