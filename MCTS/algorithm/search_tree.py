import numpy as np
from queue import Queue
import logging
import networkx as nx
from graphviz import Digraph
from MCTS.algorithm.mol_node import MolNode
from MCTS.algorithm.reaction_node import ReactionNode
from MCTS.algorithm.syn_route import SynRoute
# from queue import Queue
from stock_standardization import canonicalize_smiles
from functools import lru_cache
from MCTS.algorithm.priority_queue import PriorityQueue
import heapq
from itertools import count
from collections import deque

@lru_cache(maxsize=100000)
def get_stock_key(smiles):
    return canonicalize_smiles(smiles)

class SearchTree:
    def __init__(self, target_mol, building_blocks, value_fn, zero_known_value=True):
        self.target_mol = target_mol
        # building_blocks
        self.building_blocks = building_blocks
        # Experience Guidance Network
        self.value_fn = value_fn
        self.zero_known_value = zero_known_value
        self.mol_nodes = []
        self.mol_smiles = {}
        self.overlap_count = 0
        self.reaction_nodes = []
        self.root = self._add_mol_node(target_mol, None)
        #self.succ = target_mol in building_blocks
        self.succ = self.root.is_known
        self.expand_model_call = 0
        self.value_model_call = 0
        if self.succ:
            logging.info('Synthesis route found: target in building blocks')
        

    def _add_mol_node(self, mol, parent):
        # already in building blocks
        #is_known = mol in self.building_blocks
        canonical_mol = get_stock_key(mol)

        is_known = (
            canonical_mol is not None
            and canonical_mol in self.building_blocks
        )

        mol_node = MolNode(
            mol=mol,
            parent=parent,
            is_known=is_known,
            zero_known_value=self.zero_known_value
        )
        self.mol_nodes.append(mol_node)
        mol_node.id = len(self.mol_nodes)
        self.mol_smiles[mol] = len(self.mol_nodes)-1

        return mol_node

    def _add_reaction_and_mol_nodes(self, pro, mols, parent, template, init_value, ancestors=[]):
        assert pro >= 0
        # repeat : ignored
        for mol in mols:
            if mol in ancestors:
                return None

        reaction_node = ReactionNode(parent, pro, template, init_value)
        succe = True
        for mol in mols:
            if self.mol_smiles.__contains__(mol):
                mol_id = self.mol_smiles[mol]
                reaction_node.add_mol_node(self.mol_nodes[mol_id])
                self.overlap_count+=1
                succe = succe & self.mol_nodes[mol_id].succ
            else:
                node = self._add_mol_node(mol, reaction_node)
                succe = succe & node.succ

            
        # all mol are successful
        if succe:
            reaction_node.set_success()
        self.reaction_nodes.append(reaction_node)
        reaction_node.id = len(self.reaction_nodes)

        return reaction_node

    # expand phase
    # def expand(self, mol_node, reactant_lists, pros, templates):
    #     assert not mol_node.is_known #and not mol_node.children
    #     if pros is None:
    #         # there is no decomposition action: mol node failed -> -inf
    #         mol_node.value = np.NINF
    #         # already expanded
    #         mol_node.open = False
    #         return
    #     else :
    #         #  mol node has some decomposition actions
    #         # assert mol_node.open
    #         ancestors = {mol_node.mol}
    #
    #         stack = [mol_node]
    #
    #         while stack:
    #
    #             current = stack.pop()
    #
    #             for reaction in current.parents:
    #
    #                 if reaction is None:
    #                     continue
    #
    #                 parent = reaction.parent
    #
    #                 if parent.mol not in ancestors:
    #                     ancestors.add(parent.mol)
    #
    #                     stack.append(parent)
    #
    #         # ==================================================
    #         # Expand valid reactions
    #         # ==================================================
    #
    #         succe = False
    #         for i in range(len(pros)):
    #             # experience guidance network
    #             init_value = self.value_fn(mol_node.mol, templates[i])
    #             self.value_model_call += 1
    #             node = self._add_reaction_and_mol_nodes(pros[i], reactant_lists[i], mol_node, templates[i], init_value, ancestors)
    #
    #             if node != None:
    #                 succe = succe|node.succ
    #
    #         # print('now total mol nodes: %d, overlap mol nodes: %d, ratio: %.2f' % (len(self.mol_nodes), self.overlap_count, (float(self.overlap_count)/(self.overlap_count+len(self.mol_nodes)))))
    #         max_depth = -1
    #         max_parent_num = -1
    #         for mol in self.mol_nodes:
    #             max_depth = max(max_depth, mol.depth)
    #             max_parent_num = max(max_parent_num, len(mol.parents))
    #         # print('max depth:', max_depth, ', max_parent_num:', max_parent_num)
    #         # all are invalid actions : mol node fails -> -inf and open = false: has been expanded
    #         if len(mol_node.children) == 0:
    #             mol_node.value = np.NINF
    #             mol_node.open = False
    #             return
    #         # there is a successful action
    #         if succe:
    #             # then  mol node is successful  (or node)
    #             mol_node.succ = True
    #             mol_node.value = 10.0
    #         else:
    #             # mol node value = max child.Q
    #             valid_children = mol_node.children_list()
    #             valid_children_Q = [valid_child.Q_value for valid_child in valid_children]
    #             max_child_Q = np.max(valid_children_Q)
    #
    #             mol_node.value = max_child_Q
    #         # has been expanded
    #         mol_node.open = False
    #         return
    def expand(self, mol_node, reactant_lists, pros, templates):

        assert not mol_node.is_known

        # No valid decomposition
        if pros is None:

            mol_node.value = np.NINF

            mol_node.open = False

            return

        # ==================================================
        # 1. Dynamically collect all ancestors
        # ==================================================

        ancestors = {mol_node.mol}

        stack = [mol_node]

        while stack:

            current = stack.pop()

            for reaction in current.parents:

                if reaction is None:
                    continue

                parent = reaction.parent

                if parent.mol not in ancestors:

                    ancestors.add(parent.mol)

                    stack.append(parent)

        # ==================================================
        # 2. Expand reactions
        # ==================================================

        succe = False

        for i in range(len(pros)):

            reactants = reactant_lists[i]

            # Skip circular reactions before value prediction
            if any(
                reactant in ancestors
                for reactant in reactants
            ):
                continue

            # Experience guidance network
            init_value = self.value_fn(
                mol_node.mol,
                templates[i]
            )

            self.value_model_call += 1

            node = self._add_reaction_and_mol_nodes(
                pros[i],
                reactants,
                mol_node,
                templates[i],
                init_value,
                ancestors
            )

            if node is not None:

                succe = succe or node.succ

        # ==================================================
        # 3. No valid reaction
        # ==================================================

        if len(mol_node.children) == 0:

            mol_node.value = np.NINF

            mol_node.open = False

            return

        # ==================================================
        # 4. Successful reaction
        # ==================================================

        if succe:

            mol_node.succ = True

            mol_node.value = 10.0

        else:

            valid_children = mol_node.children_list()

            if not valid_children:

                mol_node.value = np.NINF

                mol_node.open = False

                return

            valid_children_Q = [

                valid_child.Q_value

                for valid_child in valid_children
            ]

            mol_node.value = np.max(valid_children_Q)

        mol_node.open = False

        return

    # update phase
    def update(self, mol_node):
        mol_queue = PriorityQueue()
        mol_queue.push(mol_node.mol, 0)
        update_count = 0
        while not mol_queue.is_empty():
            node_depth, mol_node_smile = mol_queue.pop()

            # Detect abnormal cyclic propagation
            if node_depth >= len(self.mol_nodes):
                raise RuntimeError(
                    f"Circular dependency detected during "
                    f"MCTS backpropagation. "
                    f"Source molecule: {mol_node.mol}, "
                    f"Current molecule: {mol_node_smile}, "
                    f"Depth: {node_depth}, "
                    f"Total molecules: {len(self.mol_nodes)}"
                )

            mol_node_tmp = self.mol_nodes[
                self.mol_smiles[mol_node_smile]
            ]
            mol_node_tmp.backup()
            push_count = 0
            modify_count = 0
            grand_parents = []
            for parent in mol_node_tmp.parents:
                if parent is not None:
                    if not mol_queue.contains(parent.parent.mol):
                        mol_queue.push(parent.parent.mol, node_depth+1)
                        grand_parents.append(parent.parent.mol)
                        push_count+=1
                    else:
                        mol_queue.update_priority(parent.parent.mol, node_depth+1)
                        modify_count+=1
                        grand_parents.append(parent.parent.mol)
            update_count += 1
            debug_str = 'mol_smile:%s, depth:%d, update phase count:%d, push count:%d, modify count:%d, total:%d' % (mol_node_smile, node_depth, update_count, push_count, modify_count, mol_queue.size())
            # logging.info(debug_str)
            # logging.info(','.join(grand_parents))
        # print('*****update phase final count:%d' % update_count)
        if self.root.succ:
            self.succ = True
        return self.succ

    # get the synthetic experience
    def get_tree_Qvalue(self):
        experience = []
        for reaction_node in self.reaction_nodes:
            # valid but not succ and updata count<3 and Q>0  not collected
            if reaction_node.count < 3 and reaction_node.valid == True and reaction_node.succ == False and reaction_node.Q_value > 0.0:
                continue
            mol = reaction_node.parent.mol
            template = reaction_node.template
            Q_value = reaction_node.Q_value
            # succ = reaction_node.succ
            # childs = reaction_node.children
            # child_list = [(child.value, child.succ, child.open) for child in childs]
            # experience( (m,T),Q_value)
            experience.append((mol, template, Q_value))
        return experience

    def select_unexpanded_node(self):

        """
        Search for an expandable molecule after
        the first successful synthesis route.
        """

        queue = deque([self.root])

        visited = set()

        while queue:

            mol = queue.popleft()

            if mol.id in visited:
                continue

            visited.add(mol.id)

            # Skip purchasable molecules
            if mol.is_known:
                continue

            # Select an unexpanded molecule
            if mol.open:
                return mol

            # Traverse valid reactions
            reactions = mol.children_list()

            if not reactions:
                continue

            # Higher probability reactions first
            reactions = sorted(
                reactions,
                key=lambda reaction: reaction.pro,
                reverse=True
            )

            for reaction in reactions:

                for child in reaction.children:

                    if child.id not in visited:
                        queue.append(child)

        return None

    def get_solution_route(self,iterations):
        if not self.succ:
            return None

        syn_route = SynRoute(
            target_mol=self.root.mol,
        )

        mol_queue = Queue()
        mol_queue.put(self.root)
        while not mol_queue.empty():
            mol = mol_queue.get()
            if mol.is_known:
                syn_route.set_value(mol.mol, mol.value)
                continue

            reaction_nodes = mol.children_list()

            reaction_succ = [reaction_node.succ for reaction_node in reaction_nodes]
            best_reaction = reaction_nodes[np.argmax(reaction_succ)]

            assert best_reaction.succ == True

            reactants = []
            for reactant in best_reaction.children:
                mol_queue.put(reactant)
                reactants.append(reactant.mol)

            syn_route.add_reaction(
                mol=mol.mol,
                value=mol.value,
                template=best_reaction.template,
                prob = best_reaction.pro,
                Q0 = best_reaction.value,
                reactants=reactants,
            )

        return syn_route


    def get_solution_routes(
        self,
        top_k=5,
        max_states=50000
    ):

        if not self.succ:
            return []

        if top_k < 1:
            raise ValueError("top_k must be positive")

        solutions = []

        seen_routes = set()

        counter = count()

        heap = []

        # Initial search state
        initial_pending = (
            () if self.root.is_known
            else (self.root,)
        )

        heapq.heappush(
            heap,
            (
                len(initial_pending),
                next(counter),
                initial_pending,
                {}
            )
        )

        processed_states = 0

        while heap and len(solutions) < top_k:

            if processed_states >= max_states:

                logging.warning(
                    "Route extraction reached %d states",
                    max_states
                )

                break

            _, _, pending, selected = heapq.heappop(heap)

            processed_states += 1

            # A complete route has been found
            if not pending:

                route = self.build_solution_route(selected)

                if route is None:
                    continue

                # Canonical reaction signature
                signature = tuple(sorted(
                    (
                        get_stock_key(product) or product,
                        tuple(sorted(
                            get_stock_key(child.mol) or child.mol
                            for child in reaction.children
                        ))
                    )
                    for product, reaction in selected.items()
                ))

                if signature in seen_routes:
                    continue

                seen_routes.add(signature)

                solutions.append(route)

                continue

            # Select a molecule that still requires synthesis
            mol = pending[0]

            remaining = pending[1:]

            reactions = mol.children_list() or []

            successful_reactions = [

                reaction
                for reaction in reactions

                if reaction.valid
                and reaction.succ
                and reaction.children
                and all(
                    child.succ
                    for child in reaction.children
                )
            ]

            successful_reactions.sort(
                key=lambda reaction: reaction.pro,
                reverse=True
            )

            for reaction in successful_reactions:

                new_selected = selected.copy()

                new_selected[mol.mol] = reaction

                new_pending = list(remaining)

                pending_smiles = {
                    node.mol for node in new_pending
                }

                for child in reaction.children:

                    if child.is_known:
                        continue

                    if child.mol in new_selected:
                        continue

                    if child.mol in pending_smiles:
                        continue

                    new_pending.append(child)

                    pending_smiles.add(child.mol)

                # Lower bound of total reaction steps
                estimated_length = (
                    len(new_selected)
                    + len(new_pending)
                )

                heapq.heappush(
                    heap,
                    (
                        estimated_length,
                        next(counter),
                        tuple(new_pending),
                        new_selected
                    )
                )

        solutions.sort(
            key=lambda route: route.length
        )

        return solutions

    def build_solution_route(self, selected):

        """
        Convert a selected reaction combination
        into a SynRoute object.
        """

        # Check whether all required precursors
        # can be resolved without circular dependencies
        visiting = set()

        resolved = set()

        def is_resolved(mol):

            if mol.is_known:
                return True

            if mol.mol in resolved:
                return True

            if mol.mol in visiting:
                return False

            reaction = selected.get(mol.mol)

            if reaction is None:
                return False

            visiting.add(mol.mol)

            for child in reaction.children:

                if not is_resolved(child):
                    visiting.remove(mol.mol)
                    return False

            visiting.remove(mol.mol)

            resolved.add(mol.mol)

            return True

        if not is_resolved(self.root):
            return None

        # Construct synthesis route
        syn_route = SynRoute(
            target_mol=self.root.mol
        )

        queue = deque([self.root])

        visited = set()

        while queue:

            mol = queue.popleft()

            if mol.mol in visited:
                continue

            visited.add(mol.mol)

            if mol.is_known:

                syn_route.set_value(
                    mol.mol,
                    mol.value
                )

                continue

            reaction = selected[mol.mol]

            reactants = [
                child.mol
                for child in reaction.children
            ]

            syn_route.add_reaction(
                mol=mol.mol,
                value=mol.value,
                template=reaction.template,
                prob=reaction.pro,
                Q0=reaction.value,
                reactants=reactants
            )

            for child in reaction.children:
                queue.append(child)

        return syn_route

    # from <https://github.com/binghong-ml/retro_star/>
    def viz_search_tree(self, viz_file):
        G = Digraph('G', filename=viz_file)
        G.attr(rankdir='LR')
        G.attr('node', shape='box')
        G.format = 'pdf'

        node_queue = Queue()
        node_queue.put((self.root, None))
        while not node_queue.empty():
            node, parent = node_queue.get()

            color = 'lightgrey'
            if hasattr(node, 'mol'):
                shape = 'box'
            else:
                shape = 'rarrow'

            if node.succ:
                color = 'red'
                if hasattr(node, 'mol') and node.is_known:
                    color = 'lightyellow'
                print(color)
            G.node(node.serialize(), shape=shape, color=color, style='filled')

            label = ''
            if hasattr(parent, 'mol'):
                label = '%.3f' % node.Q_value
                # label = 'pro:%.3f  Q:%,3f'%(node.pro,node.Q_value)

            if parent is not None:
                G.edge(parent.serialize(), node.serialize(), label=label)

            if node.children is not None:
                for c in node.children:
                    node_queue.put((c, node))

        G.render()

    def save_to_file(self, file_name):
        with open(file_name, 'w') as f:
            for mol_nd in self.mol_nodes:
                f.write(mol_nd.mol)
                f.write('>>>')
                for reaction_nd in mol_nd.children:
                    f.write(str(reaction_nd.template))
                    f.write(',')
                f.write('\n')
            for reaction_nd in self.reaction_nodes:
                f.write(str(reaction_nd.template))
                f.write('>>>')
                for mol_nd in reaction_nd.children:
                    f.write(mol_nd.mol)
                    f.write('...')
                f.write('\n')

