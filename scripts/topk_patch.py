def top_k_accuracy(
    grouped_samples,
    ground_truth,
    ddp: bool = False,
    atom_decoder=None,
    grouped_scores=None,
    is_mol_list=True,
    val_columns=None,
):
    """Compute top-N accuracy on sampled reactant molecule lists.

    Accepts either RDKit Mol objects or (X, E, node_mask) graph tuples in
    `sampled_reactants`; `atom_decoder` is used to decode graphs to molecules.
    `grouped_scores` (optional) is used to rank predictions before top-k eval.
    """
    from rdkit import Chem
    from torch_geometric.data import Batch

    top_k_success = {k: 0 for k in [1, 3, 5, 10, 50]}

    total = 0

    for i, sampled_reactants in enumerate(grouped_samples):
        true_reactants = ground_truth[i]
        if isinstance(true_reactants, (tuple, list)) and len(true_reactants) == 3 \
                and not isinstance(true_reactants[0], Chem.Mol):
            # graph tuple (X, E, node_mask)
            X, E, node_mask = true_reactants
            from brta_flow.utils.wrappers import GraphWrapper
            gw = GraphWrapper(X, E, None).mask(node_mask, collapse=True)
            batch = Batch.from_data_list([gw])
            true_reactants = batch
        true_smi = Chem.MolToSmiles(true_reactants, canonical=True)
        if true_smi is None:
            continue

        sampled_smis = []
        sample_entries = list(enumerate(sampled_reactants))
        if grouped_scores is not None and len(grouped_scores) > i:
            scores_i = grouped_scores[i]
            # rank by score descending (higher = better)
            try:
                sample_entries = sorted(
                    sample_entries, key=lambda se: -float(scores_i[se[0]])
                )
            except Exception:
                pass

        for _, sample in sample_entries:
            mol = sample
            if not isinstance(sample, Chem.Mol):
                # graph tuple -> molecule
                if isinstance(sample, (tuple, list)) and len(sample) == 3:
                    X, E, node_mask = sample
                    try:
                        from brta_flow.utils.data import build_molecule
                        n = int(node_mask.sum())
                        atom_types = X[:n].argmax(-1).cpu() if hasattr(X, "argmax") else None
                        edge_types = E[:n, :n].argmax(-1).cpu() if hasattr(E, "argmax") else None
                        if atom_types is None:
                            continue
                        mol = build_molecule(atom_types, edge_types, atom_decoder)
                    except Exception:
                        continue
                else:
                    continue
            sampled_smi = Chem.MolToSmiles(mol, canonical=True)
            if sampled_smi is None:
                continue
            sampled_smis.append(sampled_smi)

        total += 1
        for k in top_k_success.keys():
            top_k_success[k] += true_smi in set(sampled_smis[:k])

    if ddp:
        import torch
        from torch import distributed as dist
        dist.barrier()
        total = torch.tensor(total).cuda()
        dist.all_reduce(total)
        total = total.item()

        for k in top_k_success.keys():
            tk = torch.tensor(top_k_success[k]).cuda()
            dist.all_reduce(tk)
            top_k_success[k] = tk.item()

    metrics = {}
    for k in top_k_success.keys():
        metrics[f"top_{k}_accuracy"] = top_k_success[k] / max(total, 1)

    return metrics
