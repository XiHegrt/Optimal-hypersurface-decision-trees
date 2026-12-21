import torch


def pad_with_ones(stacks, vec):
    """Pad each packed row in vec to the length of the largest row."""
    width = stacks.max()
    if width * stacks.numel() == vec.numel():
        return vec
    columns = torch.arange(width, device=vec.device)
    packed = vec.new_ones((stacks.numel(), width))
    packed[columns < stacks[:, None]] = vec
    return packed.flatten()


def _insertion_slots(trees, candidates, counts, relations, num_rules, max_depth):
    """Route each remaining rule through its partial tree using ancestry relations."""
    batch_size, width, _ = candidates.shape
    device = trees.device
    batch_ids = torch.arange(batch_size, device=device)[:, None, None]
    slots = torch.zeros_like(candidates, dtype=torch.long)
    valid = (torch.arange(width, device=device)[None, :, None] < counts[:, None, None])
    valid = valid.expand_as(candidates).clone()

    for _ in range(num_rules):
        rules = trees.gather(2, slots)
        at_leaf = rules < 0
        sides = relations[batch_ids, rules.clamp_min(0), candidates]
        valid &= at_leaf | (sides != 0)
        move = valid & ~at_leaf
        slots = torch.where(move & (sides == 1), 2 * slots + 1, slots)
        slots = torch.where(move & (sides == -1), 2 * slots + 2, slots)

    if num_rules > max_depth:
        valid &= slots < 2 ** (max_depth + 1) - 1
    return slots, valid


def _remaining_rules(candidates, previous_rows, rows, chosen_columns, counts, width):
    batch_size, _, num_rules = candidates.shape
    remaining = candidates.new_zeros((batch_size, width, num_rules))
    remaining[rows] = candidates.flatten(0, 1)[previous_rows]
    used = pad_with_ones(counts, chosen_columns).reshape(batch_size, width, 1)
    columns = torch.arange(num_rules, device=candidates.device)
    return remaining[columns != used].reshape(batch_size, width, num_rules - 1)


def _extend_trees(trees, candidates, slots, valid, tree_size):
    """Copy the valid partial trees and insert one new split in each copy."""
    batch_size, old_width, _ = trees.shape
    counts = valid.sum(dim=(1, 2), dtype=torch.int32)
    width = counts.max().item()
    choices = valid.nonzero(as_tuple=True)
    batch_ids, old_rows, chosen_columns = choices
    rows = (batch_ids, torch.cat([torch.arange(count, device=trees.device) for count in counts]))
    previous_rows = batch_ids * old_width + old_rows
    new_trees = trees.new_full((batch_size, width, tree_size), -1)
    new_trees[rows[0], rows[1], :trees.shape[-1]] = trees.flatten(0, 1)[previous_rows]

    split_slots = slots[choices]
    new_trees[(*rows, split_slots)] = candidates[choices]
    new_trees[(*rows, 2 * split_slots + 1)] = -2
    new_trees[(*rows, 2 * split_slots + 2)] = -2

    if candidates.shape[-1] > 1:
        candidates = _remaining_rules(candidates, previous_rows, rows, chosen_columns, counts, width)
    return new_trees, candidates, counts


def _unique_trees(trees, combinations, counts):
    valid = torch.arange(trees.shape[1], device=trees.device) < counts[:, None]
    batch_ids = valid.nonzero(as_tuple=True)[0]
    trees = trees[valid]
    rows, slots = torch.where(trees >= 0)
    trees[rows, slots] = combinations[batch_ids[rows], trees[rows, slots]]
    return torch.unique(trees, dim=0)
