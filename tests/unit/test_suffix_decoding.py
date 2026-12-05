"""Suffix-tree lookup semantics for training-free speculative drafting."""

from forge.decoding.suffix_decoding import SuffixTree


def test_suffix_lookup_falls_back_to_shorter_suffix_with_continuation():
    tree = SuffixTree(max_tokens=128, max_depth=8)
    tree.insert([1, 2, 3, 4, 1, 2, 4, 7, 2])
    # The exact tail (7, 2) is a leaf because it is the current corpus tail,
    # but the shorter suffix (2,) has historical continuations.
    assert tree.lookup([99, 7, 2], max_draft_len=4) == [4, 7, 2]


def test_suffix_lookup_uses_exact_frequency_vote():
    tree = SuffixTree(max_tokens=128, max_depth=8)
    tree.insert([1, 2, 3, 1, 2, 4, 1, 2, 3, 1, 2])
    draft = tree.lookup([1, 2], max_draft_len=4)
    # After (1, 2), token 3 occurred twice and token 4 once.
    assert draft[0] == 3
    assert tree.root.children[1].children[2].count == 4


def test_suffix_lookup_recency_breaks_frequency_ties():
    tree = SuffixTree(max_tokens=128, max_depth=8)
    tree.insert([1, 2, 3, 1, 2, 4, 1, 2])
    assert tree.lookup([1, 2], max_draft_len=2)[0] == 4


def test_suffix_tree_sliding_window_rebuilds_bounded_index():
    tree = SuffixTree(max_tokens=8, max_depth=4)
    tree.insert(list(range(12)))
    assert tree._tokens == [4, 5, 6, 7, 8, 9, 10, 11]
    assert len(tree._frontiers) == 4
    assert tree.lookup([8, 9, 10, 11], max_draft_len=2) is None

def test_ngram_strategy_composes_suffix_tree_when_enabled():
    import torch
    from forge.engine.decoding import NGramSpeculativeDecoding

    tree = SuffixTree(max_tokens=128, max_depth=8)
    tree.insert([1, 2, 3, 4, 1, 2, 4, 7])
    strategy = NGramSpeculativeDecoding(draft_length=4, use_suffix=True)
    assert strategy._ngram_lookup(torch.tensor([[1, 2, 3, 4, 1, 2]]), 4, tree) == [7]
