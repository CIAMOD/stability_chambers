try:
    from src.tree import TreeNode, compute_tree
except ImportError:
    from tree import TreeNode, compute_tree


def get_chambers_nodes(root: TreeNode) -> list[TreeNode]:
    """
    Traverse the tree and get all chambers and its representative alpha.
    """
    # Traverse tree and count number of nodes and leaf nodes
    chamber_nodes = []
    queue = [root]
    while queue:
        node = queue.pop(0)
        if len(node.children) == 0:
            chamber_nodes.append(node)
        queue.extend(node.children)
    return chamber_nodes


if __name__ == "__main__":
    n, r = 3, 2
    root = compute_tree(n, r)
    chamber_nodes = get_chambers_nodes(root)
    for node in chamber_nodes:
        print(node)
        print(node.alpha_representative(n, r))
