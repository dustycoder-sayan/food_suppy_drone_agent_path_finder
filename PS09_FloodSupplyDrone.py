import math
import re
import sys
import time

DEFAULT_INPUT_FILE = "inputPS09.txt"
DEFAULT_OUTPUT_FILE = "outputPS09.txt"

class InputFileError(Exception):
    """Raised when the input file is missing or malformed."""

class OutputFileLogger:
    """Adds every line to the output file."""
    def __init__(self):
        self.lines = []

    def log(self, text=""):
        self.lines.append(str(text))

    def save(self, file_path):
        try:
            with open(file_path, "w", encoding="utf-8") as handle:
                handle.write("\n".join(self.lines) + "\n")
        except OSError as err:
            print(f"Error: could not write output file '{file_path}': {err}")
            return False
        return True

def resolve_node(graph, text):
    """Match user text to a node name (exact first, then case-insensitive)."""
    if text in graph:
        return text
    matches = [n for n in graph if n.lower() == text.lower()]
    return matches[0] if len(matches) == 1 else None

def read_graph_and_inputs(file_path):
    """Reads the graph, the start node and the goal node from the input file.
    Returns (graph, is_directed, start, goal)."""
    try:
        with open(file_path, "r", encoding="utf-8") as handle:
            raw_lines = handle.readlines()
    except FileNotFoundError:
        raise InputFileError(f"Input file '{file_path}' was not found.")
    except OSError as err:
        raise InputFileError(f"Input file '{file_path}' could not be read: {err}")

    is_directed = False
    start_text = goal_text = None
    edges = []
    errors = []

    for line_no, raw in enumerate(raw_lines, start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue

        type_match = re.match(r"^GRAPH_TYPE\s*[:=]?\s*(\w+)$", line, re.IGNORECASE)
        if type_match:
            kind = type_match.group(1).lower()
            if kind not in ("directed", "undirected"):
                errors.append(f"line {line_no}: unknown GRAPH_TYPE '{kind}' "
                              f"(use 'directed' or 'undirected')")
            is_directed = kind == "directed"
            continue

        input_match = re.match(r"^Input\s+(Start|Goal)\s+Node\s*[:=]?\s*(\S+)$", line, re.IGNORECASE)
        if input_match:
            which, value = input_match.group(1).lower(), input_match.group(2)
            if which == "start":
                if start_text is not None:
                    errors.append(f"line {line_no}: start node defined more than once")
                start_text = value
            else:
                if goal_text is not None:
                    errors.append(f"line {line_no}: goal node defined more than once")
                goal_text = value
            continue

        parts = [p for p in re.split(r"[\s,]+", line) if p]
        if len(parts) != 3:
            errors.append(f"line {line_no}: expected '<node1> <node2> <cost>', got '{line}'")
            continue

        node_a, node_b, cost_text = parts
        try:
            cost = float(cost_text)
        except ValueError:
            errors.append(f"line {line_no}: cost '{cost_text}' is not a number")
            continue
        if math.isnan(cost) or math.isinf(cost) or cost <= 0:
            errors.append(f"line {line_no}: cost must be a positive finite number, got {cost_text}")
            continue
        if node_a == node_b:
            errors.append(f"line {line_no}: self-loop on node '{node_a}' is not allowed")
            continue

        edges.append((line_no, node_a, node_b, int(cost) if cost.is_integer() else cost))

    graph = {}
    for line_no, node_a, node_b, cost in edges:
        directions = [(node_a, node_b)] if is_directed else [(node_a, node_b), (node_b, node_a)]
        for src, dst in directions:
            graph.setdefault(src, {})
            graph.setdefault(dst, {})
            existing = graph[src].get(dst)
            if existing is not None and existing != cost:
                errors.append(f"line {line_no}: edge {src}-{dst} redefined with cost {cost} "
                              f"(earlier cost {existing})")
                break
            graph[src][dst] = cost

    if not graph and not errors:
        raise InputFileError(f"Input file '{file_path}' does not contain any edges.")

    start = goal = None
    if start_text is None:
        errors.append("missing line 'Input Start Node : <node>'")
    elif graph:
        start = resolve_node(graph, start_text)
        if start is None:
            errors.append(f"start node '{start_text}' is not a node of the graph "
                          f"(valid nodes: {', '.join(sorted(graph))})")
    if goal_text is None:
        errors.append("missing line 'Input Goal Node : <node>'")
    elif graph:
        goal = resolve_node(graph, goal_text)
        if goal is None:
            errors.append(f"goal node '{goal_text}' is not a node of the graph "
                          f"(valid nodes: {', '.join(sorted(graph))})")

    if errors:
        raise InputFileError("Malformed input file:\n  " + "\n  ".join(errors))
    return graph, is_directed, start, goal

def connected_components(graph):
    """Return the connected components of the graph (list of sorted lists)."""
    undirected = {node: set(nbrs) for node, nbrs in graph.items()}
    for node, nbrs in graph.items():
        for nbr in nbrs:
            undirected[nbr].add(node)

    seen, components = set(), []
    for node in graph:
        if node in seen:
            continue
        stack, component = [node], []
        seen.add(node)
        while stack:
            current = stack.pop()
            component.append(current)
            for nbr in undirected[current]:
                if nbr not in seen:
                    seen.add(nbr)
                    stack.append(nbr)
        components.append(sorted(component))
    return components

def node_heuristic(graph, node, goal):
    if node == goal:
        return 0
    total_cost = 0
    path_count = 0
    visited = {node}

    def dfs(current, cost_so_far):
        nonlocal total_cost, path_count
        if current == goal:
            total_cost += cost_so_far
            path_count += 1
            return
        for nbr, edge_cost in graph[current].items():
            if nbr not in visited:
                visited.add(nbr)
                dfs(nbr, cost_so_far + edge_cost)
                visited.remove(nbr)

    dfs(node, 0)
    return total_cost / path_count if path_count else math.inf

def compute_heuristics(graph, goal):
    return {node: round(node_heuristic(graph, node, goal), 2) for node in graph}

def fmt_num(value):
    if value == math.inf:
        return "inf"
    value = round(value, 2)
    return int(value) if float(value).is_integer() else value

def path_label(path):
    if all(len(node) == 1 for node in path):
        return "".join(path)
    return "->".join(path)

def heuristic_table(heuristics):
    return "{" + ", ".join(f"'{n}': {fmt_num(h)}" for n, h in heuristics.items()) + "}"

class RBFS:
    def __init__(self, graph, heuristics, start, goal, output_file_logger=None):
        self.graph = graph
        self.h = heuristics
        self.start = start
        self.goal = goal
        self.visited = []                 # nodes in order of first expansion
        self.max_open = 0                 # largest open list seen (space measure)
        self.nodes_generated = 0
        self.max_depth = 0
        self.output_file_logger = output_file_logger

    def _report(self, open_list):
        """Record the open list as [(f, path), ...] and print the trace if a reporter is attached."""
        open_list = sorted(open_list, key=lambda item: item[0])
        self.max_open = max(self.max_open, len(open_list))
        if self.output_file_logger is None:
            return
        self.output_file_logger.log("Current Open List")
        self.output_file_logger.log("[" + ", ".join(f"('{path_label(p)}', {fmt_num(f)})"
                                          for f, p in open_list) + "]")
        self.output_file_logger.log("Visited Nodes until Now")
        self.output_file_logger.log("[" + ", ".join(f"'{s}'" for s in self.visited) + "]")

    def search(self):
        graph, h, goal = self.graph, self.h, self.goal

        def _rbfs(current_node, g_cost, f_value, f_limit, path, open_list):
            # In RBFS the current path acts as the closed list
            if current_node not in self.visited:
                self.visited.append(current_node)
            self.max_depth = max(self.max_depth, len(path) - 1)

            # Return if the current (best) node found is the goal node
            if current_node == goal:
                return path, g_cost

            # Generate all successors of the current node as (f, g, node)
            successors = []
            for neighbour, edge_cost in graph[current_node].items():
                if neighbour in path or h[neighbour] == math.inf:
                    continue              # prevent cycles / skip dead ends that never reach the goal
                g = g_cost + edge_cost
                f = max(g + h[neighbour], f_value)
                successors.append((f, g, neighbour))
            self.nodes_generated += len(successors)

            if not successors:
                return None, math.inf

            while True:
                successors.sort(key=lambda x: x[0])
                best_f, best_g, best_node = successors[0]   # best successor = least f(n)

                # Open list: ancestors' alternatives + all of this node's children
                self._report(open_list + [(f, path + [n]) for f, _, n in successors])

                # Unwind if the best successor exceeds the limit set by the best alternative
                if best_f > f_limit or best_f == math.inf:
                    return None, best_f

                # Second-best f among the siblings becomes the alternative
                alternative_f = successors[1][0] if len(successors) > 1 else math.inf

                # Open list for the recursive call: everything except the node we descend into
                other_siblings = [(f, path + [n]) for f, _, n in successors[1:]]
                next_open = open_list + other_siblings

                result, new_f = _rbfs(
                    best_node,
                    best_g,
                    best_f,
                    min(f_limit, alternative_f),
                    path + [best_node],
                    next_open,
                )

                if result is not None:
                    return result, new_f

                # Back up the f-value returned from the failed subtree
                successors[0] = (new_f, best_g, best_node)

        self.visited = []
        self._report([(self.h[self.start], [self.start])])
        path, cost = _rbfs(self.start, 0, self.h[self.start], math.inf, [self.start], [])
        return (path, cost) if path is not None else (None, math.inf)

def log_rbfs_complexity(graph, heuristics, start_node, goal_node, rbfs_path, rbfs_probe, out, runs=1000):
    """Measure and print the time and space complexity of RBFS, including heuristic computation."""
    # Time the heuristic computation alone
    begin = time.perf_counter()
    for _ in range(runs):
        compute_heuristics(graph, goal_node)
    heuristic_ms = (time.perf_counter() - begin) * 1000 / runs

    # Time the search alone
    begin = time.perf_counter()
    for _ in range(runs):
        RBFS(graph, heuristics, start_node, goal_node).search()
    search_ms = (time.perf_counter() - begin) * 1000 / runs

    total_ms = heuristic_ms + search_ms

    b = max(len(nbrs) for nbrs in graph.values())   # branching factor
    d = len(rbfs_path) - 1                               # depth of the solution found
    v = len(graph)                                  # number of nodes

    out.log()
    out.log("Complexity Analysis of RBFS:")
    out.log(f"  b (max branching factor) = {b}, d (solution depth) = {d}, V (nodes) = {v}")
    out.log()
    out.log("  Time Complexity")
    out.log("    Heuristic computation : O(V * V!) in the worst case, because h(n) is the")
    out.log("                            average over all simple paths from n to the goal,")
    out.log("                            found by exhaustive DFS from every node.")
    out.log("    RBFS search           : O(b^d) in the worst case, because RBFS can re-expand")
    out.log("                            nodes each time it unwinds and re-descends a subtree.")
    out.log("    Overall               : dominated by the heuristic computation, since")
    out.log("                            V! grows much faster than b^d.")
    out.log(f"    Measured              : {rbfs_probe.nodes_generated} nodes generated, "
            f"{len(rbfs_probe.visited)} distinct nodes visited")
    out.log(f"    Heuristic time        : {heuristic_ms:.4f} ms (average of {runs} runs)")
    out.log(f"    Search time           : {search_ms:.4f} ms (average of {runs} runs)")
    out.log(f"    Total time            : {total_ms:.4f} ms")
    out.log()
    out.log("  Space Complexity")
    out.log("    Theoretical : O(b*d) for the search, since only the current path and the")
    out.log("                  siblings along it are kept in memory. The heuristic table adds")
    out.log("                  O(V), and the DFS used to build it needs O(V) stack depth.")
    out.log(f"    Measured    : max recursion depth = {rbfs_probe.max_depth}, "
            f"max open list length = {rbfs_probe.max_open}")
    out.log(f"    Bound check : b*d = {b * d}, heuristic table size = {v}")

def main():
    input_file = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_INPUT_FILE
    output_file = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_OUTPUT_FILE

    try:
        graph, is_directed, start_node, goal_node = read_graph_and_inputs(input_file)
    except InputFileError as err:
        print(f"Error: {err}")
        sys.exit(1)

    out = OutputFileLogger()
    out.log("The graph")
    out.log(f"({'directed' if is_directed else 'undirected'}, "
            f"{len(graph)} nodes, read from '{input_file}')")
    for node, nbrs in graph.items():
        out.log(f"{node} -> " + ", ".join(f"{n}({fmt_num(c)})" for n, c in nbrs.items()))
    out.log(f"Input Start Node : {start_node}")
    out.log(f"Input Goal Node  : {goal_node}")

    components = connected_components(graph)
    if len(components) > 1:
        out.log("Warning: the graph is disconnected")
    
    heuristics = compute_heuristics(graph, goal_node)
    out.log(f"\nRBFS Algorithm\n{heuristic_table(heuristics)}")

    if heuristics[start_node] == math.inf:
        out.log(f"No path exists: '{goal_node}' cannot be reached from '{start_node}' "
                f"(the nodes are disconnected).")
        out.save(output_file)
        return

    rbfs_trace = RBFS(graph, heuristics, start_node, goal_node, out)
    rbfs_path, rbfs_cost = rbfs_trace.search()

    if rbfs_path is None:
        out.log(f"No path found from {start_node} to {goal_node}")
        out.save(output_file)
        return

    out.log(f"Final Path : ('{path_label(rbfs_path)}', {fmt_num(rbfs_cost)})\n")
    log_rbfs_complexity(graph, heuristics, start_node, goal_node, rbfs_path, rbfs_trace, out)
    out.save(output_file)

if __name__ == "__main__":
    main()