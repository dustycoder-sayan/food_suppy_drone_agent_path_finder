import math
import re
import sys
import time

DEFAULT_INPUT_FILE = "inputPS09.txt"
DEFAULT_OUTPUT_FILE = "outputPS09.txt"
MAX_PROMPT_ATTEMPTS = 3


class InputFileError(Exception):
    """Raised when the input file is missing or malformed."""

class Reporter:
    """Prints to the console and keeps a copy of every line for the output file."""

    def __init__(self):
        self.lines = []

    def log(self, text=""):
        print(text)
        self.lines.append(str(text))

    def save(self, file_path):
        try:
            with open(file_path, "w", encoding="utf-8") as handle:
                handle.write("\n".join(self.lines) + "\n")
        except OSError as err:
            print(f"Error: could not write output file '{file_path}': {err}")
            return False
        return True



def read_graph(file_path):
    try:
        with open(file_path, "r", encoding="utf-8") as handle:
            raw_lines = handle.readlines()
    except FileNotFoundError:
        raise InputFileError(f"Input file '{file_path}' was not found.")
    except OSError as err:
        raise InputFileError(f"Input file '{file_path}' could not be read: {err}")

    is_directed = False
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

    if errors:
        raise InputFileError("Malformed input file:\n  " + "\n  ".join(errors))
    if not graph:
        raise InputFileError(f"Input file '{file_path}' does not contain any edges.")
    return graph, is_directed


def connected_components(graph):
    """Return the weakly connected components of the graph (list of sorted lists)."""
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


class SearchNode:

    __slots__ = ("path", "g", "f")

    def __init__(self, path, g, f):
        self.path = path
        self.g = g
        self.f = f

    @property
    def state(self):
        return self.path[-1]


class RBFS:

    def __init__(self, graph, heuristics, start, goal, reporter=None):
        self.graph = graph
        self.h = heuristics
        self.start = start
        self.goal = goal
        self.reporter = reporter          # None -> silent run (used for timing)
        self.levels = []                  # stack of successor lists, one per recursion depth
        self.active = []                  # successor chosen at each depth (on current path)
        self.visited = []                 # closed list in order of expansion
        self.max_open = 0                 # largest open list seen (space measure)
        self.nodes_generated = 0
        self.max_depth = 0


    def search(self):
        root = SearchNode([self.start], 0, self.h[self.start])
        self.nodes_generated = 1
        self.levels = [[root]]
        self.active = [None]
        self.visited = [self.start]
        self._report()
        self.active = [root]
        result = self._rbfs(root, math.inf)
        return (result.path, result.g) if result else (None, math.inf)


    def _open_list(self):
        entries = []
        for depth, successors in enumerate(self.levels):
            for node in successors:
                if node is not self.active[depth]:
                    entries.append(node)
        entries.sort(key=lambda n: n.f)
        return entries

    def _report(self):
        open_list = self._open_list()
        self.max_open = max(self.max_open, len(open_list))
        if self.reporter is None:
            return
        self.reporter.log("Current Open List")
        self.reporter.log("[" + ", ".join(f"('{path_label(n.path)}', {fmt_num(n.f)})"
                                          for n in open_list) + "]")
        self.reporter.log("Visited Nodes until Now")
        self.reporter.log("[" + ", ".join(f"'{s}'" for s in self.visited) + "]")

    def _rbfs(self, node, f_limit):
        """Returns the goal SearchNode, or None after backing up the best f into node.f."""
        if node.state not in self.visited:
            self.visited.append(node.state)
        self.max_depth = max(self.max_depth, len(node.path) - 1)

        if node.state == self.goal:
            return node

        successors = []
        for nbr, cost in self.graph[node.state].items():
            if nbr in node.path or self.h[nbr] == math.inf:
                continue                  # avoid cycles / dead ends that never reach the goal
            g = node.g + cost
            successors.append(SearchNode(node.path + [nbr], g, max(g + self.h[nbr], node.f)))
        self.nodes_generated += len(successors)

        if not successors:
            node.f = math.inf
            return None

        self.levels.append(successors)
        self.active.append(None)
        try:
            while True:
                successors.sort(key=lambda n: n.f)
                self.active[-1] = None
                self._report()

                best = successors[0]
                if best.f > f_limit or best.f == math.inf:
                    node.f = best.f       # back up the best alternative f-value
                    return None

                alternative = successors[1].f if len(successors) > 1 else math.inf
                self.active[-1] = best
                result = self._rbfs(best, min(f_limit, alternative))
                if result is not None:
                    return result
        finally:
            self.levels.pop()
            self.active.pop()


def hill_climbing(graph, heuristics, start, goal):
    """
    Steepest-descent hill climbing on h(n): always move to the neighbour with
    the lowest h, stop when no neighbour improves on the current node.
    Returns ``(path, cost, reached_goal, max_neighbours_held)``.
    """
    path, cost = [start], 0
    current = start
    max_held = 0
    while current != goal:
        candidates = [(heuristics[n], c, n) for n, c in graph[current].items()
                      if n not in path and heuristics[n] != math.inf]
        max_held = max(max_held, len(candidates))
        if not candidates:
            return path, cost, False, max_held
        best_h, edge_cost, best = min(candidates)
        if best_h >= heuristics[current]:
            return path, cost, False, max_held   # stuck in a local minimum / plateau
        path.append(best)
        cost += edge_cost
        current = best
    return path, cost, True, max_held


def resolve_node(graph, text):
    """Match user text to a node name (exact first, then case-insensitive)."""
    if text in graph:
        return text
    matches = [n for n in graph if n.lower() == text.lower()]
    return matches[0] if len(matches) == 1 else None


def prompt_node(graph, label):
    for _ in range(MAX_PROMPT_ATTEMPTS):
        try:
            text = input(f"Input {label} Node : ").strip()
        except EOFError:
            raise SystemExit(f"\nError: no {label.lower()} node was provided.")
        node = resolve_node(graph, text)
        if node is not None:
            return node
        print(f"  '{text}' is not a node of the graph. Valid nodes: {', '.join(sorted(graph))}")
    raise SystemExit(f"Error: too many invalid attempts for the {label.lower()} node.")


def timed(func, *args):
    begin = time.perf_counter()
    result = func(*args)
    return result, (time.perf_counter() - begin) * 1000


def main():
    input_file = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_INPUT_FILE
    output_file = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_OUTPUT_FILE

    try:
        graph, is_directed = read_graph(input_file)
    except InputFileError as err:
        print(f"Error: {err}")
        sys.exit(1)

    out = Reporter()
    out.log("The graph")
    out.log(f"({'directed' if is_directed else 'undirected'}, "
            f"{len(graph)} nodes, read from '{input_file}')")
    for node, nbrs in graph.items():
        out.log(f"  {node} -> " + ", ".join(f"{n}({fmt_num(c)})" for n, c in nbrs.items()))

    components = connected_components(graph)
    if len(components) > 1:
        out.log("Warning: the graph is disconnected. Components: "
                + " | ".join(", ".join(c) for c in components))

    start = prompt_node(graph, "Start")
    goal = prompt_node(graph, "Goal")
    out.lines.append(f"Input Start Node : {start}")
    out.lines.append(f"Input Goal Node : {goal}")
    out.log()

    heuristics, heuristic_ms = timed(compute_heuristics, graph, goal)

    out.log("RBFS Algorithm")
    out.log(heuristic_table(heuristics))

    if heuristics[start] == math.inf:
        out.log(f"No path exists: '{goal}' cannot be reached from '{start}' "
                f"(the nodes are disconnected).")
        out.save(output_file)
        return

    traced = RBFS(graph, heuristics, start, goal, out)
    path, cost = traced.search()
    if path is None:
        out.log(f"Final Path : no route found from '{start}' to '{goal}'")
        out.save(output_file)
        return
    out.log(f"Final Path : ('{path_label(path)}', {fmt_num(cost)})")

    # Fair timing: run both searches silently (no printing) on the same heuristics.
    silent = RBFS(graph, heuristics, start, goal)
    _, rbfs_ms = timed(silent.search)
    (hc_path, hc_cost, hc_ok, hc_space), hc_ms = timed(hill_climbing, graph, heuristics, start, goal)

    out.log()
    out.log("Hill Climbing Result")
    if hc_ok:
        out.log(f"Path : ('{path_label(hc_path)}', {fmt_num(hc_cost)})")
    else:
        out.log(f"Hill Climbing got stuck at '{hc_path[-1]}' (local minimum) "
                f"after partial path '{path_label(hc_path)}' - goal not reached")

    out.log()
    out.log("Comparative Analysis:")
    out.log(f"Time Complexity : Hill Climbing {hc_ms}ms as compared to RBFS {rbfs_ms}ms")
    out.log(f"Space Complexity : Hill Climbing {hc_space} branching factor as compared to "
            f"RBFS {silent.max_open} max queue length")
    out.log()
    out.log("Complexity Analysis (b = branching factor, d = depth of solution):")
    b = max(len(n) for n in graph.values())
    out.log(f"  b = {b}, d = {len(path) - 1}, nodes generated by RBFS = {silent.nodes_generated}, "
            f"max recursion depth = {silent.max_depth}")
    out.log("  RBFS          : time O(b^d) in the worst case (nodes may be re-expanded when "
            "the search unwinds), space O(b*d) - only the current path and its siblings are kept.")
    out.log("  Hill Climbing : time O(b*d), space O(b) - keeps only the current node's "
            "neighbours, but is incomplete (can stop at a local minimum).")
    out.log(f"  Heuristic pre-computation (all simple paths, DFS) : O(V * V!) worst case, "
            f"took {heuristic_ms}ms here.")

    if out.save(output_file):
        print(f"\nOutput written to '{output_file}'")


if __name__ == "__main__":
    main()
