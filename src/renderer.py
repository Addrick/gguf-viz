import os
from collections import Counter
from typing import Any, Dict, List, Optional

import graphviz

# Tensors outside every known group are drawn one by one up to this many, then counted.
MAX_OTHER_TENSORS = 12

def format_size(size_bytes: int) -> str:
    """Formats size in bytes to KB, MB, or GB with increased precision."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024**2:
        return f"{size_bytes/1024:.2f} KB"
    elif size_bytes < 1024**3:
        return f"{size_bytes/1024**2:.2f} MB"
    else:
        return f"{size_bytes/1024**3:.2f} GB"

def format_layer_ranges(indices: List[int]) -> str:
    """Formats sorted layer indices compactly, e.g. [1, 2, 3, 7] as 'Layers 1-3, 7'."""
    ranges: List[List[int]] = []
    for index in indices:
        if ranges and index == ranges[-1][1] + 1:
            ranges[-1][1] = index
        else:
            ranges.append([index, index])
    text = ', '.join(str(a) if a == b else f"{a}-{b}" for a, b in ranges)
    return f"{'Layer' if len(indices) == 1 else 'Layers'} {text}"

class GraphRenderer:
    """Renders the GGUF analysis data into a visual graph."""

    def __init__(self, analysis_data: Dict[str, Any]):
        self.data = analysis_data
        self._built = False
        self.dot = graphviz.Digraph(comment='GGUF Model Architecture')
        self.dot.attr(rankdir='TB', splines='ortho', nodesep='0.8', ranksep='1.2')
        self.dot.attr('node', shape='box', style='rounded,filled', fillcolor='lightblue')
        self.dot.attr('edge', color='gray40')

    def _add_tensor_node(self, tensor: Dict[str, Any], parent_graph):
        """Adds a single tensor node to the specified graph."""
        name = tensor['name']
        shape = 'x'.join(map(str, tensor['shape']))
        size = format_size(tensor['size_bytes'])
        label = f"{{ {name} | {{Shape: {shape} | Size: {size}}} }}"
        parent_graph.node(name, label=label, shape='record')

    def _render_layer_0_detail(self):
        """Renders the first layer in detail as a single vertical column."""
        if not self.data['layers']:
            return

        layer_0 = self.data['layers'][0]
        layer_id = f"layer_{layer_0['index']}"

        with self.dot.subgraph(name=f"cluster_{layer_id}") as c:
            c.attr(label=f"Layer {layer_0['index']} (Detailed View)\\nSize: {format_size(layer_0['size'])}", style='filled', fillcolor='lightgrey')

            all_layer_tensors = layer_0['tensors']

            # Add all tensor nodes to the subgraph
            for tensor in all_layer_tensors:
                self._add_tensor_node(tensor, c)

            # Create invisible edges between consecutive tensors to enforce a strict vertical order
            if len(all_layer_tensors) > 1:
                for i in range(len(all_layer_tensors) - 1):
                    # Connect the current tensor to the next one
                    c.edge(all_layer_tensors[i]['name'], all_layer_tensors[i+1]['name'], style='invis')

    def _render_layer_stack_summary(self):
        """Renders a summary node for the stack of remaining layers with detailed sizes and shapes."""
        if len(self.data['layers']) <= 1:
            return

        remaining_layers = self.data['layers'][1:]
        num_layers = len(remaining_layers)
        total_size = sum(layer['size'] for layer in remaining_layers)

        groups = self._group_by_structure(remaining_layers)

        if len(groups) == 1:
            # All layers share one structure: list the shapes once, then each layer's size.
            shape_counts = Counter(tuple(t['shape']) for t in remaining_layers[0]['tensors'])
            shapes = [f"{count}x {' x '.join(map(str, shape))}" for shape, count in sorted(shape_counts.items())]
            sizes = [f"Layer {layer['index']}: {format_size(layer['size'])}" for layer in remaining_layers]
            lines = ['--- Common Tensor Shapes ---', *shapes, '--- Individual Layer Sizes ---', *sizes]
            details = ''.join(line + '\\n' for line in lines)
        else:
            details = self._describe_groups(groups)

        label = (
            f"Stack of {num_layers} Layers\\n"
            f"{details}"
            f"------------------------------\\n"
            f"Total Stack Size: {format_size(total_size)}"
        )
        self.dot.node('layer_stack_summary', label=label, shape='box3d', fillcolor='moccasin', fontsize='10')

    @staticmethod
    def _group_by_structure(layers: List[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
        """Groups layers with the same tensor names, shapes and types, in order of first appearance."""
        groups: Dict[Any, List[Dict[str, Any]]] = {}
        for layer in layers:
            groups.setdefault(layer.get('structure_signature'), []).append(layer)
        return list(groups.values())

    @staticmethod
    def _describe_tensors(layer: Dict[str, Any]) -> Dict[str, str]:
        """Maps each tensor's name inside the layer to its shape, type and size."""
        described = {}
        for tensor in sorted(layer['tensors'], key=lambda t: t['name']):
            shape = 'x'.join(map(str, tensor['shape']))
            type_name = getattr(tensor.get('tensor_type'), 'name', None)
            type_text = f" {type_name}" if type_name else ""
            internal_name = tensor['name'].split('.', 2)[-1]
            described[internal_name] = f"[{shape}]{type_text} ({format_size(tensor['size_bytes'])})"
        return described

    def _describe_groups(self, groups: List[List[Dict[str, Any]]]) -> str:
        """
        Describes layers whose structures vary, one block per distinct structure.

        The first block lists every tensor. Later blocks list only what differs from it, so a
        model with mixed quantization stays readable.
        """
        reference = groups[0][0]
        baseline = self._describe_tensors(reference)
        blocks = []
        for group in groups:
            each = " each" if len(group) > 1 else ""
            title = f"{format_layer_ranges([layer['index'] for layer in group])}: {format_size(group[0]['size'])}{each}"
            tensors = self._describe_tensors(group[0])
            if group is groups[0]:
                lines = [title] + [f"  • {name}: {text}" for name, text in tensors.items()]
            else:
                lines = [f"{title}. Differs from layer {reference['index']}:"]
                lines += [f"  • {name}: {text}" for name, text in tensors.items() if baseline.get(name) != text]
                lines += [f"  • {name}: not present" for name in baseline if name not in tensors]
            blocks.append(''.join(line + '\\l' for line in lines))
        return '--- Layer Details (Structures Vary) ---\\n' + '\\n'.join(blocks) + '\\n'

    def _render_miscellaneous(self):
        """Renders tensors that match no known group, so nothing is left out without notice."""
        misc = self.data.get('miscellaneous') or []
        if not misc:
            return

        shown, hidden = misc[:MAX_OTHER_TENSORS], misc[MAX_OTHER_TENSORS:]
        total_size = format_size(sum(t['size_bytes'] for t in misc))
        with self.dot.subgraph(name="cluster_miscellaneous") as c:
            c.attr(label=f"Other Tensors ({len(misc)}, {total_size})", style='filled', fillcolor='mistyrose')
            for tensor in shown:
                self._add_tensor_node(tensor, c)
            names = [t['name'] for t in shown]
            if hidden:
                hidden_size = format_size(sum(t['size_bytes'] for t in hidden))
                c.node('other_tensors_hidden', label=f"and {len(hidden)} more ({hidden_size})")
                names.append('other_tensors_hidden')
            for above, below in zip(names, names[1:]):
                c.edge(above, below, style='invis')

    def _build_graph(self):
        """Constructs the graphviz graph object from the analysis data."""
        # Pre-computation Globals
        with self.dot.subgraph(name="cluster_globals_pre") as c:
            c.attr(label="Input Tensors", style='filled', fillcolor='whitesmoke')
            for tensor in self.data['globals_pre']:
                self._add_tensor_node(tensor, c)

        # Detailed Layer 0
        self._render_layer_0_detail()

        # Summary of Layer Stack
        self._render_layer_stack_summary()

        # Post-computation Globals
        with self.dot.subgraph(name="cluster_globals_post") as c:
            c.attr(label="Output Tensors", style='filled', fillcolor='whitesmoke')
            for tensor in self.data['globals_post']:
                self._add_tensor_node(tensor, c)

        # Anything that matched none of the groups above
        self._render_miscellaneous()

        # --- Connect the main components ---
        if not self.data['layers']:
            return

        layer_0_cluster_name = f"cluster_layer_{self.data['layers'][0]['index']}"

        if self.data['globals_pre']:
            self.dot.edge(
                self.data['globals_pre'][-1]['name'],
                self.data['layers'][0]['tensors'][0]['name'],
                lhead=layer_0_cluster_name
            )

        if len(self.data['layers']) > 1:
            self.dot.edge(
                self.data['layers'][0]['tensors'][-1]['name'],
                'layer_stack_summary',
                ltail=layer_0_cluster_name
            )
            if self.data['globals_post']:
                self.dot.edge(
                    'layer_stack_summary',
                    self.data['globals_post'][0]['name'],
                    lhead='cluster_globals_post'
                )
        elif self.data['globals_post']:
            self.dot.edge(
                self.data['layers'][0]['tensors'][-1]['name'],
                self.data['globals_post'][0]['name'],
                ltail=layer_0_cluster_name,
                lhead='cluster_globals_post'
            )

    def render(self, save_path: Optional[str] = None):
        """
        Generates the diagram. If save_path is provided, it saves to a file.
        Otherwise, it displays the diagram in the default image viewer.
        """
        # The GUI renders once to display and again to save, so build only the first time.
        if not self._built:
            self._build_graph()
            self._built = True
        try:
            if save_path:
                # The render method adds the extension, so we pass the path without it
                # to avoid a double extension (e.g., 'model.png.png').
                path_without_ext = os.path.splitext(save_path)[0]
                output_filename = self.dot.render(path_without_ext, format='png', view=False, cleanup=True)
                print(f"Diagram saved to {output_filename}")
            else:
                # Render to a temporary file and display
                print("Displaying diagram...")
                self.dot.render(format='png', view=True, cleanup=True)
        except Exception as e:
            print(f"Error rendering graph: {e}")
            print("Please ensure Graphviz is installed and in your system's PATH.")
            raise
