import unittest
from unittest.mock import MagicMock, patch, call
import sys
import os

# Add src directory to path to import renderer
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))
from renderer import MAX_OTHER_TENSORS, GraphRenderer, format_layer_ranges, format_size

class TestGraphRenderer(unittest.TestCase):

    def setUp(self):
        """Set up sample analysis data for testing."""
        self.analysis_data = {
            'summary': {'total_params': 1000, 'total_size_bytes': 1024000},
            'globals_pre': [
                {'name': 'token_embd', 'shape': [10, 10], 'size_bytes': 100}
            ],
            'layers': [
                {
                    'index': 0,
                    'size': 500,
                    'tensors': [
                        {'name': 'layer.0.attn', 'shape': [5, 5], 'size_bytes': 250},
                        {'name': 'layer.0.ffn', 'shape': [5, 5], 'size_bytes': 250},
                    ]
                },
                {
                    'index': 1,
                    'size': 600,
                    'tensors': [
                        {'name': 'layer.1.attn', 'shape': [6, 6], 'size_bytes': 300},
                    ]
                }
            ],
            'globals_post': [
                {'name': 'output', 'shape': [10, 10], 'size_bytes': 100}
            ],
            'miscellaneous': []
        }

    def test_format_size(self):
        """Test the format_size utility function."""
        self.assertEqual(format_size(500), "500 B")
        self.assertEqual(format_size(2048), "2.00 KB")
        self.assertEqual(format_size(1048576 * 2.5), "2.50 MB")
        self.assertEqual(format_size(1073741824 * 3), "3.00 GB")

    @patch('renderer.graphviz.Digraph')
    def test_renderer_initialization(self, MockDigraph):
        """Test if the Digraph object is initialized with correct attributes."""
        renderer = GraphRenderer(self.analysis_data)
        mock_dot = MockDigraph.return_value

        mock_dot.attr.assert_any_call(rankdir='TB', splines='ortho', nodesep='0.8', ranksep='1.2')
        mock_dot.attr.assert_any_call('node', shape='box', style='rounded,filled', fillcolor='lightblue')

    @patch('renderer.graphviz.Digraph')
    def test_render_save_and_display(self, MockDigraph):
        """Test the main render method for both saving and displaying."""
        mock_dot_instance = MockDigraph.return_value

        renderer = GraphRenderer(self.analysis_data)

        # We mock _build_graph because its internal logic is tested elsewhere.
        renderer._build_graph = MagicMock()

        # --- Test Case 1: Saving the diagram ---
        renderer.render(save_path='test_output.png')

        # Check that the graph was built
        renderer._build_graph.assert_called_once()

        # Check that the final render call was made correctly for saving
        mock_dot_instance.render.assert_called_once_with(
            'test_output', format='png', view=False, cleanup=True
        )

        # --- Test Case 2: Displaying the diagram ---
        # Reset the mock for the next call
        mock_dot_instance.render.reset_mock()

        renderer.render(save_path=None)

        # Check that the final render call was made correctly for displaying
        mock_dot_instance.render.assert_called_once_with(
            format='png', view=True, cleanup=True
        )

    @patch('renderer.graphviz.Digraph')
    def test_layer_0_detail_vertical_rendering(self, MockDigraph):
        """Test detailed rendering of Layer 0 enforces a vertical layout."""
        mock_dot_instance = MockDigraph.return_value

        # Use a MagicMock to simulate the subgraph context manager
        mock_subgraph = MagicMock()
        mock_dot_instance.subgraph.return_value.__enter__.return_value = mock_subgraph

        renderer = GraphRenderer(self.analysis_data)
        # We patch _add_tensor_node because we're not testing its functionality here,
        # only that it's called correctly.
        renderer._add_tensor_node = MagicMock()

        renderer._render_layer_0_detail()

        # 1. Check that a cluster is created for Layer 0
        mock_dot_instance.subgraph.assert_any_call(name='cluster_layer_0')

        # 2. Check that tensor nodes were added for each tensor in layer 0
        self.assertEqual(renderer._add_tensor_node.call_count, 2)

        # 3. Check that an invisible edge was created to enforce vertical layout
        # This is the key change from the previous implementation.
        layer_0_tensors = self.analysis_data['layers'][0]['tensors']
        expected_edge_call = call(
            layer_0_tensors[0]['name'],
            layer_0_tensors[1]['name'],
            style='invis'
        )
        mock_subgraph.edge.assert_has_calls([expected_edge_call])

    @patch('renderer.graphviz.Digraph')
    def test_layer_stack_summary_structures_vary(self, MockDigraph):
        """Test the summary for layers with varying structures, ensuring detailed breakdown."""
        mock_dot_instance = MockDigraph.return_value

        # Create data where layer 1 and 2 have different tensor structures
        varied_data = self.analysis_data.copy()
        varied_data['layers'] = [
            self.analysis_data['layers'][0], # Layer 0 (for context)
            {
                'index': 1, 'size': 100, 'structure_signature': 'sig1',
                'tensors': [{'name': 'layer.1.attn', 'shape': [10], 'size_bytes': 100}]
            },
            {
                'index': 2, 'size': 200, 'structure_signature': 'sig2',
                'tensors': [
                    {'name': 'layer.2.ffn_1', 'shape': [20], 'size_bytes': 100},
                    {'name': 'layer.2.ffn_2', 'shape': [20], 'size_bytes': 100},
                ]
            }
        ]

        renderer = GraphRenderer(varied_data)
        renderer._render_layer_stack_summary()

        args, kwargs = mock_dot_instance.node.call_args
        label = kwargs['label']

        # Check for the correct title
        self.assertIn("--- Layer Details (Structures Vary) ---", label)

        # The first structure is listed in full (left-aligned)
        self.assertIn("Layer 1: 100 B\\l", label)
        self.assertIn("• attn: [10] (100 B)\\l", label)

        # Later structures list only what differs from the first
        self.assertIn("Layer 2: 200 B. Differs from layer 1:\\l", label)
        self.assertIn("• ffn_1: [20] (100 B)\\l", label)
        self.assertIn("• ffn_2: [20] (100 B)\\l", label)
        self.assertIn("• attn: not present\\l", label)

    @patch('renderer.graphviz.Digraph')
    def test_varied_layers_are_grouped_by_structure(self, MockDigraph):
        """Alternating structures produce one block each, not one block per layer."""
        def layer(index, size):
            return {
                'index': index, 'size': size, 'structure_signature': size,
                'tensors': [
                    {'name': f'blk.{index}.norm', 'shape': [4], 'size_bytes': 16},
                    {'name': f'blk.{index}.attn', 'shape': [8, 8], 'size_bytes': size},
                ]
            }

        data = dict(self.analysis_data, layers=[layer(i, 100 if i % 2 else 200) for i in range(41)])
        renderer = GraphRenderer(data)
        renderer._render_layer_stack_summary()
        label = MockDigraph.return_value.node.call_args.kwargs['label']

        self.assertEqual(label.count('attn:'), 2)
        self.assertEqual(label.count('norm:'), 1)  # identical in both groups, so listed once

    def test_format_layer_ranges(self):
        self.assertEqual(format_layer_ranges([4]), "Layer 4")
        self.assertEqual(format_layer_ranges([1, 2, 3, 7, 9, 10]), "Layers 1-3, 7, 9-10")

    def test_other_tensors_are_drawn(self):
        """Tensors outside the known groups appear in the diagram, and a long list is counted."""
        extra = 5
        data = dict(self.analysis_data, miscellaneous=[
            {'name': f'v.patch_{i}', 'shape': [2], 'size_bytes': 8} for i in range(MAX_OTHER_TENSORS + extra)
        ])
        renderer = GraphRenderer(data)
        renderer._build_graph()
        source = renderer.dot.source

        self.assertIn(f"Other Tensors ({MAX_OTHER_TENSORS + extra}, 136 B)", source)
        self.assertIn("v.patch_0", source)
        self.assertNotIn(f"v.patch_{MAX_OTHER_TENSORS}", source)
        self.assertIn(f"and {extra} more (40 B)", source)

    @patch('renderer.graphviz.Digraph')
    def test_graph_is_built_once(self, MockDigraph):
        """Displaying and then saving must not add every node and edge twice."""
        renderer = GraphRenderer(self.analysis_data)
        renderer._build_graph = MagicMock()
        renderer.render()
        renderer.render(save_path='out.png')
        renderer._build_graph.assert_called_once()

if __name__ == '__main__':
    unittest.main()
