# gguf-viz

Draws the structure of a GGUF language model file as a diagram, with the shape and size of its
tensors.

The first layer is shown tensor by tensor. The remaining layers are summarized, and layers that
differ, for example from mixed quantization, are grouped with their differences listed.

<img src="docs/example.png" alt="Diagram of a 135M-parameter model" width="350">

## Install

Needs Python 3.9 or newer and the [Graphviz](https://graphviz.org/download/) program, with
`dot` on your PATH.

```bash
pip install -r requirements.txt
```

## Use

```bash
python src/main.py model.gguf                      # open the diagram
python src/main.py model.gguf --save-to model.png  # save it
python src/main.py --gui                           # small desktop window
```

It also prints the total parameters, total size and layer count.

## Limits

- It shows how tensors are grouped and sized, not the model's real computation graph.
- Layers are recognized by the names `blk.N.` and `layers.N.`. Anything else, such as a vision
  encoder, appears under "Other Tensors", which lists the first 12 and counts the rest.

## Tests

```bash
pip install pytest && pytest
```

## Credits

A small experiment. Most of the code was written by Google's Jules coding agent from my
prompts. Later fixes, tests and this README were written with Claude Code.
