"""Rejoin two sequential ONNX subgraphs at their exported tensor boundaries."""
import argparse
from pathlib import Path

import onnx
from onnx import checker, compose, helper


def boundary_values(first, second):
    weights = {value.name for value in second.graph.initializer}
    weights.update(value.values.name for value in second.graph.sparse_initializer)
    outputs = {value.name: value for value in first.graph.output}
    inputs = {value.name: value for value in second.graph.input if value.name not in weights}
    return outputs, inputs


def check_connection(source, target):
    label = f"{source.name} -> {target.name}"
    if not (source.type.HasField("tensor_type") and target.type.HasField("tensor_type")):
        raise ValueError(f"{label}: expected tensor ports")
    a, b = source.type.tensor_type, target.type.tensor_type
    if a.elem_type != b.elem_type:
        raise ValueError(f"{label}: dtype mismatch. Check the split boundary.")
    if not (a.HasField("shape") and b.HasField("shape")):
        return
    left, right = a.shape.dim, b.shape.dim
    if len(left) != len(right):
        raise ValueError(f"{label}: rank mismatch ({len(left)} vs {len(right)})")
    for axis, (x, y) in enumerate(zip(left, right)):
        if x.HasField("dim_value") and y.HasField("dim_value") and x.dim_value != y.dim_value:
            raise ValueError(f"{label}: axis {axis} differs ({x.dim_value} vs {y.dim_value})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("-o", "--output", type=Path, default=Path("merged.onnx"))
    parser.add_argument("--inspect", action="store_true", help="Print boundary tensors and exit")
    parser.add_argument("--map", nargs=2, action="append", metavar=("OUTPUT1", "INPUT2"),
                        help="Specify the full wiring explicitly. Repeat for each connection.")
    parser.add_argument("--prefix2", help="Prefix all names in part 2 if unrelated names collide")
    args = parser.parse_args()

    first = onnx.load(args.first, load_external_data=not args.inspect)
    second = onnx.load(args.second, load_external_data=not args.inspect)
    outputs, inputs = boundary_values(first, second)
    for title, ports in [("Part 1 outputs", outputs), ("Part 2 inputs", inputs)]:
        print(title)
        for port in ports.values():
            print(f"  {port.name}  {helper.printable_type(port.type)}")
    if args.inspect:
        return
    if args.output.resolve() in {args.first.resolve(), args.second.resolve()}:
        parser.error("Choose an output path different from the source files.")

    pairs = args.map or [(name, name) for name in inputs if name in outputs]
    if not pairs:
        parser.error("No matching tensor names. Use --map OUTPUT1 INPUT2.")
    seen = set()
    for src, dst in pairs:
        if src not in outputs or dst not in inputs:
            parser.error(f"Unknown boundary tensor in {src} -> {dst}. See the names above.")
        if dst in seen:
            parser.error(f"Part 2 input {dst} has multiple connections.")
        seen.add(dst)
        check_connection(outputs[src], inputs[dst])
        print(f"  Connecting {src} -> {dst}")

    merged = compose.merge_models(first, second, io_map=pairs, prefix2=args.prefix2)
    checker.check_model(merged, full_check=True)
    onnx.save(merged, args.output)
    print(f"Saved {args.output}")
    print("Merged inputs:", [port.name for port in merged.graph.input])
    print("Merged outputs:", [port.name for port in merged.graph.output])


if __name__ == "__main__":
    main()
