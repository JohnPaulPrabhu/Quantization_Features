"""Rejoin two sequential ONNX subgraphs at their exported tensor boundaries."""
import argparse
from pathlib import Path

import onnx
from onnx import TensorProto, checker, compose, helper, numpy_helper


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


def constant_definitions(graph):
    definitions = {t.name: t for t in graph.initializer}
    for node in graph.node:
        if node.domain in ("", "ai.onnx") and node.op_type == "Constant":
            definitions[node.output[0]] = node
    return definitions


def constant_tensor(definition):
    """Read the ONNX dtype, dimensions and contents independently of storage form."""
    if isinstance(definition, TensorProto):
        return definition
    attr, = definition.attribute
    if attr.name == "value":
        return attr.t
    scalar_types = {"float": TensorProto.FLOAT, "int": TensorProto.INT64,
                    "string": TensorProto.STRING}
    field = attr.name.removeprefix("value_")
    dtype = scalar_types.get(field.rstrip("s"))
    if dtype is None:
        raise ValueError(f"Unsupported Constant attribute {attr.name!r} on {definition.output[0]!r}")
    values = helper.get_attribute_value(attr)
    if field.endswith("s"):
        return helper.make_tensor("", dtype, [len(values)], values)
    return helper.make_tensor("", dtype, [], [values])


def same_constant(left, right):
    if left.data_type != right.data_type or list(left.dims) != list(right.dims):
        return False
    # Compare string bytes directly, including arbitrary non-UTF8 payloads.
    if left.data_type == TensorProto.STRING:
        return list(left.string_data) == list(right.string_data)
    a = numpy_helper.to_array(left)
    b = numpy_helper.to_array(right)
    return a.tobytes() == b.tobytes()


def share_constants(first, second, connections):
    a, b = constant_definitions(first), constant_definitions(second)
    shared = a.keys() & b.keys()
    if not shared:
        return []
    graph_inputs = {p.name for graph in (first, second) for p in graph.input}
    outputs = {p.name for p in first.output}
    used_outputs = {src for src, _ in connections}
    second_outputs = {p.name for p in second.output}
    restore_outputs = []
    for name in sorted(shared):
        if name in graph_inputs:
            raise ValueError(f"{name!r} is an overridable graph input, not a fixed constant.")
        left, right = constant_tensor(a[name]), constant_tensor(b[name])
        if not same_constant(left, right):
            raise ValueError(f"Conflicting constant {name!r}: dtype, shape, or values differ. "
                             "One tensor name cannot represent both in a flat graph.")
        port = helper.make_tensor_value_info(name, left.data_type, list(left.dims))
        # Expose the shared value as a temporary link for ONNX composition.
        if name not in outputs:
            first.output.append(port)
        elif name not in used_outputs and name not in second_outputs:
            restore_outputs.append(next(p for p in first.output if p.name == name))
        second.input.append(port)
        connections.append((name, name))
        print(f"  Sharing constant {name}")
    for group in (second.initializer, second.value_info):
        for index in reversed(range(len(group))):
            if group[index].name in shared:
                del group[index]
    for index in reversed(range(len(second.node))):
        node = second.node[index]
        if node.output and node.output[0] in shared:
            del second.node[index]
    return restore_outputs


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

    restore_outputs = []
    if not args.prefix2:
        restore_outputs = share_constants(first.graph, second.graph, pairs)
    merged = compose.merge_models(first, second, io_map=pairs, prefix2=args.prefix2)
    if restore_outputs:
        ports = {p.name: p for p in [*merged.graph.output, *restore_outputs]}
        order = dict.fromkeys([*outputs, *(p.name for p in second.graph.output)])
        ordered_ports = [ports[name] for name in order if name in ports]
        del merged.graph.output[:]
        merged.graph.output.extend(ordered_ports)
    checker.check_model(merged, full_check=True)
    onnx.save(merged, args.output)
    print(f"Saved {args.output}")
    print("Merged inputs:", [port.name for port in merged.graph.input])
    print("Merged outputs:", [port.name for port in merged.graph.output])


if __name__ == "__main__":
    main()
