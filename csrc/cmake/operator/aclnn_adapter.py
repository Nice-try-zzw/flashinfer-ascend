"""Generate a typed adapter from one recipe and its CANN-generated ACLNN header.

This build input uses only the standard library and runs after OpDef codegen.
No hand-authored operator switch or SDK probing is involved.
"""

import argparse
import configparser
import hashlib
import json
from pathlib import Path
import re


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True).encode("ascii")).hexdigest()


def _name(value):
    return value.replace("_", "").lower()


def workspace_signature(recipe, headers):
    entry = recipe["host_entry"] + "GetWorkspaceSize"
    matches = []
    for path in sorted(Path(headers).glob("aclnn_*.h")):
        text = re.sub(r"/\*.*?\*/|//[^\n]*", "", path.read_text(), flags=re.S)
        match = re.search(r"\b" + re.escape(entry) + r"\s*\((.*?)\)\s*;", text, re.S)
        if match:
            matches.append((path, match[1]))
    if len(matches) != 1:
        raise ValueError("expected exactly one generated ACLNN header for " + entry)
    header, signature = matches[0]
    arguments = []
    for argument in signature.split(","):
        argument = " ".join(argument.split())
        match = re.fullmatch(r"(.+?[ *])([A-Za-z_][A-Za-z0-9_]*)", argument)
        if match is None:
            raise ValueError("unsupported generated ACLNN argument: " + argument)
        arguments.append((match[1].strip(), match[2]))
    tensors = recipe["tensor_parameters"]
    # CANN's C API appends Optional to optional input names and Out to each
    # output name when there are multiple outputs. Bind these exact aliases,
    # without accepting arbitrary names or reordering identical tensor types.
    expected = [(p["name"] + ("Optional" if p.get("optional", False) else ""), "aclTensor*")
                for p in tensors if p["role"] == "input"]
    types = {"bool": "bool", "int64": "int64_t", "float64": "double", "string": "char*"}
    expected += [(p["name"], types[p["dtype"]]) for p in recipe.get("attributes", ())]
    outputs = [p for p in tensors if p["role"] == "output"]
    expected += [(p["name"] + ("Out" if len(outputs) > 1 else ""), "aclTensor*") for p in outputs]
    expected += [("workspaceSize", "uint64_t*"), ("executor", "aclOpExecutor**")]
    actual = [(_name(name), re.sub(r"\s|\bconst\b", "", dtype)) for dtype, name in arguments]
    wanted = [(_name(name), dtype) for name, dtype in expected]
    # CANN canonicalizes a single output's C parameter name to "out".
    # Its position and type remain exact; multiple outputs are never reordered.
    if len(outputs) == 1 and len(actual) == len(wanted) and actual[-3][0] == "out":
        actual[-3] = (wanted[-3][0], actual[-3][1])
    # Optional string attributes are nullable pointers in CANN's C signature;
    # scalar optional attributes keep their ordinary parameter names.
    inputs = sum(p["role"] == "input" for p in tensors)
    for index, attribute in enumerate(recipe.get("attributes", ()), inputs):
        if (attribute["dtype"] == "string" and index < len(actual)
                and actual[index][0] == wanted[index][0] + "optional"):
            actual[index] = (wanted[index][0], actual[index][1])
    if actual != wanted:
        raise ValueError("generated ACLNN ABI does not match NativeBinding: expected %r, got %r"
                         % (wanted, actual))
    return header, arguments


def validate_device_entry(recipe, ops_info):
    """Bind the author's entry name to OpDef codegen without rewriting C++."""
    info = configparser.ConfigParser(interpolation=None)
    info.optionxform = str
    with Path(ops_info).open() as source:
        info.read_file(source)
    op_type = recipe["package_op_type"]
    actual = info.get(op_type, "opInterface.value", fallback=None)
    if actual != recipe["device_entry"]:
        raise ValueError("OpDef device entry does not match BuildConfig.device_entry: "
                         "op_type=%s, declared=%s, generated=%s"
                         % (op_type, recipe["device_entry"], actual))


def prevalidation_source(recipe, arguments, signature, names, entry):
    """Generate metadata-driven checks and preserve the original raw ABI symbol."""
    parameters = recipe["tensor_parameters"]
    constraints = {c["name"]: c for c in recipe.get("shape_constraints", ())}
    dtype_names = {
        "bfloat16": "DT_BF16", "float16": "DT_FLOAT16", "float32": "DT_FLOAT",
        "int8": "DT_INT8", "int16": "DT_INT16", "int32": "DT_INT32", "int64": "DT_INT64",
        "uint8": "DT_UINT8", "bool": "DT_BOOL",
    }
    lines = [
        '#include "aclnn_kernels/common/op_error_check.h"',
        '#include "opdev/data_type_utils.h"',
        '#include "opdev/format_utils.h"',
        '#include "opdev/tensor_view_utils.h"',
        'static aclnnStatus fi_validate_tensors(' +
        ", ".join("const aclTensor *" + p["name"] for p in parameters) + ') {',
    ]
    for parameter in parameters:
        name = parameter["name"]
        if parameter.get("optional", False):
            raise ValueError("ACL prevalidation currently requires non-optional tensors")
        lines += [
            f'  if ({name} == nullptr) {{',
            f'    OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "{name} must not be null"); return ACLNN_ERR_PARAM_NULLPTR;',
            '  }',
            f'  if ({name}->GetDataType() != op::DataType::{dtype_names[parameter["dtype"]]}) {{',
            f'    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "{name} dtype violates NativeBinding"); return ACLNN_ERR_PARAM_INVALID;',
            '  }',
            f'  if (!op::IsContiguous({name}) || op::IsPrivateFormat({name}->GetStorageFormat())) {{',
            f'    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "{name} requires contiguous ND storage"); return ACLNN_ERR_PARAM_INVALID;',
            '  }',
            f'  const op::Shape& fi_shape_{name} = {name}->GetViewShape();',
            f'  if (fi_shape_{name}.GetDimNum() != {len(parameter["shape"])}U) {{',
            f'    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "{name} rank violates NativeBinding"); return ACLNN_ERR_PARAM_INVALID;',
            '  }',
        ]
    symbols = {}
    for parameter in parameters:
        for index, dimension in enumerate(parameter["shape"]):
            if isinstance(dimension, str):
                symbols.setdefault(dimension, (parameter["name"], index))
    for symbol, (tensor, index) in symbols.items():
        if not symbol.isidentifier() or symbol not in constraints:
            raise ValueError("ACL prevalidation requires a named shape constraint for " + symbol)
        constraint = constraints[symbol]
        variable = "fi_dim_" + symbol
        lines.append(f'  const int64_t {variable} = fi_shape_{tensor}.GetDim({index});')
        lines.append(f'  if ({variable} < {constraint["minimum"]} || {variable} > {constraint["maximum"]}) {{')
        lines += [
            f'    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "{symbol} is outside its NativeBinding range"); return ACLNN_ERR_PARAM_INVALID;',
            '  }',
        ]
        if constraint.get("multiple_of", 1) != 1:
            lines.append(f'  if ({variable} % {constraint["multiple_of"]} != 0) {{')
            lines += [
                f'    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "{symbol} violates its alignment constraint"); return ACLNN_ERR_PARAM_INVALID;',
                '  }',
            ]
    for parameter in parameters:
        name = parameter["name"]
        for index, dimension in enumerate(parameter["shape"]):
            expected = str(dimension) if isinstance(dimension, int) else "fi_dim_" + dimension
            lines += [
                f'  if (fi_shape_{name}.GetDim({index}) != {expected}) {{',
                f'    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "{name} shape violates NativeBinding"); return ACLNN_ERR_PARAM_INVALID;',
                '  }',
            ]
    lines += ['  return ACLNN_SUCCESS;', '}']
    workspace = entry + "GetWorkspaceSize"
    unchecked = workspace + "Unchecked"
    input_count = sum(p["role"] == "input" for p in parameters)
    output_count = len(parameters) - input_count
    attribute_count = len(recipe.get("attributes", ()))
    validation_names = [name for _, name in arguments[:input_count]]
    validation_names += [name for _, name in arguments[
        input_count + attribute_count:input_count + attribute_count + output_count]]
    assert len(validation_names) == len(parameters)
    lines += [
        f'extern "C" aclnnStatus {unchecked}({signature});',
        f'FI_EXPORT aclnnStatus {workspace}({signature}) {{',
        '  if (workspaceSize == nullptr || executor == nullptr) {',
        '    OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "workspaceSize/executor must not be null");',
        '    return ACLNN_ERR_PARAM_NULLPTR;',
        '  }',
        '  const aclnnStatus status = fi_validate_tensors(' +
        ", ".join(validation_names) + ');',
        '  if (status != ACLNN_SUCCESS) return status;',
        f'  return {unchecked}({names});',
        '}',
    ]
    return "\n".join(lines) + "\n"


def generate(recipe_file, headers, output, *, ops_info=None, prevalidate=False):
    recipe = json.loads(Path(recipe_file).read_text())
    if recipe.get("schema_version") != 2:
        raise ValueError("typed ACLNN generation requires a v2 recipe")
    if ops_info is not None:
        validate_device_entry(recipe, ops_info)
    header, arguments = workspace_signature(recipe, headers)
    digest = fingerprint(recipe)
    signature = ", ".join(dtype + " " + name for dtype, name in arguments)
    names = ", ".join(name for _, name in arguments)
    entry = recipe["host_entry"]
    source = (
        '// Generated from NativeBinding and the matching CANN OpDef header.\n'
        '#include "' + header.name + '"\n'
        '#define FI_EXPORT extern "C" __attribute__((visibility("default")))\n'
        'FI_EXPORT const char* fi_aclnn_binding_fingerprint() { return "' + digest + '"; }\n'
        'FI_EXPORT aclnnStatus fi_aclnn_workspace(' + signature + ') {\n'
        '  return ' + entry + 'GetWorkspaceSize(' + names + ');\n}\n'
        'FI_EXPORT aclnnStatus fi_aclnn_launch(void* workspace, uint64_t size, '
        'aclOpExecutor* executor, aclrtStream stream) {\n'
        '  return ' + entry + '(workspace, size, executor, stream);\n}\n'
    )
    if prevalidate:
        marker = 'FI_EXPORT aclnnStatus fi_aclnn_workspace('
        source = source.replace(marker, prevalidation_source(recipe, arguments, signature, names, entry) + marker, 1)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(source)
    metadata = dict(schema_version=1, kernel_id=recipe["kernel_id"],
                    recipe_fingerprint=digest, host_entry=entry,
                    tensor_parameters=recipe["tensor_parameters"],
                    attributes=recipe.get("attributes", []),
                    header_sha256=hashlib.sha256(header.read_bytes()).hexdigest(),
                    source_sha256=hashlib.sha256(source.encode()).hexdigest())
    output.with_suffix(".json").write_text(json.dumps(metadata, sort_keys=True, indent=2) + "\n")
    output.with_suffix(".h").write_bytes(header.read_bytes())
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", required=True)
    parser.add_argument("--headers", required=True)
    parser.add_argument("--ops-info", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--prevalidate", action="store_true")
    args = parser.parse_args()
    generate(args.recipe, args.headers, args.output, ops_info=args.ops_info, prevalidate=args.prevalidate)
