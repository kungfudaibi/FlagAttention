"""Schedule the first query's packed-K DMA across the second query."""

import re


SSA = re.compile(r"%[a-zA-Z_0-9]+(?:#\d+)?")
OPERANDS = r'"([^"]+)"\(([^)]*)\)'


def operation(line, name):
    match = re.search(OPERANDS, line)
    if match and match[1] == name:
        return SSA.findall(match[2])
    return None


def unique(items):
    (item,) = items
    return item


def integer_constant(line):
    match = re.search(r'"arith.constant"\(\) <\{value = (\d+) : (?:i32|index)\b', line)
    if not match:
        raise ValueError("The residual-page loop requires a static nonempty range")
    return int(match[1])


def schedule_packed_k(ir):
    lines = ir.splitlines()
    definitions = {
        match[1]: i for i, line in enumerate(lines)
        if (match := re.match(r"\s*(%\w+) = ", line))
    }
    qk_a, qk_b = [
        i for i, line in enumerate(lines)
        if operation(line, "gcu.matmul") is not None
        and "array<i32: 1, 1, 1, 0, 0>" in line
        and "memref<128x128xbf16>" in line
    ]
    k_tile = operation(lines[qk_a], "gcu.matmul")[2]
    alloc = definitions[k_tile]
    if operation(lines[alloc], "memref.alloc") is None:
        raise ValueError("Packed K must be allocated as its own tile")
    loop = max(i for i in range(alloc) if operation(lines[i], "scf.for") is not None)
    loop_end = next(i for i in range(qk_b, len(lines)) if lines[i].startswith("      })"))
    begin, end, step, *initial = operation(lines[loop], "scf.for")
    iteration, *carried = SSA.findall(lines[loop + 1])
    yield_values = unique(
        args for line in lines[qk_b:loop_end]
        if line.startswith('        "scf.yield"')
        and (args := operation(line, "scf.yield")) is not None
    )
    assert len(carried) == len(initial) == len(yield_values)
    assert [integer_constant(lines[definitions[operand]]) for operand in (begin, step)] == [0, 1]
    assert integer_constant(lines[definitions[end]]) > 0
    original_dma, dma = unique(
        (i, args) for i in range(alloc, qk_a)
        if (args := operation(lines[i], "memref_ext.slice_start")) and args[0] == k_tile
    )
    tag, previous_slot = dma[-2:]
    slot = unique(value for value, i in definitions.items()
                  if 'value = 4 : index' in lines[i])
    for line in lines[loop:loop_end]:
        if 'memref<9xi32>' in line and (args := SSA.findall(line)):
            if tag in args and slot in args:
                raise ValueError("DMA slot 4 is already used within the loop")
    previous_uses = [line for line in lines[:loop]
                     if "memref<9xi32>" in line
                     and tag in SSA.findall(line) and slot in SSA.findall(line)]
    last_use = operation(previous_uses[-1], "memref.dma_wait") if previous_uses else None
    if last_use is None or last_use[:2] != [tag, slot]:
        raise ValueError("The independent DMA slot must be drained before the loop")
    wait_a = unique(i for i in range(original_dma, qk_a)
                    if (args := operation(lines[i], "memref.dma_wait"))
                    and args[:2] == [tag, previous_slot])
    second_tile = operation(lines[qk_b], "gcu.matmul")[2]
    second_dma = unique(args for line in lines[loop:qk_a]
                        if (args := operation(line, "memref_ext.slice_start"))
                        and args[0] == second_tile)
    wait_b = unique(i for i in range(qk_a + 1, qk_b)
                    if (args := operation(lines[i], "memref.dma_wait"))
                    and args[:2] == second_dma[-2:])
    dealloc = unique(i for i in range(qk_a + 1, qk_b)
                     if operation(lines[i], "memref.dealloc") == [k_tile])
    assert sum(k_tile in SSA.findall(line) for line in lines) == 4

    # Follow the packed K address back to its carried physical page. The address
    # cone must have no side effects or other in-loop inputs.
    address = set()
    pages = set()
    allowed = {"arith.addi", "arith.muli", "arith.index_cast", "gcu.int2ptr",
               "gcu.ptr2memref", "memref.reinterpret_cast"}

    def visit(value):
        if value in carried:
            pages.add(value)
            return
        i = definitions[value]
        if i < loop:
            return
        assert i < original_dma
        name, operands = re.search(OPERANDS, lines[i]).groups()
        assert name in allowed
        if i in address:
            return
        address.add(i)
        for operand in SSA.findall(operands):
            visit(operand)

    visit(dma[1])
    page = unique(pages)
    position = carried.index(page)
    initial_page, next_page = initial[position], yield_values[position]
    assert max(address) < original_dma and qk_a < definitions[next_page] < wait_b
    for i in address:
        value = SSA.findall(lines[i])[0]
        assert all(j in address or j == original_dma for j, line in enumerate(lines)
                   if value in SSA.findall(line))

    def submit(label, page_operand, indent):
        renames = {page: page_operand}
        for number, i in enumerate(sorted(address)):
            renames[SSA.findall(lines[i])[0]] = f"%ak_{label}_{number}"
        packet = lines[original_dma].replace(f", {tag}, {previous_slot})", f", {tag}, {slot})")
        assert packet != lines[original_dma]
        return [
            indent + SSA.sub(lambda match: renames.get(match[0], match[0]), line.strip())
            for line in [*(lines[i] for i in sorted(address)), packet]
        ]

    # Keep the tile live for the whole loop so local allocation cannot reuse
    # its storage for the other query. Reuse the drained DMA slot on each turn.
    pre_loop = [lines[alloc][2:], *submit("first", initial_page, "      ")]
    next_submit = [
        f'        %ak_next_iter = "arith.addi"({iteration}, {step}) : (i32, i32) -> i32',
        f'        %ak_has_next = "arith.cmpi"(%ak_next_iter, {end}) <{{predicate = 2 : i64}}> : (i32, i32) -> i1',
        '        "scf.if"(%ak_has_next) ({',
        *submit("next", next_page, "          "),
        '          "scf.yield"() : () -> ()',
        '        }, {',
        '        }) : (i1) -> ()',
    ]
    removed = address | {alloc, original_dma, dealloc}
    result = []
    for i, line in enumerate(lines):
        if i == loop:
            result.extend(pre_loop)
        if i == wait_b:
            result.extend(next_submit)
        if i not in removed:
            if i == wait_a:
                line = line.replace(f"({tag}, {previous_slot},", f"({tag}, {slot},")
            result.append(line)
        if i == loop_end:
            result.append(lines[dealloc][2:])
    return "\n".join(result) + "\n"

