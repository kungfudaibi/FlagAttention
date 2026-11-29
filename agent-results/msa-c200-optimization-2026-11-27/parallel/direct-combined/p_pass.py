"""Guarded pass for the two-query gcu300 MSA prototype (13 residual pages)."""
import re

VALUE = r"%[a-zA-Z0-9_]+"

def forward_probability(ir):
    lines = ir.splitlines()
    operations = set()
    edits = {}

    def find(a, b, predicate):
        return next(i for i in range(a, b) if predicate(lines[i]))

    def values(line):
        return re.findall(VALUE, line)

    def uses(value):
        return len(re.findall(re.escape(value) + r"\b", ir))

    def operands(line, op):
        return values(line.split(f'"{op}"(', 1)[1].split(')', 1)[0])

    qks = [i for i, line in enumerate(lines) if '"gcu.matmul"' in line and 'array<i32: 1, 1, 1, 0, 0>' in line]
    assert len(qks) == 2, qks
    for block, qk in enumerate(qks):
        pv = find(qk + 1, len(lines), lambda line: '"gcu.matmul"' in line)
        assert 'array<i32: 1, 1, 1, 1, 0>' in lines[pv]
        exps = [i for i in range(qk + 1, pv) if '"math.exp2"(' in lines[i]]
        assert len(exps) == 9, exps
        producers = [values(lines[i])[0] for i in exps[:8]]
        write_indices = []
        by_offset = {}
        for v in producers:
            assert uses(v) == 2
            i = find(exps[7]+1, exps[8], lambda line: f'"vector.store"({v}, ' in line)
            _, view, offset = operands(lines[i], 'vector.store')
            if write_indices:
                assert view == tile_view
            tile_view = view
            assert offset not in by_offset
            assert '(vector<128xf32>, memref<1024xf32>, index)' in lines[i]
            by_offset[offset] = v
            write_indices.append(i)

        cast = find(qk, min(write_indices), lambda line: line.lstrip().startswith(tile_view+' = '))
        assert '"memref.reinterpret_cast"' in lines[cast] and '(memref<8x128xf32>) -> memref<1024xf32>' in lines[cast]
        assert 'static_sizes = array<i64: 1024>' in lines[cast] and 'static_strides = array<i64: 1>' in lines[cast]
        tile = operands(lines[cast], 'memref.reinterpret_cast')[0]
        alloc = find(qk, cast, lambda line: line.lstrip().startswith(tile+' = "memref.alloc"'))
        release = find(exps[8], pv, lambda line: f'"memref.dealloc"({tile})' in line)
        assert uses(tile) == 3 and uses(tile_view) == 17
        operations.update((alloc, cast, release, *write_indices))

        remaining = set(by_offset)
        for i in range(exps[8]+1, release):
            line = lines[i]
            if f'"vector.load"({tile_view}, ' not in line:
                continue
            assert '(memref<1024xf32>, index) -> vector<128xf32>' in line
            old, _, offset = values(line)
            assert offset in remaining and uses(old) == 3
            remaining.remove(offset)
            mac = find(i + 1, release, lambda line: '"__gcu_mac_fp32"' in line and old in operands(line, 'gcu.extern_elementwise_op'))
            convert = find(i + 1, release, lambda line: f'"arith.truncf"({old})' in line)
            assert operands(lines[mac], 'gcu.extern_elementwise_op')[2] == old
            assert '(vector<128xf32>) -> vector<128xbf16>' in lines[convert]
            for consumer in (mac, convert):
                assert consumer not in edits
                edits[consumer] = re.sub(re.escape(old) + r"\b", by_offset[offset], lines[consumer])
            operations.add(i)

        assert not remaining
        print('P_IR', block, tile, 'removed 8 P stores and 8 P loads; kept FP32 MAC and BF16 PV conversion', flush=True)

    out = '\n'.join(edits.get(i, line) for i,line in enumerate(lines) if i not in operations) + '\n'
    for name in ('vector.load','vector.store'):
        assert ir.count(f'"{name}"') - out.count(f'"{name}"') == 16
    for name in ('gcu.matmul','math.exp2','arith.truncf','gcu.extern_elementwise_op','memref.dma_wait'):
        assert ir.count(f'"{name}"') == out.count(f'"{name}"')
    return out
