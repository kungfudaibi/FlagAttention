import re

def pipeline_a_k(ir):
    lines = ir.splitlines()
    def one(part):
        matches=[i for i,l in enumerate(lines) if part in l]
        assert len(matches)==1,(part,matches)
        return matches[0]

    loop_in=one('"llvm.br"(%0, %245, %229, %313, %393, %541, %574, %607, %640)[^bb16]')
    issue=one('"llvm.call"(%771, %694, %772, %773, %769, %774, %775, %0, %0, %16)')
    wait=one('"llvm.call"(%801)')
    consume=one('"llvm.call"(%157, %694, %696,')
    next_block=one('^bb21:  // 2 preds:')
    b_wait_ptr=one('%1323 = "llvm.getelementptr"(%56)')
    loop_out=one('"llvm.br"(%1192, %665, %685, %673, %693, %1226, %1258, %1290, %1322)[^bb16]')
    alloc=one('gcu.local_memory_size = 153088 : i64')

    assert loop_in < issue < wait < consume < next_block < b_wait_ptr < loop_out < alloc
    assert 'array<i32: 1>' in lines[wait-2]
    assert '%1290 = "llvm.load"' in lines[one('%1290 = "llvm.load"')]
    assert 'value = 13 : i32' in lines[one('%19 = "llvm.mlir.constant"')]
    assert '%694 = "llvm.getelementptr"(%74)' in lines[one('%694 = "llvm.getelementptr"(%74)')]
    assert '%706 = "llvm.getelementptr"(%74)' in lines[one('%706 = "llvm.getelementptr"(%74)')]
    assert sum('= "llvm.getelementptr"(%56)' in l and 'array<i32: 4>' in l for l in lines[loop_in:loop_out])==0

    dead=lines[issue-13:issue+1]
    kept=dead[:2]+dead[3:]  # The skipped %765 multiplies the current page for A V.
    assert '%765 = "llvm.mul"(%760, %18)' in dead[2]
    assert 'tops_slice_async_2_bf16' in kept[-1]
    mapping={re.search(r'^\s*(%\d+) =',l).group(1):f'%ak__{i}' for i,l in enumerate(kept[:-1])}
    def packet(name, page):
        names={old:new.replace('ak__',name) for old,new in mapping.items()}
        names.update({'%760':page,'%694':'%ak_tile'})
        result=[re.sub(r'%\d+',lambda m:names.get(m[0],m[0]),l) for l in kept]
        dte=[i for i,l in enumerate(result) if '"llvm.getelementptr"(%56)' in l]
        assert len(dte)==1 and 'array<i32: 1>' in result[dte[0]]
        result[dte[0]]=result[dte[0]].replace('array<i32: 1>','array<i32: 4>')
        return result

    tile=lines[one('%694 = "llvm.getelementptr"(%74)')].replace('%694','%ak_tile').replace('65536','155648')
    prefill=packet('ak_first_', '%607')
    prefetch=packet('ak_next_', '%1290')
    cmp=lines[one('%762 = "llvm.icmp"(%753, %19)')].replace('%762','%ak_has_next').replace('%753','%1192')
    branch=lines[one('"llvm.cond_br"(%762)[^bb17, ^bb26]')].replace('%762','%ak_has_next').replace('^bb17, ^bb26','^ak_next, ^ak_join')
    jump='      "llvm.br"()[^ak_join] : () -> ()'
    lines[alloc]=lines[alloc].replace('153088','188416')
    lines[b_wait_ptr:b_wait_ptr]=[cmp,branch,'    ^ak_next:']+prefetch+[jump,'    ^ak_join:']
    lines[consume]=lines[consume].replace('%694','%ak_tile')
    lines[wait-2]=lines[wait-2].replace('array<i32: 1>','array<i32: 4>')
    lines[issue-13:issue+1]=[dead[2]]
    lines[loop_in:loop_in]=[tile]+prefill
    out='\n'.join(lines)+'\n'
    assert len(re.findall(r'tops_slice_async_2_bf16',out))==len(re.findall(r'tops_slice_async_2_bf16',ir))+1
    return out
