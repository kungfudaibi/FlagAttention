import re

def eliminate_alpha_broadcast(ir,style):
    lines=ir.splitlines()
    edits={}
    remove=set()
    def seek(a,b,p):return next(i for i in range(a,b) if p(lines[i]))
    def sym(s):return re.findall(r'%[a-zA-Z0-9_]+',s)
    def args(i,op):return sym(lines[i].split('"'+op+'"(',1)[1].split(')',1)[0])
    def define(v,stop):return seek(0,stop,lambda l:l.lstrip().startswith(v+' = '))
    def refs(v):return len(re.findall(re.escape(v)+r'\b',ir))
    def number(v,stop):return int(re.search(r'value = (\d+) : index',lines[define(v,stop)])[1])
    qks=[i for i,l in enumerate(lines) if '"gcu.matmul"' in l and '1, 1, 1, 0, 0' in l]
    assert len(qks)==2
    for block,qk in enumerate(qks):
        pv=seek(qk+1,len(lines),lambda l:'"gcu.matmul"' in l)
        bs=[i for i in range(qk+1,pv) if '"memref_ext.broadcast_start"' in lines[i] and '(memref<8x128xf32>, memref<8x1xf32>,' in lines[i]]
        assert len(bs)==1
        op=bs[0]
        dst,src,tag,sg=args(op,'memref_ext.broadcast_start')
        origin=define(src,op)
        state=args(origin,'memref.reinterpret_cast')[0]
        assert '(memref<8xf32>) -> memref<8x1xf32>' in lines[origin]
        assert 'static_strides = array<i64: 1, 1>' in lines[origin]
        assert refs(src)==2 and refs(dst)==4 and refs(state)==4
        wait=op+1
        wtag,wsg,size=args(wait,'memref.dma_wait')
        assert (wtag,wsg)==(tag,sg) and number(sg,op)==0 and number(size,wait)==8
        cast=seek(wait+1,pv,lambda l:'"memref.reinterpret_cast"('+dst+')' in l and '-> memref<1024xf32>' in l)
        view=sym(lines[cast])[0]
        assert refs(view)==9
        release=seek(cast+1,pv,lambda l:'"memref.dealloc"('+dst+')' in l)
        alloc=define(dst,op)
        assert '"memref.alloc"' in lines[alloc]
        remove.update((origin,alloc,op,wait,cast,release))
        st=seek(qk,origin,lambda l:'"vector.store"' in l and ', '+state+', ' in l)
        alpha,checked,off=args(st,'vector.store')
        assert checked==state and number(off,st)==0 and refs(alpha)==2
        assert '"math.exp2"' in lines[define(alpha,st)]
        if style=="forward":
            state_alloc=define(state,origin)
            assert '"memref.alloc"' in lines[state_alloc]
            state_release=seek(op+1,cast,lambda l:'"memref.dealloc"('+state+')' in l)
            remove.update((state_alloc,st,state_release))
            vec=alpha
        else:
            vec=f'%alpha_packed{block}'
            indent=' '*(len(lines[op])-len(lines[op].lstrip()))
            edits[op]=[f'{indent}{vec} = "vector.load"({state}, {sg}) <{{nontemporal = false}}> : (memref<8xf32>, index) -> vector<128xf32>']
            remove.remove(op)
        rows=set()
        for i in range(cast+1,release):
            if '"vector.load"('+view+', ' not in lines[i]:continue
            out,_,offset=sym(lines[i]);row=number(offset,i)//128
            assert number(offset,i)==row*128 and row not in rows
            rows.add(row)
            assert refs(out)==3
            mul=seek(i+1,release,lambda l:'"arith.mulf"' in l and re.search(re.escape(out)+r'\b',l))
            mac=seek(i+1,release,lambda l:'"__gcu_mac_fp32"' in l and re.search(re.escape(out)+r'\b',l))
            assert args(mul,'arith.mulf')[1]==args(mac,'gcu.extern_elementwise_op')[1]==out
            indent=' '*(len(lines[i])-len(lines[i].lstrip()))
            scalar=f'%alpha_scalar_{block}_{row}'
            edits[i]=[f'{indent}{scalar} = "vector.extract"({vec}) <{{static_position = array<i64: {row}>}}> : (vector<128xf32>) -> f32',
                      f'{indent}{out} = "vector.broadcast"({scalar}) : (f32) -> vector<128xf32>']
        assert rows==set(range(8))
        print('ALPHA_IR',style,block,'removed',dst,'forwarded',vec,flush=True)
    out='\n'.join(l for i,line in enumerate(lines) if i not in remove for l in edits.get(i,[line]))+'\n'
    for name in ('memref_ext.broadcast_start','memref.dma_wait'):
        assert ir.count('"'+name+'"')-out.count('"'+name+'"')==2
    for name in ('gcu.matmul','math.exp2','arith.mulf','gcu.extern_elementwise_op'):
        assert ir.count('"'+name+'"')==out.count('"'+name+'"')
    return out
