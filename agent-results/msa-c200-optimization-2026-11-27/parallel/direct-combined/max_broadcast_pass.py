import re

def eliminate_max_broadcast(ir, style):
    lines=ir.splitlines()
    edited={}
    removed=set()
    def find(a,b,p):return next(i for i in range(a,b) if p(lines[i]))
    def symbols(s):return re.findall(r'%[a-zA-Z0-9_]+',s)
    def args(i,op):
        return symbols(lines[i].split('"'+op+'"(',1)[1].split(')',1)[0])
    def define(v,stop):
        return find(0,stop,lambda l:l.lstrip().startswith(v+' = '))
    def refs(v):
        return len(re.findall(re.escape(v)+r'\b',ir))
    def index_value(v,stop):
        return int(re.search(r'value = (\d+) : index',lines[define(v,stop)])[1])
    qks=[i for i,l in enumerate(lines) if '"gcu.matmul"' in l and '1, 1, 1, 0, 0' in l]
    assert len(qks)==2
    for block,qk in enumerate(qks):
        pv=find(qk+1,len(lines),lambda l:'"gcu.matmul"' in l)
        row_broadcasts=[i for i in range(qk+1,pv) if '"memref_ext.broadcast_start"' in lines[i] and '(memref<8x128xf32>, memref<8x1xf32>,' in lines[i]]
        assert len(row_broadcasts)==2
        op=row_broadcasts[0]
        expanded,src,tag,sg=args(op,'memref_ext.broadcast_start')
        origin=define(src,op)
        state=args(origin,'memref.reinterpret_cast')[0]
        assert re.fullmatch(r'%arg\d+',state)
        assert '(memref<8xf32>) -> memref<8x1xf32>' in lines[origin] and 'static_strides = array<i64: 1, 1>' in lines[origin]
        assert refs(src)==2 and refs(expanded)==4
        wait=op+1
        wtag,wsg,size=args(wait,'memref.dma_wait')
        assert (wtag,wsg)==(tag,sg)
        assert index_value(sg,op)==0 and index_value(size,wait)==8
        cast=find(wait+1,pv,lambda l:'"memref.reinterpret_cast"('+expanded+')' in l and '-> memref<1024xf32>' in l)
        view=symbols(lines[cast])[0]
        assert refs(view)==9
        release=find(cast+1,pv,lambda l:'"memref.dealloc"('+expanded+')' in l)
        alloc=define(expanded,op)
        assert '"memref.alloc"' in lines[alloc]
        removed.update((origin,alloc,op,wait,cast,release))
        rows=set()
        vec=f'%max_broadcast_input{block}'
        seen_first=False
        for i in range(cast+1,release):
            if '"vector.load"('+view+', ' not in lines[i]:continue
            lhs,_,offset=symbols(lines[i])
            base=index_value(offset,i)
            assert base%128==0 and base//128 not in rows
            row=base//128;rows.add(row)
            consumer=find(i+1,release,lambda l:'"arith.subf"' in l and re.search(re.escape(lhs)+r'\b',l))
            assert args(consumer,'arith.subf')[1]==lhs and refs(lhs)==2
            indent=lines[i][:len(lines[i])-len(lines[i].lstrip())]
            scalar=f'%max_broadcast_s{block}_{row}'
            new=[]
            if style=='vector':
                if not seen_first:
                    new.append(f'{indent}{vec} = "vector.load"({state}, {sg}) <{{nontemporal = false}}> : (memref<8xf32>, index) -> vector<128xf32>')
                    seen_first=True
                new.append(f'{indent}{scalar} = "vector.extract"({vec}) <{{static_position = array<i64: {row}>}}> : (vector<128xf32>) -> f32')
            else:
                index=f'%max_broadcast_i{block}_{row}'
                new.append(f'{indent}{index} = "arith.constant"() <{{value = {row} : index}}> : () -> index')
                new.append(f'{indent}{scalar} = "memref.load"({state}, {index}) <{{nontemporal = false}}> : (memref<8xf32>, index) -> f32')
            new.append(f'{indent}{lhs} = "vector.broadcast"({scalar}) : (f32) -> vector<128xf32>')
            edited[i]=new
        assert rows==set(range(8)),rows
        print('ROW_MAX_BROADCAST',style,block,state,expanded,'removed DTE and wait',flush=True)
    out='\n'.join(l for i,line in enumerate(lines) if i not in removed for l in edited.get(i,[line]))+'\n'
    for op in ('memref_ext.broadcast_start','memref.dma_wait'):
        assert ir.count('"'+op+'"')-out.count('"'+op+'"')==2
    for op in ('gcu.matmul','arith.subf','math.exp2','arith.addf','arith.maxnumf'):
        assert ir.count('"'+op+'"')==out.count('"'+op+'"')
    return out
