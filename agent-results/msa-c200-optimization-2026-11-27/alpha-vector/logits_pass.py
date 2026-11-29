import re

def forward_logits(ir, strategy):
    lines=ir.splitlines()
    add={}
    remove=set()
    def insert(i,text):
        add.setdefault(i,[]).extend(text)
    def find(start,end,pred):
        return next(i for i in range(start,end) if pred(lines[i]))
    def percent(s):
        return re.findall(r'%[a-zA-Z0-9_]+',s)
    def def_line(x, before):
        return find(0,before,lambda l:l.lstrip().startswith(x+' = '))
    def arg_after(line,operation):
        return percent(line.split('"'+operation+'"(',1)[1].split(')',1)[0])
    def index_value(x,before):
        line=lines[def_line(x,before)]
        m=re.search(r'value = (\d+) : index',line)
        assert m,line
        return int(m[1])
    def stores(tile, start,end):
        alias=find(start,end,lambda l:'"memref.reinterpret_cast"('+tile+')' in l and '-> memref<1024xf32>' in l)
        dst=percent(lines[alias])[0]
        result={}
        for i in range(alias+1,end):
            l=lines[i]
            if '"vector.store"(' in l:
                vec,ptr,offset=arg_after(l,'vector.store')
                if ptr==dst:
                    key=index_value(offset,i)
                    assert key not in result
                    result[key]=(i,vec)
        assert sorted(result)==[128*k for k in range(8)],result
        return result

    qks=[i for i,l in enumerate(lines) if '"gcu.matmul"' in l and '1, 1, 1, 0, 0' in l]
    assert len(qks)==2,qks
    for block,qk in enumerate(qks):
        first_red=find(qk+1,len(lines),lambda l:'"vector.reduction"' in l and 'maxnumf' in l)
        cast=find(qk+1,first_red,lambda l:'-> memref<1x8x128xf32>' in l)
        logits_view,selected=percent(lines[cast])
        select=def_line(selected,cast)
        condition,masked,visible=arg_after(lines[select],'arith.select')
        branch=find(select+1,cast,lambda l:'"scf.if"('+condition+')' in l)
        indent=len(lines[branch])-len(lines[branch].lstrip())
        els=find(branch+1,cast,lambda l:l==' '*indent+'}, {')
        end=find(els+1,cast,lambda l:l==' '*indent+'}) : (i1) -> ()')
        else_yield=find(els+1,end,lambda l:'"scf.yield"' in l)
        visible_stores=stores(visible,qk,branch)
        masked_stores=stores(masked,branch,els)
        read_idx=[i for i in range(cast+1,first_red) if '"vector.load"('+logits_view+', ' in lines[i]]
        assert len(read_idx)==8 and len(re.findall(re.escape(logits_view)+r'\b',ir))==9
        remove.add(cast)
        max_view=None
        for j,i in enumerate(read_idx):
            load,view,z,row,z2=percent(lines[i])
            assert view==logits_view and index_value(z,i)==0 and index_value(z2,i)==0
            assert len(re.findall(re.escape(load)+r'\b',ir))==2
            row_num=index_value(row,i)
            r=find(first_red,len(lines),lambda l:'"vector.reduction"('+load+')' in l and 'maxnumf' in l)
            reduction=percent(lines[r])[0]
            assert len(re.findall(re.escape(reduction)+r'\b',ir))==2
            output,view,z,sr,z2=arg_after(lines[r+1],'memref.store')
            assert output==reduction and sr==row and index_value(z,r+1)==0 and index_value(z2,r+1)==0
            if max_view is None:max_view=view
            assert max_view==view
            remove.update((i,r,r+1))
            for side,arm_stores in (('masked',masked_stores),('visible',visible_stores)):
                at,value=arm_stores[row_num*128]
                at=else_yield if side=='visible' and strategy=='cond' else at+1
                spaces=' '*(indent+2 if side=='masked' or strategy=='cond' else indent)
                dst=f'%mlfwd_{block}_{side}_{j}'
                insert(at,[spaces+lines[r].strip().replace(reduction+' =',dst+' =',1).replace('('+load+')','('+value+')',1),spaces+lines[r+1].strip().replace('('+reduction+',','('+dst+',',1)])
        max_cast=def_line(max_view,first_red)
        max_alloc=def_line(percent(lines[max_cast])[1],max_cast)
        assert '"memref.alloc"' in lines[max_alloc] and '-> memref<8x1xf32>' in lines[max_alloc]
        insert(branch if strategy=='cond' else min(i for i,_ in visible_stores.values()),[lines[max_alloc],lines[max_cast]])
        remove.update((max_alloc,max_cast))
    result='\n'.join(l for i,line in enumerate(lines) for l in [*add.get(i,[]),*([line] if i not in remove else [])])+'\n'
    assert ir.count('"vector.load"')-result.count('"vector.load"')==16
    assert result.count('#vector.kind<maxnumf>')-ir.count('#vector.kind<maxnumf>')==16
    for op in ('gcu.matmul','gcu.mfence','arith.addf','arith.mulf','memref.dma_wait'):
        assert ir.count('"'+op+'"')==result.count('"'+op+'"'),op
    print('FWD_IR',strategy,'removed loads',16,'static conditional reduction copies',16,flush=True)
    return result
