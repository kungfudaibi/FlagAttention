"""Paired-query split-CTA Direct and FP32 merge kernels."""


def make_variants(ahead):
    base = {"ahead_alpha_akgcu": (0, ahead)}
    begin = "    req = tl.program_id(2)\n"
    first = "    select = off_page == 0\n"
    loop = "    for j in range(13):\n"
    select = "        select = off_page == j+1\n"
    for text in (begin, first, loop, select):
        assert ahead.count(text) == 1, text
    code, stores = ahead.split("    _pair_store(", 1)
    assert stores.count("_pair_store(") == 1
    code = code.replace(begin, "    req = 0\n")
    control = code
    split = code.replace(
        "    req = 0\n",
        """    req = 0
    group = tl.program_id(2)
    page_start = tl.where(group == 0, 0, 6)
    page_count = tl.where(group == 0, 6, 7)
""",
    )
    # A finite neutral max avoids (-inf) - (-inf) on an entirely masked page.
    # Its contribution vanishes because both the numerator and denominator are zero.
    setup = """    m0 = tl.where(m0 == float("-inf"), -3.4e38, m0)
    m1 = tl.where(m1 == float("-inf"), -3.4e38, m1)
"""
    split_setup = setup + """    m0 = tl.where(group == 0, m0, -3.4e38)
    m1 = tl.where(group == 0, m1, -3.4e38)
    l0 = tl.where(group == 0, l0, 0.0)
    l1 = tl.where(group == 0, l1, 0.0)
    a0 = tl.where(group == 0, a0, 0.0)
    a1 = tl.where(group == 0, a1, 0.0)
"""
    control = control.replace(first, setup + first)
    split = split.replace(first, split_setup + "    select = off_page == page_start\n")
    split = split.replace(loop, "    for j in range(page_count):\n")
    split = split.replace(select, "        select = off_page == page_start + j + 1\n")
    stores = """    _write_group_state(a_out,m_out,l_out,begin+ix0+GROUP*N_QUERY,off_h,m0,l0,a0)
    _write_group_state(a_out,m_out,l_out,begin+ix1+GROUP*N_QUERY,off_h,m1,l1,a1)
"""
    return base | {
        "ahead_alpha_groups1": (1, control + stores.replace("GROUP*N_QUERY", "0")),
        "ahead_alpha_groups2": (2, split + stores.replace("GROUP*N_QUERY", "group*1024")),
    }


MERGE_SOURCE = """

@triton.jit
def _write_group_state(a_out,m_out,l_out,row,off_h,m,l,a):
    ap = tl.make_block_ptr(a_out + row*1024, (8,128), (128,1), (0,0), (8,128), (1,0))
    tl.store(ap, a, boundary_check=(0,1))
    tl.store(m_out + row*8 + off_h, m)
    tl.store(l_out + row*8 + off_h, tl.sum(l, axis=1))


@triton.jit
def _merge_page_groups(out,a,m,l,GROUPS:tl.constexpr):
    query = tl.program_id(0)
    row = query*8 + tl.arange(0,8)
    a0p = tl.make_block_ptr(a+query*1024, (8,128), (128,1), (0,0), (8,128), (1,0))
    a0 = tl.load(a0p, boundary_check=(0,1), padding_option="zero")
    l0 = tl.load(l+row)
    if GROUPS == 2:
        m0 = tl.load(m+row)
        a1p = tl.make_block_ptr(a+query*1024+1024*8*128, (8,128), (128,1), (0,0), (8,128), (1,0))
        a1 = tl.load(a1p, boundary_check=(0,1), padding_option="zero")
        l1 = tl.load(l+row+1024*8)
        m1 = tl.load(m+row+1024*8)
        mm = tl.maximum(tl.where(l0 > 0, m0, float("-inf")), tl.where(l1 > 0, m1, float("-inf")))
        mm = tl.where((l0 > 0) | (l1 > 0), mm, 0.0)
        w0 = tl.exp2(tl.where(l0 > 0, m0-mm, float("-inf")))
        w1 = tl.exp2(tl.where(l1 > 0, m1-mm, float("-inf")))
        a0 = a0*w0[:,None] + a1*w1[:,None]
        l0 = l0*w0 + l1*w1
    inverse = tl.where(l0 > 0, 1.0/l0, 0.0)
    op = tl.make_block_ptr(out+query*1024, (8,128), (128,1), (0,0), (8,128), (1,0))
    tl.store(op, (a0*inverse[:,None]).to(out.dtype.element_ty), boundary_check=(0,1))
"""
