# The words of a library's C-global slots: a word at a C global of the runtime, or, for the
# names StaticCompiler gives the offsets it made slots of, the offset in this process's thread
# state (allocation pools, gc_state, current_task), which differs between systems.

# gc_state's offset in this Julia's thread state, measured: the cache-aligned byte that is 0 here
# and 2 inside a GC-safe ccall
function gc_state_offset()
    ptls = ccall(:jl_get_ptls_states, Ptr{UInt8}, ())
    hits = [k for k in 0:64:1023 if unsafe_load(ptls + k) == 0x00 &&
            (@ccall gc_safe = true memchr((ptls + k)::Ptr{UInt8}, 2::Cint, 1::Csize_t)::Ptr{Cvoid}) != C_NULL]
    length(hits) == 1 || error("can't find gc_state in the thread state ($hits)")
    return hits[1]
end

# current_task's, measured: the first word holding the running task, with the root task in
# root_task 24 bytes on, and the running task in another task too
function current_task_offset()
    # (read word by word only up to the first candidate, to stay inside the thread state)
    word(k::Int) = unsafe_load(ccall(:jl_get_ptls_states, Ptr{UInt}, ()) + k)
    # (the main thread's root task is `Base.roottask`; on another thread, run this in its root task)
    cur = UInt(pointer_from_objref(current_task()))
    root = Threads.threadid() == 1 ? UInt(pointer_from_objref(Base.roottask)) : cur
    j = findfirst(k -> word(k) == cur && word(k + 24) == root, 0:8:8192)
    j === nothing && error("can't find current_task in the thread state")
    k = 8(j - 1)
    t = Task(() -> word(k) == UInt(pointer_from_objref(current_task())))
    t.sticky = true # on this thread
    schedule(t)
    fetch(t)::Bool || error("can't find current_task in the thread state (not the running task at $k)")
    return k
end

const POOL_OFFSET_PREFIX = "jl_gc_pool_offset_"

"""
    slot_word(symbol, offset)

The word a C-global slot of a code library holds in this process: the word at `offset` in the
runtime's C global `symbol`, or one of the thread-state offsets StaticCompiler makes slots of.
"""
function slot_word(sym::Symbol, offset::Int)
    s = String(sym)
    if offset == 0 && sym === :jl_image_tls_offset
        # this Julia's thread-local offset, as is: code built on the target's own architecture
        # tests it for -1 and takes the getter's path then (GPUCompiler's `jit_slot_word`); not a
        # C global the runtime exports on every system (none on macOS)
        return reinterpret(UInt, unsafe_load(cglobal(:jl_tls_offset, Int)))
    elseif offset == 0 && (sym === :jl_pgcstack_func_slot || sym === :jl_pgcstack_key_slot)
        func, key = Ref{Ptr{Cvoid}}(C_NULL), Ref{UInt}(0)
        ccall(:jl_pgcstack_getkey, Cvoid, (Ptr{Ptr{Cvoid}}, Ptr{UInt}), func, key)
        return sym === :jl_pgcstack_func_slot ? UInt(func[]) : key[]
    elseif offset == 0 && startswith(s, POOL_OFFSET_PREFIX)
        # the allocation pool for objects of this size (tag included) in this Julia's thread
        # state, as Julia's code generation gets it
        osize = parse(Int, s[ncodeunits(POOL_OFFSET_PREFIX)+1:end])
        o = Ref{Cint}(0)
        off = ccall(:jl_gc_classify_pools, Cint, (Csize_t, Ptr{Cint}), osize - sizeof(Ptr{Cvoid}), o)
        (off >= 0 && o[] == osize) || error("this Julia has no allocation pool for $osize-byte objects")
        return UInt(off)
    elseif offset == 0 && sym === :jl_gc_state_offset
        return UInt(GC_STATE_OFFSET())
    elseif offset == 0 && sym === :jl_current_task_offset
        return UInt(CURRENT_TASK_OFFSET())
    end
    return unsafe_load(ccall(:jl_cglobal, Any, (Any, Any), sym, UInt)::Ptr{UInt} + offset) # process-wide lookup
end

# measured once per process, when first needed
const GC_STATE_OFFSET = Base.OncePerProcess{Int}(gc_state_offset)
const CURRENT_TASK_OFFSET = Base.OncePerProcess{Int}(current_task_offset)
