# Thread-state offsets in code libraries: the allocation pools and `gc_state`.
#
# Allocation pool offsets. Julia's code generation passes `jl_gc_small_alloc`
# the byte offset of an allocation pool in the thread state (`jl_tls_states_t`), a constant
# from the C headers of the Julia that compiles. Its layout differs between machines (the
# thread state's cache-line alignment is 128 bytes on Apple silicon and 64 elsewhere, which
# moves the pools by 192 bytes) and can change between Julia builds. So a code library reads
# each pool offset from a slot, which the loading process fills from its own Julia.

const SMALL_ALLOC = ("ijl_gc_small_alloc", "jl_gc_small_alloc")
const POOL_OFFSET_PREFIX = "jl_gc_pool_offset_"

"""
    pool_offset_slots!(mod, windows) -> Vector{GPUCompiler.Relocation}

Replace the constant pool offset of every `jl_gc_small_alloc` call in `mod` with a load from a
slot, one per object size, and return the slots' records. A slot's target is
`CGlobalRef(:jl_gc_pool_offset_<size>)`, which names no C global of the runtime:
[`code_library_slot_word`](@ref) resolves it.
"""
function pool_offset_slots!(mod::LLVM.Module, windows::Bool)
    records = GPUCompiler.Relocation[]
    slots = Dict{Int,LLVM.GlobalVariable}()
    i64 = LLVM.Int64Type()
    for name in SMALL_ALLOC
        f = get(LLVM.functions(mod), name, nothing)
        f === nothing && continue
        for use in collect(LLVM.uses(f))
            call = LLVM.user(use)
            where = call isa LLVM.Instruction ? LLVM.name(LLVM.parent(LLVM.parent(call))) : "?"
            (call isa LLVM.CallInst && LLVM.called_operand(call) == f) ||
                error("$name is used other than by a call, in $where")
            args = LLVM.arguments(call)
            offset, size = args[2], args[3]
            (offset isa LLVM.ConstantInt && size isa LLVM.ConstantInt) ||
                error("$name with a pool offset or size that isn't a constant, in $where")
            osize = convert(Int, size)
            gv = get!(slots, osize) do
                slot = POOL_OFFSET_PREFIX * string(osize)
                gv = LLVM.GlobalVariable(mod, i64, slot)
                LLVM.initializer!(gv, LLVM.null(i64))
                gv.externally_initialized = true
                LLVM.linkage!(gv, LLVM.API.LLVMWeakODRLinkage)
                LLVM.visibility!(gv, LLVM.API.LLVMProtectedVisibility)
                windows && LLVM.dllstorage!(gv, LLVM.API.LLVMDLLExportStorageClass)
                push!(records, GPUCompiler.Relocation(GPUCompiler.SlotSite, slot, 0,
                                                      GPUCompiler.CGlobalRef(Symbol(slot))))
                gv
            end
            LLVM.@dispose builder = LLVM.IRBuilder() begin
                LLVM.position!(builder, LLVM.before(call))
                word = LLVM.load!(builder, i64, gv, "pool_offset")
                LLVM.alignment!(word, 8)
                LLVM.metadata(word)[LLVM.MD_invariant_load] = LLVM.MDNode(LLVM.Metadata[])
                LLVM.API.LLVMSetOperand(call, 1, LLVM.trunc!(builder, word, LLVM.value_type(offset)))
            end
        end
    end
    isempty(slots) || union!(mod.used, collect(values(slots)))
    return records
end

"""
    code_library_slot_word(target) -> UInt

The word that belongs in a slot of a [`CodeLibrary`](@ref), in the current Julia process: an
allocation pool offset for `CGlobalRef(:jl_gc_pool_offset_<size>)`, which Julia's code
generation itself gets from `jl_gc_classify_pools`; otherwise what
`GPUCompiler.resolve_relocation_target` gives. `CGlobalRef(:jl_gc_state_offset)` and
`CGlobalRef(:jl_current_task_offset)` get the offsets of `gc_state` and `current_task` in the
thread state, measured (see `gc_state_offset` and `current_task_offset`).
"""
function code_library_slot_word(target::GPUCompiler.CGlobalRef)
    s = String(target.symbol)
    if target.library === nothing && target.offset == 0 && startswith(s, POOL_OFFSET_PREFIX)
        return UInt(pool_offset(parse(Int, s[ncodeunits(POOL_OFFSET_PREFIX)+1:end])))
    elseif target.library === nothing && target.offset == 0 && s == GC_STATE_OFFSET
        return UInt(gc_state_offset())
    elseif target.library === nothing && target.offset == 0 && s == CURRENT_TASK_OFFSET
        return UInt(current_task_offset())
    end
    return GPUCompiler.resolve_relocation_target(target)
end
code_library_slot_word(target::GPUCompiler.JuliaValueRef) = GPUCompiler.resolve_relocation_target(target)

# The offset of the pool for objects of `osize` bytes (the tag included) in this process's
# thread state. Refused if this Julia has no pool of that size: its size classes differ from
# those of the Julia that compiled the library.
function pool_offset(osize::Int)
    o = Ref{Cint}(0)
    offset = ccall(:jl_gc_classify_pools, Cint, (Csize_t, Ptr{Cint}), osize - sizeof(Ptr{Cvoid}), o)
    (offset >= 0 && o[] == osize) || error("This Julia has no allocation pool for $osize-byte objects")
    return Int(offset)
end

# Fields of the thread state past its first cache-aligned one. Julia's code generation addresses
# them as constant offsets from the thread state (`ptls`), and they move with the cache-line
# alignment (`JL_CACHE_BYTE_ALIGNMENT`, 128 on arm64 macOS and 64 elsewhere) and with the
# system (fields that only some systems have). Two blocks of fields keep their offsets from
# their first field on every 64-bit system; the first field's offset is a slot:
# - `gc_state` and the fields after it in its cache line (`in_pure_callback`, `in_finalizer`,
#   `disable_gc`, `finalizers_inhibited`). A GC-safe `ccall` (`@ccall gc_safe=true ...`) sets
#   `gc_state` around the call. 128 on x86-64 and AArch64 Linux, 256 on arm64 macOS.
# - `current_task` and the fields after it, up to `io_wait` (`next_task`, `previous_task`,
#   `root_task`, ...; the scheduler's `wait` reads `next_task`). After `gc_tls`, so it moves
#   with the cache-aligned work-stealing queues in it.
# No function of Julia's gives these offsets (its helpers are inline in the headers), so the
# loader measures them.

const GC_STATE_OFFSET = "jl_gc_state_offset"
const GC_STATE_BLOCK = 12     # gc_state (int8), 3 int16, an int
const CURRENT_TASK_OFFSET = "jl_current_task_offset"
const CURRENT_TASK_BLOCK = 96 # 11 pointers or sizes, 2 sig_atomic_t
# the fields before the first cache-aligned one, `tid`, `threadpoolid`, `rngseed` and `safepoint`,
# are at the same offsets on every 64-bit system: left as they are
const PTLS_FIXED_END = 24

"""
    gc_state_offset() -> Int

The offset of `gc_state` in this process's thread state, measured. `gc_state` is cache-line
aligned and 0 ("unsafe") while Julia code runs, 2 ("safe") during a GC-safe `ccall`; so it is the
one aligned byte that reads 0 here and 2 from inside a GC-safe `ccall` (of `memchr`, which Julia
calls as a C function; a `memcpy` would become LLVM's intrinsic, without the GC-safe transition).
"""
function gc_state_offset()
    ptls = ccall(:jl_get_ptls_states, Ptr{UInt8}, ())
    hits = [k for k in 0:64:1023 if unsafe_load(ptls + k) == 0x00 &&
            (@ccall gc_safe = true memchr((ptls + k)::Ptr{UInt8}, 2::Cint, 1::Csize_t)::Ptr{Cvoid}) != C_NULL]
    length(hits) == 1 || error("Can't find gc_state in the thread state (candidates: $hits)")
    return hits[1]
end

"""
    current_task_offset() -> Int

The offset of `current_task` in this process's thread state, measured: the first word that holds
the running task, with the thread's root task in `root_task` 24 bytes on, and that holds the
running task in another task too. On a thread other than the main one, call it in the thread's
root task.
"""
function current_task_offset()
    # (read word by word only up to the first candidate, to stay inside the thread state)
    word(k) = unsafe_load(ccall(:jl_get_ptls_states, Ptr{UInt}, ()) + k)
    # (the main thread's root task is `Base.roottask`; on another thread, run this in its root task)
    cur = UInt(pointer_from_objref(current_task()))
    root = Threads.threadid() == 1 ? UInt(pointer_from_objref(Base.roottask)) : cur
    k = findfirst(k -> word(k) == cur && word(k + 24) == root, 0:8:8192)
    k === nothing && error("Can't find current_task in the thread state")
    k = 8(k - 1)
    t = Task(() -> word(k) == UInt(pointer_from_objref(current_task())))
    t.sticky = true # on this thread
    schedule(t)
    fetch(t) || error("Can't find current_task in the thread state (not the running task at $k)")
    return k
end

# the thread state's offsets that are slots: the slot's name, the field's offset here, how far its
# block reaches, and how far before the field it starts: `defer_signal`, the `sig_atomic_t` just
# before `current_task` (after a pointer-aligned list, so 8 bytes before it on every 64-bit system),
# which `jl_sigatomic_begin` and `_end` (writing to a stream) change
ptls_blocks() = ((GC_STATE_OFFSET, gc_state_offset(), GC_STATE_BLOCK, 0),
                 (CURRENT_TASK_OFFSET, current_task_offset(), CURRENT_TASK_BLOCK, 8))

# The task's GC stack, as Julia's code generation gets it: a call of the getter in the slot
# `jl_pgcstack_func_slot`, or that merged with the fast path's value (`phi`; a loop's `phi` can
# reach itself, so each is followed once)
is_pgcstack(v, seen = Set{LLVM.API.LLVMValueRef}()) =
    (v isa LLVM.CallInst && (c = LLVM.called_operand(v); c isa LLVM.LoadInst &&
        (g = LLVM.operands(c)[1]; g isa LLVM.GlobalVariable && occursin("pgcstack_func_slot", LLVM.name(g))))) ||
    (v isa LLVM.PHIInst && !(v.ref in seen) && (push!(seen, v.ref); any(((x, _),) -> is_pgcstack(x, seen), LLVM.incoming(v))))
# The thread state, as Julia's code generation loads it: `load ptr, (getelementptr i8, %pgcstack, 16)`
is_ptls_load(v) = v isa LLVM.LoadInst && (g = LLVM.operands(v)[1]; g isa LLVM.GetElementPtrInst &&
    length(LLVM.operands(g)) == 2 && is_pgcstack(LLVM.operands(g)[1]) &&
    (c = LLVM.operands(g)[2]; c isa LLVM.ConstantInt && convert(Int, c) == 16))

"""
    ptls_offset_slots!(mod, windows) -> Vector{GPUCompiler.Relocation}

Replace the constant offset of every `getelementptr` from the thread state into one of the
blocks of `ptls_blocks` (`gc_state` and the fields after it, `current_task` with `defer_signal`
before it and the fields after it) with a load from the block's slot (`jl_gc_state_offset`, `jl_current_task_offset`)
plus the field's offset in the block, and return the slots' records (none for a block no code
uses). Any other constant offset into the thread state, besides those of the fields before the
first cache-aligned one (the safepoint's, `rngseed`), is refused: the library would address a
field whose place it can't know.
"""
function ptls_offset_slots!(mod::LLVM.Module, windows::Bool)
    blocks = ptls_blocks() # this Julia's, which compiled the module
    i64 = LLVM.Int64Type()
    gvs = Dict{String,LLVM.GlobalVariable}()
    for f in LLVM.functions(mod), bb in LLVM.blocks(f), inst in collect(LLVM.instructions(bb))
        inst isa LLVM.GetElementPtrInst || continue
        ops = LLVM.operands(inst)
        (length(ops) == 2 && is_ptls_load(ops[1]) && ops[2] isa LLVM.ConstantInt) || continue
        offset = convert(Int, ops[2])
        0 <= offset < PTLS_FIXED_END && continue
        b = findfirst(((_, host, n, back),) -> host - back <= offset < host + n, blocks)
        b === nothing && error("A field of the thread state at offset $offset, whose place on another system isn't known, in $(LLVM.name(f))")
        name, host, _, _ = blocks[b]
        gv = get!(gvs, name) do
            gv = LLVM.GlobalVariable(mod, i64, name)
            LLVM.initializer!(gv, LLVM.null(i64))
            gv.externally_initialized = true
            LLVM.linkage!(gv, LLVM.API.LLVMWeakODRLinkage)
            LLVM.visibility!(gv, LLVM.API.LLVMProtectedVisibility)
            windows && LLVM.dllstorage!(gv, LLVM.API.LLVMDLLExportStorageClass)
            push!(mod.used, gv)
            gv
        end
        LLVM.@dispose builder = LLVM.IRBuilder() begin
            LLVM.position!(builder, LLVM.before(inst))
            word = LLVM.load!(builder, i64, gv, name)
            LLVM.alignment!(word, 8)
            LLVM.metadata(word)[LLVM.MD_invariant_load] = LLVM.MDNode(LLVM.Metadata[])
            offset == host || (word = LLVM.add!(builder, word, LLVM.ConstantInt(i64, offset - host)))
            LLVM.API.LLVMSetOperand(inst, 1, word)
        end
    end
    return [GPUCompiler.Relocation(GPUCompiler.SlotSite, name, 0, GPUCompiler.CGlobalRef(Symbol(name)))
            for name in sort!(collect(keys(gvs)))]
end
